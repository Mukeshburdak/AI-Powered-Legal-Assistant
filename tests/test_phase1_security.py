"""Phase 1 tests: PostgreSQL/Alembic schema, Argon2 auth, dynamic matters, and strict ACL isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import os
import pathlib
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh.api.app import create_app
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import Document, DocumentVersion, Matter, OrganizationMembership, SecurityAuditEvent, User, UserSession
from vaidh.db.session import create_db_engine, run_migrations
from vaidh.security.authz import record_db_audit, require_matter_access
from vaidh.security.cache import MatterScopedCache
from vaidh.security.isolation import ClientIsolationError


def _make_test_runtime(tmp_path: pathlib.Path, *, demo_mode: bool = False) -> RuntimeConfig:
    db_file = tmp_path / "vaidh_phase1_test.sqlite3"
    return RuntimeConfig(
        env="test",
        demo_mode=demo_mode,
        database_url=f"sqlite+pysqlite:///{db_file.as_posix()}",
        session_secret="test-only-ephemeral-hmac-key-not-used-in-prod-987654",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
    )


def _register_user(client: TestClient, email: str, password: str, full_name: str, org_name: str | None = None) -> dict:
    payload = {"email": email, "password": password, "full_name": full_name}
    if org_name is not None:
        payload["organization_name"] = org_name
    resp = client.post("/api/v1/auth/register", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_env_example_has_no_real_secrets_and_prod_config_requires_env(tmp_path: pathlib.Path, monkeypatch) -> None:
    env_example = REPO_ROOT / ".env.example"
    assert env_example.exists()
    content = env_example.read_text(encoding="utf-8")
    assert "VAIDH_DATABASE_URL=" in content
    assert "VAIDH_SESSION_SECRET=" in content
    assert "VAIDH_DEMO_MODE=false" in content
    assert "CHANGE_ME" in content

    monkeypatch.setenv("VAIDH_ENV", "production")
    monkeypatch.delenv("VAIDH_DATABASE_URL", raising=False)
    monkeypatch.delenv("VAIDH_SESSION_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="VAIDH_DATABASE_URL"):
        RuntimeConfig.from_env(tmp_path)

    monkeypatch.setenv("VAIDH_DATABASE_URL", "postgresql+psycopg://user:pass@db.internal:5432/vaidh")
    monkeypatch.setenv("VAIDH_SESSION_SECRET", "change-me-use-a-long-random-hex-secret")
    with pytest.raises(RuntimeError, match="VAIDH_SESSION_SECRET"):
        RuntimeConfig.from_env(tmp_path)


def test_alembic_migrations_sqlite_and_postgres_ddl(tmp_path: pathlib.Path) -> None:
    db_path = tmp_path / "migrated.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_path.as_posix()}"
    run_migrations(db_url, project_root=REPO_ROOT)

    engine = create_db_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    engine.dispose()

    expected = {
        "alembic_version",
        "users",
        "user_sessions",
        "organizations",
        "organization_memberships",
        "matters",
        "matter_memberships",
        "documents",
        "document_versions",
        "citations",
        "security_audit_events",
    }
    assert expected.issubset(tables)

    env = os.environ.copy()
    env["VAIDH_DATABASE_URL"] = "postgresql+psycopg://vaidh:secret@localhost:5432/vaidh"
    env["VAIDH_SESSION_SECRET"] = "ephemeral-ci-ddl-check-secret-0123456789abcdef"
    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head", "--sql"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    ddl = proc.stdout
    for tbl in expected - {"alembic_version"}:
        assert f"CREATE TABLE {tbl}" in ddl
    assert "uq_citation_matter_key" in ddl
    assert "uq_doc_version_single_active" in ddl
    assert "fk_documents_active_version_id" in ddl
    assert "trg_security_audit_append_only" in ddl
    assert "uq_doc_versions_scope_id" in ddl
    assert "fk_documents_scoped_active_version" in ddl
    assert "ON DELETE SET NULL (active_version_id)" in ddl


def test_argon2_registration_login_logout_and_no_plaintext_leaks(tmp_path: pathlib.Path) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        pw = "CorrectHorseBattery!99"
        reg = _register_user(client, "alice@lexfirm.example", pw, "Alice Counsel", "LexFirm LLP")
        token = reg["access_token"]
        assert reg["user"]["email"] == "alice@lexfirm.example"
        assert reg["user"]["is_demo_user"] is False
        assert len(reg["organizations"]) == 1
        assert reg["organizations"][0]["role"] == "owner"

        # Duplicate registration blocked
        dup = client.post(
            "/api/v1/auth/register",
            json={"email": "ALICE@lexfirm.example", "full_name": "Alice 2", "password": pw},
        )
        assert dup.status_code == 409

        # Weak password rejected
        weak = client.post(
            "/api/v1/auth/register",
            json={"email": "weak@lexfirm.example", "full_name": "Weak", "password": "short"},
        )
        assert weak.status_code == 422

        # Argon2id hash stored; no plaintext password anywhere in DB or audit logs
        with app.state.session_factory() as db:
            user = db.scalar(select(User).where(User.email == "alice@lexfirm.example"))
            assert user is not None
            assert user.password_hash.startswith("$argon2id$")
            assert pw not in user.password_hash
            audits = db.scalars(select(SecurityAuditEvent)).all()
            assert len(audits) >= 1
            for ev in audits:
                assert pw not in str(ev.metadata_json)
                assert token not in str(ev.metadata_json)

        # Authenticated /me works with bearer header
        me_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me_resp.status_code == 200
        assert me_resp.json()["user"]["email"] == "alice@lexfirm.example"

        # Wrong password rejected
        bad_login = client.post("/api/v1/auth/login", json={"email": "alice@lexfirm.example", "password": "WrongPassword123!"})
        assert bad_login.status_code == 401

        # Logout revokes session token
        out_resp = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})
        assert out_resp.status_code == 200
        after_logout = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert after_logout.status_code == 401

        # Fresh login issues a new valid session token
        login_resp = client.post("/api/v1/auth/login", json={"email": "alice@lexfirm.example", "password": pw})
        assert login_resp.status_code == 200
        new_token = login_resp.json()["access_token"]
        assert new_token != token
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {new_token}"}).status_code == 200


def test_dynamic_matters_and_strict_cross_user_isolation(tmp_path: pathlib.Path) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        alice = _register_user(client, "alice@firm-a.example", "AliceStrongPass!1", "Alice A", "Firm Alpha")
        bob = _register_user(client, "bob@firm-b.example", "BobStrongPass!2", "Bob B", "Firm Beta")
        alice_hdr = {"Authorization": f"Bearer {alice['access_token']}"}
        bob_hdr = {"Authorization": f"Bearer {bob['access_token']}"}
        alice_org_id = alice["organizations"][0]["id"]

        # Arbitrary dynamic matter ID (not matter-a / matter-b)
        m_resp = client.post(
            "/api/v1/matters",
            headers=alice_hdr,
            json={
                "organization_id": alice_org_id,
                "matter_code": "mergers-acme-2026-x9",
                "title": "Acme Supply Arbitration",
                "description": "Arbitrary production client matter",
            },
        )
        assert m_resp.status_code == 201, m_resp.text
        alice_matter = m_resp.json()
        alice_matter_id = alice_matter["id"]
        assert alice_matter["matter_code"] == "mergers-acme-2026-x9"

        # Register private document version v1 inside Alice's matter
        secret_text = "Confidential settlement amount INR 5,00,000 payable on 28 March 2026."
        v1_resp = client.post(
            f"/api/v1/matters/{alice_matter_id}/documents/versions",
            headers=alice_hdr,
            json={
                "document_key": "settlement-reply",
                "title": "Settlement Reply",
                "document_type": "response",
                "version_label": "v1",
                "filename": "reply_v1.pdf",
                "storage_uri": "vault://acme/reply_v1.pdf",
                "sha256": hashlib.sha256(secret_text.encode("utf-8")).hexdigest(),
                "extracted_text": secret_text,
                "make_active": True,
            },
        )
        assert v1_resp.status_code == 201, v1_resp.text
        v1 = v1_resp.json()

        # Bob cannot list Alice's matters, read Alice's matter, rename it, add versions, or inspect audit logs
        bob_matters = client.get("/api/v1/matters", headers=bob_hdr)
        assert bob_matters.status_code == 200
        assert all(m["id"] != alice_matter_id for m in bob_matters.json())

        assert client.get(f"/api/v1/matters/{alice_matter_id}", headers=bob_hdr).status_code == 403
        assert (
            client.patch(
                f"/api/v1/matters/{alice_matter_id}",
                headers=bob_hdr,
                json={"title": "Tampered Title"},
            ).status_code
            == 403
        )
        assert (
            client.get(
                f"/api/v1/matters/{alice_matter_id}/documents/{v1['document_id']}/versions",
                headers=bob_hdr,
            ).status_code
            == 403
        )
        assert client.get(f"/api/v1/matters/{alice_matter_id}/audit-events", headers=bob_hdr).status_code == 403

        # Alice cannot grant Bob access to her matter while Bob is outside Firm Alpha
        bad_grant = client.post(
            f"/api/v1/matters/{alice_matter_id}/members",
            headers=alice_hdr,
            json={"email": "bob@firm-b.example", "role": "viewer"},
        )
        assert bad_grant.status_code == 403

        # Verify append-only security audit events captured Bob's blocked access without leaking private text
        audits = client.get(f"/api/v1/matters/{alice_matter_id}/audit-events", headers=alice_hdr)
        assert audits.status_code == 200
        blocked = [e for e in audits.json() if e["outcome"] == "blocked"]
        assert len(blocked) >= 3
        for ev in blocked:
            assert secret_text not in ev["reason"]
            assert secret_text not in str(ev["metadata_json"])
            assert "private-vault" not in str(ev["metadata_json"])


def test_dynamic_cache_scopes_and_immutable_v1_v2_citations_via_api(tmp_path: pathlib.Path) -> None:
    cache = MatterScopedCache(cache_root=tmp_path / "cache")
    k1, _ = cache.set("corp-alpha-2026", "summary_op", {"q": "status"}, {"val": 1})
    k2, _ = cache.set("corp-beta-2026", "summary_op", {"q": "status"}, {"val": 2})
    assert k1 != k2
    assert cache.get("corp-alpha-2026", "summary_op", {"q": "status"}) == {"val": 1}
    assert cache.get("corp-beta-2026", "summary_op", {"q": "status"}) == {"val": 2}
    with pytest.raises(ClientIsolationError):
        cache.get("corp-alpha-2026", "summary_op", {"q": "status"}, owner_matter_id="corp-beta-2026")

    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)
    with TestClient(app) as client:
        alice = _register_user(client, "alice.ver@firm.example", "AlicePassWord!123", "Alice V")
        hdr = {"Authorization": f"Bearer {alice['access_token']}"}
        org_id = alice["organizations"][0]["id"]
        m_id = client.post(
            "/api/v1/matters",
            headers=hdr,
            json={"organization_id": org_id, "matter_code": "client-ver-01", "title": "Version Test"},
        ).json()["id"]

        v1_text = "Payment date is 28 March 2026 under Clause 4."
        v2_text = "Payment date is 30 March 2026 under Clause 4."
        v1 = client.post(
            f"/api/v1/matters/{m_id}/documents/versions",
            headers=hdr,
            json={
                "document_key": "client-response",
                "title": "Client Response",
                "version_label": "v1",
                "filename": "response_v1.pdf",
                "storage_uri": "vault://client-ver-01/response_v1.pdf",
                "sha256": hashlib.sha256(v1_text.encode()).hexdigest(),
                "extracted_text": v1_text,
                "make_active": True,
            },
        ).json()

        start = v1_text.index("28 March 2026")
        end = start + len("28 March 2026")
        cit_v1 = client.post(
            f"/api/v1/matters/{m_id}/citations",
            headers=hdr,
            json={
                "citation_key": "cit-paydate-v1",
                "document_id": v1["document_id"],
                "document_version_id": v1["id"],
                "page": 1,
                "offset_start": start,
                "offset_end": end,
            },
        )
        assert cit_v1.status_code == 201
        assert cit_v1.json()["quoted_text"] == "28 March 2026"
        assert cit_v1.json()["is_superseded"] is False

        v2 = client.post(
            f"/api/v1/matters/{m_id}/documents/versions",
            headers=hdr,
            json={
                "document_key": "client-response",
                "title": "Client Response",
                "version_label": "v2",
                "filename": "response_v2.pdf",
                "storage_uri": "vault://client-ver-01/response_v2.pdf",
                "sha256": hashlib.sha256(v2_text.encode()).hexdigest(),
                "extracted_text": v2_text,
                "make_active": True,
            },
        ).json()
        assert v2["is_active"] is True

        # Old v1 citation MUST still resolve to v1 text after v2 activation
        resolved_v1 = client.get(f"/api/v1/matters/{m_id}/citations/cit-paydate-v1", headers=hdr)
        assert resolved_v1.status_code == 200
        body = resolved_v1.json()
        assert body["quoted_text"] == "28 March 2026"
        assert body["cited_version_label"] == "v1"
        assert body["active_version_label"] == "v2"
        assert body["is_superseded"] is True


def test_demo_matters_isolated_from_production_users_and_public_corpus_auth(tmp_path: pathlib.Path) -> None:
    rt_demo = _make_test_runtime(tmp_path, demo_mode=True)
    app = create_app(runtime_config=rt_demo, auto_migrate=True)

    with TestClient(app) as client:
        # Unauthenticated public corpus access rejected
        assert client.get("/api/v1/public-corpus/status").status_code == 401

        reg = _register_user(client, "produser@law.example", "ProdUserPass!888", "Normal User")
        hdr = {"Authorization": f"Bearer {reg['access_token']}"}
        user_id = reg["user"]["id"]

        # Normal user cannot see seeded IITK demo matters in GET /api/v1/matters
        matters = client.get("/api/v1/matters", headers=hdr).json()
        assert matters == []

        with app.state.session_factory() as db:
            demo_matters = db.scalars(select(Matter).where(Matter.is_demo.is_(True))).all()
            assert {m.matter_code for m in demo_matters} == {"matter-a", "matter-b"}
            for dm in demo_matters:
                # Direct HTTP probe blocked
                resp = client.get(f"/api/v1/matters/{dm.id}", headers=hdr)
                assert resp.status_code == 403
                # Direct backend guard also blocks even when demo_mode=False
                with pytest.raises(ClientIsolationError):
                    require_matter_access(db, user_id=user_id, matter_id=dm.id, demo_mode=False)

        # Authenticated read-only public corpus check works cleanly
        pub_status = client.get("/api/v1/public-corpus/status", headers=hdr)
        assert pub_status.status_code == 200
        assert pub_status.json()["scope"] == "public_shared"
        assert pub_status.json()["read_only"] is True


def test_sec01_expired_session_rejected_across_protected_endpoints(tmp_path: pathlib.Path) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        reg = _register_user(client, "exp@lex.example", "ValidPass!999", "Expired User")
        hdr = {"Authorization": f"Bearer {reg['access_token']}"}
        org_id = reg["organizations"][0]["id"]
        m_id = client.post(
            "/api/v1/matters",
            headers=hdr,
            json={"organization_id": org_id, "matter_code": "exp-01", "title": "Expire Matter"},
        ).json()["id"]
        txt = "Payment due INR 10,000."
        v1 = client.post(
            f"/api/v1/matters/{m_id}/documents/versions",
            headers=hdr,
            json={
                "document_key": "doc-1",
                "title": "Doc 1",
                "version_label": "v1",
                "filename": "doc1.pdf",
                "storage_uri": "vault://exp-01/doc1.pdf",
                "sha256": hashlib.sha256(txt.encode()).hexdigest(),
                "extracted_text": txt,
                "make_active": True,
            },
        ).json()
        client.post(
            f"/api/v1/matters/{m_id}/citations",
            headers=hdr,
            json={
                "citation_key": "cit-exp",
                "document_id": v1["document_id"],
                "document_version_id": v1["id"],
                "page": 1,
                "offset_start": 0,
                "offset_end": 10,
            },
        )

        # Force-expire session in DB
        with app.state.session_factory() as db:
            sess = db.scalar(select(UserSession).where(UserSession.user_id == reg["user"]["id"]))
            assert sess is not None
            sess.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
            db.commit()

        protected_calls = [
            ("GET", "/api/v1/auth/me", None),
            ("POST", "/api/v1/auth/logout", None),
            ("GET", "/api/v1/organizations", None),
            ("POST", "/api/v1/organizations", {"name": "New Org"}),
            ("GET", "/api/v1/matters", None),
            ("POST", "/api/v1/matters", {"organization_id": org_id, "matter_code": "m2", "title": "M2"}),
            ("GET", f"/api/v1/matters/{m_id}", None),
            ("PATCH", f"/api/v1/matters/{m_id}", {"title": "New Title"}),
            ("POST", f"/api/v1/matters/{m_id}/members", {"email": "x@y.example", "role": "viewer"}),
            ("GET", f"/api/v1/matters/{m_id}/documents/{v1['document_id']}/versions", None),
            ("POST", f"/api/v1/matters/{m_id}/documents/{v1['document_id']}/versions/{v1['id']}/activate", None),
            ("GET", f"/api/v1/matters/{m_id}/citations/cit-exp", None),
            ("GET", f"/api/v1/matters/{m_id}/audit-events", None),
            ("GET", "/api/v1/public-corpus/status", None),
            ("POST", "/api/v1/public-corpus/search", {"query": "arbitration"}),
        ]
        for method, url, body in protected_calls:
            resp = client.request(method, url, headers=hdr, json=body)
            assert resp.status_code == 401, f"{method} {url} expected 401, got {resp.status_code}"


def test_sec02_inactive_user_rejected_everywhere(tmp_path: pathlib.Path) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        pw = "ActiveThenDisabled!1"
        reg = _register_user(client, "disabled@lex.example", pw, "Disabled User")
        hdr = {"Authorization": f"Bearer {reg['access_token']}"}
        with app.state.session_factory() as db:
            u = db.scalar(select(User).where(User.id == reg["user"]["id"]))
            assert u is not None
            u.is_active = False
            db.commit()

        assert client.get("/api/v1/auth/me", headers=hdr).status_code == 401
        assert client.get("/api/v1/matters", headers=hdr).status_code == 401
        assert client.get("/api/v1/public-corpus/status", headers=hdr).status_code == 401
        assert client.post("/api/v1/auth/login", json={"email": "disabled@lex.example", "password": pw}).status_code == 401


def test_sec03_cookie_auth_csrf_protection_and_prod_cookie_enforcement(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    with monkeypatch.context() as mp:
        mp.setenv("VAIDH_ENV", "production")
        mp.setenv("VAIDH_DATABASE_URL", "postgresql+psycopg://u:p@db.internal:5432/vaidh")
        mp.setenv("VAIDH_SESSION_SECRET", "prod-test-secret-0123456789abcdef0123456789abcdef")
        mp.setenv("VAIDH_COOKIE_SECURE", "false")
        with pytest.raises(RuntimeError, match="VAIDH_COOKIE_SECURE"):
            RuntimeConfig.from_env(tmp_path)

    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        pw = "CookieCsrfPass!77"
        reg = _register_user(client, "cookie@lex.example", pw, "Cookie Counsel")
        org_id = reg["organizations"][0]["id"]
        csrf = reg["csrf_token"]
        old_token = reg["access_token"]

        # Verify HttpOnly session cookie + CSRF cookie set, GET works without CSRF header
        set_cookies = client.cookies
        assert set_cookies.get("vaidh_session") == old_token
        assert set_cookies.get("vaidh_csrf") == csrf
        assert client.get("/api/v1/auth/me").status_code == 200

        # Cookie-authenticated POST without CSRF token -> 403
        no_csrf = client.post(
            "/api/v1/matters",
            json={"organization_id": org_id, "matter_code": "csrf-fail", "title": "Should Fail"},
        )
        assert no_csrf.status_code == 403

        # Wrong CSRF token -> 403
        bad_csrf = client.post(
            "/api/v1/matters",
            headers={"X-CSRF-Token": "wrong-csrf-value"},
            json={"organization_id": org_id, "matter_code": "csrf-bad", "title": "Should Fail"},
        )
        assert bad_csrf.status_code == 403

        # Matching CSRF token -> 201
        ok_csrf = client.post(
            "/api/v1/matters",
            headers={"X-CSRF-Token": csrf},
            json={"organization_id": org_id, "matter_code": "csrf-ok", "title": "CSRF Allowed"},
        )
        assert ok_csrf.status_code == 201

        # Re-login supersedes and revokes old session cookie immediately
        relogin = client.post("/api/v1/auth/login", json={"email": "cookie@lex.example", "password": pw})
        assert relogin.status_code == 200
        new_csrf = relogin.json()["csrf_token"]
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {old_token}"}).status_code == 401

        # Logout with valid CSRF revokes session
        assert client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": new_csrf}).status_code == 200
        assert client.get("/api/v1/auth/me").status_code == 401


def test_sec04_shared_org_rbac_viewer_editor_owner_and_last_owner_guard(tmp_path: pathlib.Path) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        alice = _register_user(client, "alice.rbac@lex.example", "AliceRbac!123", "Alice", "Shared Firm")
        colleague = _register_user(client, "colleague@lex.example", "Colleague!123", "Colleague")
        alice_hdr = {"Authorization": f"Bearer {alice['access_token']}"}
        col_hdr = {"Authorization": f"Bearer {colleague['access_token']}"}
        org_id = alice["organizations"][0]["id"]

        # Add colleague into Alice's organization as 'lawyer'
        with app.state.session_factory() as db:
            db.add(OrganizationMembership(organization_id=org_id, user_id=colleague["user"]["id"], role="lawyer"))
            db.commit()

        matter = client.post(
            "/api/v1/matters",
            headers=alice_hdr,
            json={"organization_id": org_id, "matter_code": "rbac-m1", "title": "RBAC Matter"},
        ).json()
        m_id = matter["id"]
        txt = "Clause 7 liquidated damages INR 1,00,000."
        v1 = client.post(
            f"/api/v1/matters/{m_id}/documents/versions",
            headers=alice_hdr,
            json={
                "document_key": "contract",
                "title": "Contract",
                "version_label": "v1",
                "filename": "contract_v1.pdf",
                "storage_uri": "vault://rbac-m1/contract_v1.pdf",
                "sha256": hashlib.sha256(txt.encode()).hexdigest(),
                "extracted_text": txt,
                "make_active": True,
            },
        ).json()
        client.post(
            f"/api/v1/matters/{m_id}/citations",
            headers=alice_hdr,
            json={
                "citation_key": "cit-c7",
                "document_id": v1["document_id"],
                "document_version_id": v1["id"],
                "page": 1,
                "offset_start": 0,
                "offset_end": 8,
            },
        )

        # Grant colleague 'viewer' role
        grant_v = client.post(
            f"/api/v1/matters/{m_id}/members",
            headers=alice_hdr,
            json={"email": "colleague@lex.example", "role": "viewer"},
        )
        assert grant_v.status_code == 201

        assert client.get(f"/api/v1/matters/{m_id}", headers=col_hdr).status_code == 200
        assert client.get(f"/api/v1/matters/{m_id}/documents/{v1['document_id']}/versions", headers=col_hdr).status_code == 200
        assert client.get(f"/api/v1/matters/{m_id}/citations/cit-c7", headers=col_hdr).status_code == 200

        # Viewer blocked from all write/admin/audit actions
        assert client.patch(f"/api/v1/matters/{m_id}", headers=col_hdr, json={"title": "No"}).status_code == 403
        assert (
            client.post(
                f"/api/v1/matters/{m_id}/documents/versions",
                headers=col_hdr,
                json={
                    "document_key": "c2",
                    "title": "C2",
                    "version_label": "v1",
                    "filename": "c2.pdf",
                    "storage_uri": "vault://rbac-m1/c2.pdf",
                    "sha256": hashlib.sha256(b"x").hexdigest(),
                    "extracted_text": "x",
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/matters/{m_id}/documents/{v1['document_id']}/versions/{v1['id']}/activate",
                headers=col_hdr,
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/matters/{m_id}/citations",
                headers=col_hdr,
                json={
                    "citation_key": "cit-no",
                    "document_id": v1["document_id"],
                    "document_version_id": v1["id"],
                    "page": 1,
                    "offset_start": 0,
                    "offset_end": 5,
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/matters/{m_id}/members",
                headers=col_hdr,
                json={"email": "alice.rbac@lex.example", "role": "viewer"},
            ).status_code
            == 403
        )
        assert client.get(f"/api/v1/matters/{m_id}/audit-events", headers=col_hdr).status_code == 403

        # Promote colleague to 'editor' -> edits work, owner-only routes still 403
        assert (
            client.post(
                f"/api/v1/matters/{m_id}/members",
                headers=alice_hdr,
                json={"email": "colleague@lex.example", "role": "editor"},
            ).status_code
            == 201
        )
        assert client.patch(f"/api/v1/matters/{m_id}", headers=col_hdr, json={"title": "Edited"}).status_code == 200
        assert client.get(f"/api/v1/matters/{m_id}/audit-events", headers=col_hdr).status_code == 403

        # Last remaining owner cannot demote themselves
        self_demote = client.post(
            f"/api/v1/matters/{m_id}/members",
            headers=alice_hdr,
            json={"email": "alice.rbac@lex.example", "role": "viewer"},
        )
        assert self_demote.status_code == 409


def test_sec05_cross_matter_idor_object_confusion(tmp_path: pathlib.Path) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        alice = _register_user(client, "idor@lex.example", "IdorPass!1234", "Alice IDOR")
        bob = _register_user(client, "idor.bob@lex.example", "IdorBobPass!1", "Bob IDOR")
        a_hdr = {"Authorization": f"Bearer {alice['access_token']}"}
        b_hdr = {"Authorization": f"Bearer {bob['access_token']}"}
        a_org = alice["organizations"][0]["id"]
        b_org = bob["organizations"][0]["id"]

        m1 = client.post("/api/v1/matters", headers=a_hdr, json={"organization_id": a_org, "matter_code": "m1", "title": "M1"}).json()["id"]
        m2 = client.post("/api/v1/matters", headers=a_hdr, json={"organization_id": a_org, "matter_code": "m2", "title": "M2"}).json()["id"]
        m3 = client.post("/api/v1/matters", headers=b_hdr, json={"organization_id": b_org, "matter_code": "m3", "title": "M3"}).json()["id"]

        t2 = "Matter 2 private settlement clause."
        v2 = client.post(
            f"/api/v1/matters/{m2}/documents/versions",
            headers=a_hdr,
            json={
                "document_key": "m2-doc",
                "title": "M2 Doc",
                "version_label": "v1",
                "filename": "m2.pdf",
                "storage_uri": "vault://m2/m2.pdf",
                "sha256": hashlib.sha256(t2.encode()).hexdigest(),
                "extracted_text": t2,
            },
        ).json()
        client.post(
            f"/api/v1/matters/{m2}/citations",
            headers=a_hdr,
            json={"citation_key": "m2-cit", "document_id": v2["document_id"], "document_version_id": v2["id"], "page": 1, "offset_start": 0, "offset_end": 8},
        )
        t3 = "Foreign Org Bob secret."
        v3 = client.post(
            f"/api/v1/matters/{m3}/documents/versions",
            headers=b_hdr,
            json={
                "document_key": "m3-doc",
                "title": "M3 Doc",
                "version_label": "v1",
                "filename": "m3.pdf",
                "storage_uri": "vault://m3/m3.pdf",
                "sha256": hashlib.sha256(t3.encode()).hexdigest(),
                "extracted_text": t3,
            },
        ).json()

        # Alice cannot address M2 or M3 documents/versions/citations through M1 routes
        for doc_id, ver_id in [(v2["document_id"], v2["id"]), (v3["document_id"], v3["id"])]:
            assert client.get(f"/api/v1/matters/{m1}/documents/{doc_id}/versions", headers=a_hdr).status_code == 404
            assert client.post(f"/api/v1/matters/{m1}/documents/{doc_id}/versions/{ver_id}/activate", headers=a_hdr).status_code == 404
            assert (
                client.post(
                    f"/api/v1/matters/{m1}/citations",
                    headers=a_hdr,
                    json={"citation_key": "mixed", "document_id": doc_id, "document_version_id": ver_id, "page": 1, "offset_start": 0, "offset_end": 5},
                ).status_code
                == 404
            )
        assert client.get(f"/api/v1/matters/{m1}/citations/m2-cit", headers=a_hdr).status_code == 404


def test_sec06_scoped_citation_uniqueness_and_single_active_db_constraints(tmp_path: pathlib.Path) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        alice = _register_user(client, "sc.a@lex.example", "AliceScoped!1", "Alice")
        bob = _register_user(client, "sc.b@lex.example", "BobScoped!2", "Bob")
        a_hdr = {"Authorization": f"Bearer {alice['access_token']}"}
        b_hdr = {"Authorization": f"Bearer {bob['access_token']}"}
        m_a = client.post("/api/v1/matters", headers=a_hdr, json={"organization_id": alice["organizations"][0]["id"], "matter_code": "ma", "title": "MA"}).json()["id"]
        m_b = client.post("/api/v1/matters", headers=b_hdr, json={"organization_id": bob["organizations"][0]["id"], "matter_code": "mb", "title": "MB"}).json()["id"]

        txt = "Agreed clause text for test."
        v_a = client.post(
            f"/api/v1/matters/{m_a}/documents/versions",
            headers=a_hdr,
            json={"document_key": "d", "title": "D", "version_label": "v1", "filename": "a.pdf", "storage_uri": "vault://ma/a.pdf", "sha256": hashlib.sha256(txt.encode()).hexdigest(), "extracted_text": txt},
        ).json()
        v_b = client.post(
            f"/api/v1/matters/{m_b}/documents/versions",
            headers=b_hdr,
            json={"document_key": "d", "title": "D", "version_label": "v1", "filename": "b.pdf", "storage_uri": "vault://mb/b.pdf", "sha256": hashlib.sha256(txt.encode()).hexdigest(), "extracted_text": txt},
        ).json()

        # Identical citation_key across isolated matters BOTH succeed (201)
        ca = client.post(f"/api/v1/matters/{m_a}/citations", headers=a_hdr, json={"citation_key": "shared-cit", "document_id": v_a["document_id"], "document_version_id": v_a["id"], "page": 1, "offset_start": 0, "offset_end": 6})
        cb = client.post(f"/api/v1/matters/{m_b}/citations", headers=b_hdr, json={"citation_key": "shared-cit", "document_id": v_b["document_id"], "document_version_id": v_b["id"], "page": 1, "offset_start": 0, "offset_end": 6})
        assert ca.status_code == 201
        assert cb.status_code == 201

        # Duplicate citation_key within SAME matter returns clean 409 (never 500)
        dup_cit = client.post(f"/api/v1/matters/{m_a}/citations", headers=a_hdr, json={"citation_key": "shared-cit", "document_id": v_a["document_id"], "document_version_id": v_a["id"], "page": 1, "offset_start": 0, "offset_end": 6})
        assert dup_cit.status_code == 409

        # Duplicate version_label returns clean 409
        dup_ver = client.post(
            f"/api/v1/matters/{m_a}/documents/versions",
            headers=a_hdr,
            json={"document_key": "d", "title": "D", "version_label": "v1", "filename": "a2.pdf", "storage_uri": "vault://ma/a2.pdf", "sha256": hashlib.sha256(b"2").hexdigest(), "extracted_text": "2"},
        )
        assert dup_ver.status_code == 409

        # DB partial unique index forbids two is_active=True rows for same document
        with app.state.session_factory() as db:
            db.add(
                DocumentVersion(
                    document_id=v_a["document_id"],
                    organization_id=v_a["organization_id"],
                    matter_id=v_a["matter_id"],
                    version_label="v2-illegal-second-active",
                    filename="illegal.pdf",
                    storage_uri="vault://ma/illegal.pdf",
                    sha256=hashlib.sha256(b"illegal").hexdigest(),
                    is_active=True,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()


def test_sec07_rate_limiting_and_uniform_auth_errors(tmp_path: pathlib.Path) -> None:
    db_file = tmp_path / "rl.sqlite3"
    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{db_file.as_posix()}",
        session_secret="rate-limit-test-secret-0123456789abcdef0123456789",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        auth_rate_limit_max_attempts=3,
        auth_rate_limit_window_seconds=300,
    )
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        reg = _register_user(client, "rl@lex.example", "RateLimitPass!1", "RL User")
        hdr = {"Authorization": f"Bearer {reg['access_token']}"}
        m_id = client.post("/api/v1/matters", headers=hdr, json={"organization_id": reg["organizations"][0]["id"], "matter_code": "rl-m", "title": "RL"}).json()["id"]

        # Uniform 403 on non-existent user vs external user when granting matter access
        ext = client.post("/api/v1/auth/register", json={"email": "ext@other.example", "full_name": "Ext", "password": "OtherUserPass!1"})
        assert ext.status_code == 201
        r_missing = client.post(f"/api/v1/matters/{m_id}/members", headers=hdr, json={"email": "nobody@none.example", "role": "viewer"})
        r_outside = client.post(f"/api/v1/matters/{m_id}/members", headers=hdr, json={"email": "ext@other.example", "role": "viewer"})
        assert r_missing.status_code == 403
        assert r_outside.status_code == 403
        assert r_missing.json()["detail"] == r_outside.json()["detail"]

        # Third register call from same IP hits max_attempts=3 -> 4th returns 429 + Retry-After
        reg3 = client.post("/api/v1/auth/register", json={"email": "u3@lex.example", "full_name": "U3", "password": "UserThreePass!1"})
        assert reg3.status_code == 201
        reg4 = client.post("/api/v1/auth/register", json={"email": "u4@lex.example", "full_name": "U4", "password": "UserFourPass!1"})
        assert reg4.status_code == 429
        assert "Retry-After" in reg4.headers

        # Login brute force: unknown email and wrong password give identical 401; 4th login hits 429
        l1 = client.post("/api/v1/auth/login", json={"email": "rl@lex.example", "password": "wrong"})
        l2 = client.post("/api/v1/auth/login", json={"email": "missing@lex.example", "password": "wrong"})
        l3 = client.post("/api/v1/auth/login", json={"email": "rl@lex.example", "password": "wrong"})
        assert l1.status_code == l2.status_code == l3.status_code == 401
        assert l1.json()["detail"] == l2.json()["detail"]
        l4 = client.post("/api/v1/auth/login", json={"email": "rl@lex.example", "password": "wrong"})
        assert l4.status_code == 429
        assert "Retry-After" in l4.headers


def test_sec08_web_hardening_docs_cors_storage_uri_body_limit_and_headers(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    monkeypatch.setenv("VAIDH_ENV", "production")
    monkeypatch.setenv("VAIDH_DATABASE_URL", "postgresql+psycopg://u:p@db.internal:5432/vaidh")
    monkeypatch.setenv("VAIDH_SESSION_SECRET", "prod-cors-test-secret-0123456789abcdef0123456789")
    monkeypatch.setenv("VAIDH_CORS_ORIGINS", "*")
    with pytest.raises(RuntimeError, match="Wildcard"):
        RuntimeConfig.from_env(tmp_path)
    monkeypatch.delenv("VAIDH_ENV", raising=False)
    monkeypatch.delenv("VAIDH_DATABASE_URL", raising=False)
    monkeypatch.delenv("VAIDH_SESSION_SECRET", raising=False)
    monkeypatch.delenv("VAIDH_CORS_ORIGINS", raising=False)

    db_file = tmp_path / "prod_web.sqlite3"
    rt_prod = RuntimeConfig(
        env="production",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{db_file.as_posix()}",
        session_secret="prod-web-hardening-secret-0123456789abcdef01234567",
        session_ttl_hours=24,
        cookie_secure=True,
        cors_origins=("https://vaidh.example",),
        api_host="127.0.0.1",
        api_port=8000,
        max_request_body_bytes=2048,
        max_extracted_text_chars=500,
    )
    app = create_app(runtime_config=rt_prod, auto_migrate=True)

    @app.get("/_test_boom")
    def _boom():
        raise RuntimeError("C:\\secret\\local\\path\\should_never_leak")

    with TestClient(app, raise_server_exceptions=False) as client:
        # Docs disabled in production
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        # Security headers on healthz & /api/v1/
        hz = client.get("/healthz")
        assert hz.status_code == 200
        assert hz.headers["X-Content-Type-Options"] == "nosniff"
        assert hz.headers["X-Frame-Options"] == "DENY"
        assert "Strict-Transport-Security" in hz.headers

        # Unhandled exception sanitized
        boom = client.get("/_test_boom")
        assert boom.status_code == 500
        assert "should_never_leak" not in boom.text
        assert "error_id" in boom.json()

        # Body size limit 413
        huge_body = {"email": "a@b.example", "full_name": "A" * 3000, "password": "StrongPassword!1"}
        r_413 = client.post("/api/v1/auth/register", json=huge_body)
        assert r_413.status_code == 413

        # Register cleanly and check Cache-Control + invalid storage_uri rejection
        reg = _register_user(client, "webhard@lex.example", "WebHardPass!123", "Web Hard")
        hdr = {"Authorization": f"Bearer {reg['access_token']}"}
        me = client.get("/api/v1/auth/me", headers=hdr)
        assert me.headers["Cache-Control"] == "no-store"
        m_id = client.post("/api/v1/matters", headers=hdr, json={"organization_id": reg["organizations"][0]["id"], "matter_code": "wh-1", "title": "WH"}).json()["id"]

        for bad_uri in (
            "file:///etc/passwd",
            "C:\\Windows\\win.ini",
            "http://169.254.169.254/latest/meta-data",
            "https://evil.example/doc.pdf",
            "vault://../escape.pdf",
            "s3://external-bucket/doc.pdf",
        ):
            r_bad = client.post(
                f"/api/v1/matters/{m_id}/documents/versions",
                headers=hdr,
                json={
                    "document_key": "doc",
                    "title": "Doc",
                    "version_label": "v1",
                    "filename": "doc.pdf",
                    "storage_uri": bad_uri,
                    "sha256": hashlib.sha256(b"x").hexdigest(),
                    "extracted_text": "short",
                },
            )
            assert r_bad.status_code == 422, f"Expected 422 for {bad_uri}, got {r_bad.status_code}"


def test_sec09_audit_immutability_and_recursive_scrubbing(tmp_path: pathlib.Path) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    with TestClient(app) as client:
        reg = _register_user(client, "audit@lex.example", "AuditPass!1234", "Audit Owner")
        hdr = {"Authorization": f"Bearer {reg['access_token']}"}
        org_id = reg["organizations"][0]["id"]
        m_id = client.post("/api/v1/matters", headers=hdr, json={"organization_id": org_id, "matter_code": "aud-1", "title": "Audit"}).json()["id"]

        # API forbids updating or deleting audit events
        assert client.delete(f"/api/v1/matters/{m_id}/audit-events", headers=hdr).status_code == 405
        assert client.patch(f"/api/v1/matters/{m_id}/audit-events", headers=hdr).status_code == 405
        assert client.put(f"/api/v1/matters/{m_id}/audit-events", headers=hdr).status_code == 405

        with app.state.session_factory() as db:
            ev = record_db_audit(
                db,
                event_type="nested_scrub_test",
                outcome="allowed",
                organization_id=org_id,
                active_matter_id=m_id,
                reason="Check nested secret stripping.",
                metadata={
                    "safe_key": "safe_value",
                    "nested": {
                        "user_password_hash": "super-secret-hash",
                        "raw_token": "tok-123",
                        "extracted_text": "CONFIDENTIAL PRIVATE LEGAL TEXT",
                        "ok_child": "visible",
                    },
                },
            )
            db.commit()
            ev_id = ev.id

            # Verify nested sensitive fields were stripped
            assert ev.metadata_json["safe_key"] == "safe_value"
            assert ev.metadata_json["nested"] == {"ok_child": "visible"}

            # Verify DB trigger prevents UPDATE or DELETE on security_audit_events
            with pytest.raises(DBAPIError, match="append-only"):
                db.execute(
                    text("UPDATE security_audit_events SET reason = 'tampered' WHERE id = :id"),
                    {"id": ev_id},
                )
            db.rollback()
            with pytest.raises(DBAPIError, match="append-only"):
                db.execute(text("DELETE FROM security_audit_events WHERE id = :id"), {"id": ev_id})
            db.rollback()


def test_sec11_db_active_version_ownership_integrity_sqlite(tmp_path: pathlib.Path) -> None:
    """Verify SQLite triggers & constraints enforce document/matter/org match directly in SQL."""
    db_file = tmp_path / "ownership_integrity.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    run_migrations(db_url, project_root=REPO_ROOT)

    engine = create_db_engine(db_url)
    with engine.begin() as conn:
        now_sql = "2026-12-25T12:00:00Z"
        conn.execute(
            text("INSERT INTO organizations (id, slug, name, is_demo, created_at) VALUES (:id, :s, :n, 0, :ts)"),
            [
                {"id": "org-1", "s": "org-1", "n": "Org 1", "ts": now_sql},
                {"id": "org-2", "s": "org-2", "n": "Org 2", "ts": now_sql},
            ],
        )
        conn.execute(
            text(
                "INSERT INTO matters (id, organization_id, matter_code, title, status, is_demo, created_at, updated_at) "
                "VALUES (:id, :org, :code, :t, 'active', 0, :ts, :ts)"
            ),
            [
                {"id": "mat-1a", "org": "org-1", "code": "m1a", "t": "M1A", "ts": now_sql},
                {"id": "mat-1b", "org": "org-1", "code": "m1b", "t": "M1B", "ts": now_sql},
                {"id": "mat-2", "org": "org-2", "code": "m2", "t": "M2", "ts": now_sql},
            ],
        )
        # Insert documents with NULL active_version_id (must succeed)
        conn.execute(
            text(
                "INSERT INTO documents (id, organization_id, matter_id, document_key, title, document_type, active_version_id, created_at, updated_at) "
                "VALUES (:id, :org, :mat, :k, :t, 'brief', NULL, :ts, :ts)"
            ),
            [
                {"id": "doc-1", "org": "org-1", "mat": "mat-1a", "k": "d1", "t": "D1", "ts": now_sql},
                {"id": "doc-2", "org": "org-1", "mat": "mat-1a", "k": "d2", "t": "D2", "ts": now_sql},
                {"id": "doc-m1b", "org": "org-1", "mat": "mat-1b", "k": "dm1b", "t": "DM1B", "ts": now_sql},
                {"id": "doc-org2", "org": "org-2", "mat": "mat-2", "k": "dorg2", "t": "DORG2", "ts": now_sql},
            ],
        )
        sha = "a" * 64
        conn.execute(
            text(
                "INSERT INTO document_versions "
                "(id, document_id, organization_id, matter_id, version_label, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                "VALUES (:id, :doc, :org, :mat, 'v1', 'f.pdf', 'vault://m/f.pdf', :sha, 1, '{}', :ts)"
            ),
            [
                {"id": "ver-doc1", "doc": "doc-1", "org": "org-1", "mat": "mat-1a", "sha": sha, "ts": now_sql},
                {"id": "ver-doc2", "doc": "doc-2", "org": "org-1", "mat": "mat-1a", "sha": sha, "ts": now_sql},
                {"id": "ver-mat1b", "doc": "doc-m1b", "org": "org-1", "mat": "mat-1b", "sha": sha, "ts": now_sql},
                {"id": "ver-org2", "doc": "doc-org2", "org": "org-2", "mat": "mat-2", "sha": sha, "ts": now_sql},
            ],
        )
        # Document referencing its OWN version succeeds
        conn.execute(text("UPDATE documents SET active_version_id = 'ver-doc1' WHERE id = 'doc-1'"))
        assert conn.execute(text("SELECT active_version_id FROM documents WHERE id = 'doc-1'")).scalar_one() == "ver-doc1"

    # Cross-document, cross-matter, and cross-organization references MUST fail in raw SQL
    with engine.connect() as conn:
        for bad_ver in ("ver-doc2", "ver-mat1b", "ver-org2"):
            with pytest.raises(DBAPIError, match="active_version_id"):
                conn.execute(text("UPDATE documents SET active_version_id = :v WHERE id = 'doc-1'"), {"v": bad_ver})
            conn.rollback()

        # Direct INSERT with mismatched active_version_id also rejected
        with pytest.raises(DBAPIError, match="active_version_id"):
            conn.execute(
                text(
                    "INSERT INTO documents (id, organization_id, matter_id, document_key, title, document_type, active_version_id, created_at, updated_at) "
                    "VALUES ('doc-bad', 'org-1', 'mat-1a', 'dbad', 'Bad', 'brief', 'ver-doc2', '2026-12-25T12:00:00Z', '2026-12-25T12:00:00Z')"
                )
            )
        conn.rollback()

        # Mutating referenced version ownership rejected
        with pytest.raises(DBAPIError, match="ownership"):
            conn.execute(text("UPDATE document_versions SET document_id = 'doc-2' WHERE id = 'ver-doc1'"))
        conn.rollback()

        # Deleting referenced version clears active_version_id cleanly to NULL via ON DELETE SET NULL
        conn.execute(text("DELETE FROM document_versions WHERE id = 'ver-doc1'"))
        conn.commit()
        after_del = conn.execute(text("SELECT active_version_id FROM documents WHERE id = 'doc-1'")).scalar_one()
        assert after_del is None
    engine.dispose()


def test_sec12_trusted_proxy_client_ip_and_spoofed_xff_rate_limiting(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    with monkeypatch.context() as mp:
        mp.setenv("VAIDH_TRUSTED_PROXIES", "not-a-valid-cidr")
        with pytest.raises(RuntimeError, match="VAIDH_TRUSTED_PROXIES"):
            RuntimeConfig.from_env(tmp_path)

    def _with_peer(asgi_app, peer_ip: str):
        async def _wrapped(scope, receive, send):
            if scope.get("type") == "http":
                scope = dict(scope)
                scope["client"] = (peer_ip, 54321)
            await asgi_app(scope, receive, send)

        return _wrapped

    # Case 1: Empty trusted_proxies -> direct requests ignore X-Forwarded-For completely
    rt_no_proxy = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{(tmp_path / 'proxy_none.sqlite3').as_posix()}",
        session_secret="proxy-test-secret-0123456789abcdef0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        auth_rate_limit_max_attempts=3,
        auth_rate_limit_window_seconds=300,
        trusted_proxies=(),
    )
    app_no_proxy = create_app(runtime_config=rt_no_proxy, auto_migrate=True)
    with TestClient(_with_peer(app_no_proxy, "198.51.100.77")) as direct_client:
        for i in range(3):
            r = direct_client.post(
                "/api/v1/auth/login",
                headers={"X-Forwarded-For": f"203.0.113.{i + 1}"},
                json={"email": f"u{i}@lex.example", "password": "wrong"},
            )
            assert r.status_code == 401
        # Spoofing a 4th X-Forwarded-For IP cannot bypass per-IP rate limit
        blocked = direct_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "203.0.113.99"},
            json={"email": "u99@lex.example", "password": "wrong"},
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers

    # Case 2: Configured trusted proxy CIDR ("10.0.0.0/8")
    rt_trusted = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{(tmp_path / 'proxy_trusted.sqlite3').as_posix()}",
        session_secret="proxy-trusted-secret-0123456789abcdef0123456789",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        auth_rate_limit_max_attempts=3,
        auth_rate_limit_window_seconds=300,
        trusted_proxies=("10.0.0.0/8",),
    )
    app_trusted = create_app(runtime_config=rt_trusted, auto_migrate=True)

    # Untrusted peer cannot spoof XFF even when trusted_proxies is configured
    with TestClient(_with_peer(app_trusted, "192.0.2.44")) as rogue_peer:
        for i in range(3):
            assert (
                rogue_peer.post(
                    "/api/v1/auth/login",
                    headers={"X-Forwarded-For": f"198.51.100.{i + 10}"},
                    json={"email": f"r{i}@lex.example", "password": "wrong"},
                ).status_code
                == 401
            )
        assert (
            rogue_peer.post(
                "/api/v1/auth/login",
                headers={"X-Forwarded-For": "198.51.100.250"},
                json={"email": "r99@lex.example", "password": "wrong"},
            ).status_code
            == 429
        )

    # Trusted proxy peer ("10.0.1.5") uses right-most non-trusted IP across multi-hop chain:
    # Attacker spoofing left-hand IPs cannot escape bucket of actual edge IP "203.0.113.50"
    with TestClient(_with_peer(app_trusted, "10.0.1.5")) as proxied_client:
        for i in range(3):
            assert (
                proxied_client.post(
                    "/api/v1/auth/login",
                    headers={"X-Forwarded-For": f"198.51.100.{i + 1}, 203.0.113.50, 10.0.9.1"},
                    json={"email": f"p{i}@lex.example", "password": "wrong"},
                ).status_code
                == 401
            )
        blocked_proxy = proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.222, 203.0.113.50, 10.0.9.2"},
            json={"email": "p99@lex.example", "password": "wrong"},
        )
        assert blocked_proxy.status_code == 429
        assert "Retry-After" in blocked_proxy.headers

        # Different authentic client IP behind trusted proxy is NOT blocked by 203.0.113.50's bucket
        other_client = proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "203.0.113.51, 10.0.9.1"},
            json={"email": "other@lex.example", "password": "wrong"},
        )
        assert other_client.status_code == 401

        # Malformed right-most XFF falls back safely to trusted proxy peer IP ("10.0.1.5")
        for i in range(3):
            assert (
                proxied_client.post(
                    "/api/v1/auth/login",
                    headers={"X-Forwarded-For": f"198.51.100.{i}, injected;bad"},
                    json={"email": f"m{i}@lex.example", "password": "wrong"},
                ).status_code
                == 401
            )
        assert (
            proxied_client.post(
                "/api/v1/auth/login",
                headers={"X-Forwarded-For": "injected;bad2"},
                json={"email": "m99@lex.example", "password": "wrong"},
            ).status_code
            == 429
        )
