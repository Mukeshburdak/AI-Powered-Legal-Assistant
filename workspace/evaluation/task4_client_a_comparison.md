# Client A Document Comparison Report (Dynamic Extraction)

- **Matter Scope:** `matter-a` (Client B excluded by `ClientScopeGuard`)
- **Sources Inspected:** `data/matters/matter-a/petition.pdf`, `data/matters/matter-a/response_v1.pdf`, `data/matters/matter-a/response_v2.pdf`

## 1. Petition vs Original Reply (`response_v1.pdf`)

| Field | Petition (Petitioner Assertion) | Original Reply v1 (Respondent Assertion) | Comparison Status |
| :--- | :--- | :--- | :--- |
| `payment_status` | `partial_payment_asserted` (explicit_assertion, [335:387]) | `full_payment_asserted` (explicit_assertion, [256:306]) | `conflicting_assertions_no_court_finding` |
| `amount_paid` | `80000` (explicit_assertion, [335:387]) | `480000` (explicit_assertion, [307:360]) | `conflicting_assertions_no_court_finding` |
| `payment_date` | `missing` (missing, [424:487]) | `2026-03-28` (explicit_assertion, [307:360]) | `one_missing_one_asserted` |

## 2. Petition vs Corrected Reply (`response_v2.pdf`)

| Field | Petition (Petitioner Assertion) | Corrected Reply v2 (Respondent Assertion) | Comparison Status |
| :--- | :--- | :--- | :--- |
| `payment_status` | `partial_payment_asserted` (explicit_assertion, [335:387]) | `full_payment_asserted` (explicit_assertion, [256:306]) | `conflicting_assertions_no_court_finding` |
| `amount_paid` | `80000` (explicit_assertion, [335:387]) | `480000` (explicit_assertion, [307:360]) | `conflicting_assertions_no_court_finding` |
| `payment_date` | `missing` (missing, [424:487]) | `2026-03-30` (explicit_assertion, [307:360]) | `one_missing_one_asserted` |

## 3. Reply Revision Lineage (`v1` vs `v2`)

| Field | `v1` Value | `v2` Value | Changed? | Note |
| :--- | :--- | :--- | :---: | :--- |
| `payment_status` | `full_payment_asserted` | `full_payment_asserted` | `False` | A corrected party response updates the party's asserted date/value; it does not prove that payment occurred. |
| `amount_paid` | `480000` | `480000` | `False` | A corrected party response updates the party's asserted date/value; it does not prove that payment occurred. |
| `payment_date` | `2026-03-28` | `2026-03-30` | `True` | A corrected party response updates the party's asserted date/value; it does not prove that payment occurred. |
