"""Source-backed NetworkX Knowledge Graph and GraphRAG retriever over 10-15 public corpus records."""

from __future__ import annotations

import json
import logging
import pathlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import networkx as nx

from vaidh.retrieval.filters import RetrievalResult, SearchFilters, matches_filters
from vaidh.retrieval.sparse import BM25Retriever

logger = logging.getLogger("vaidh.graph.knowledge_graph")

# Default 12 public corpus records selected dynamically via BM25 top hits (Q01, Q04, Q07, Q09)
# plus the three statutory extracts — strictly without reading retrieval_reference_passages.jsonl.
DEFAULT_GRAPH_RECORD_IDS: tuple[str, ...] = (
    "statute-contract-extract",
    "statute-arbitration-extract",
    "statute-limitation-extract",
    "sc-2438a5933b0f5db1",
    "sc-796c056cd27c4167",
    "sc-7e4e483983b04ca5",
    "sc-26aa2adfaf277f30",
    "sc-efbf193a24e75f12",
    "sc-ab2a746e4d3deaf9",
    "sc-d49d61fc4803b680",
    "sc-8fcec41b4f558d04",
    "sc-03d72be4fab2889e",
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+")

SECTION_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "STATUTE_SECTION::ContractAct_S74",
        re.compile(r"\b(?:Sections?|s\.)\s*74\b", re.IGNORECASE),
        "Section 74 (Indian Contract Act, 1872)",
    ),
    (
        "STATUTE_SECTION::ContractAct_S73",
        re.compile(r"\b(?:Sections?|s\.)\s*73\b", re.IGNORECASE),
        "Section 73 (Indian Contract Act, 1872)",
    ),
    (
        "STATUTE_SECTION::ContractAct_S56",
        re.compile(r"\b(?:Sections?|s\.)\s*56\b", re.IGNORECASE),
        "Section 56 (Indian Contract Act, 1872)",
    ),
    (
        "STATUTE_SECTION::ArbitrationAct_S11",
        re.compile(r"\b(?:Sections?|s\.)\s*11\b", re.IGNORECASE),
        "Section 11 (Arbitration and Conciliation Act, 1996)",
    ),
    (
        "STATUTE_SECTION::ArbitrationAct_S8",
        re.compile(r"\b(?:Sections?|s\.)\s*8\b", re.IGNORECASE),
        "Section 8 (Arbitration and Conciliation Act, 1996)",
    ),
]

CONCEPT_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("CONCEPT::Penalty_vs_PreEstimate", re.compile(r"\b(?:penalty|genuine\s+pre-?estimate|reasonable\s+compensation)\b", re.IGNORECASE), "Penalty vs Genuine Pre-Estimate"),
    ("CONCEPT::NoDues_Discharge", re.compile(r"\b(?:no\s+due\s+certificate|no-?claim\s+certificate|full\s+and\s+final\s+(?:discharge|settlement)|accord\s+and\s+satisfaction)\b", re.IGNORECASE), "No-Dues Certificate / Full-and-Final Settlement"),
    ("CONCEPT::Impossibility_Frustration", re.compile(r"\b(?:doctrine\s+of\s+frustration|impossibility\s+of\s+performance|physical\s+or\s+literal\s+impossibility)\b", re.IGNORECASE), "Impossibility & Frustration of Contract"),
]


@dataclass(frozen=True)
class GraphPathExplanation:
    """Single traversed graph path with exact supporting source text per hop."""

    nodes: list[str]
    relations: list[dict[str, Any]]
    retrieved_chunk_id: str | None = None
    retrieved_document_id: str | None = None
    blocked_by_filter_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphSearchOutput:
    """Output of GraphRAG retrieval comparison (with paths and expanded results)."""

    query: str
    graph_enabled: bool
    results: list[RetrievalResult]
    examined_paths: list[GraphPathExplanation] = field(default_factory=list)
    added_chunk_ids: list[str] = field(default_factory=list)
    contribution_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "graph_enabled": self.graph_enabled,
            "results": [r.to_dict() for r in self.results],
            "examined_paths": [p.to_dict() for p in self.examined_paths],
            "added_chunk_ids": self.added_chunk_ids,
            "contribution_note": self.contribution_note,
        }


def select_graph_record_ids(
    bm25_retriever: BM25Retriever,
    queries: list[dict[str, Any]],
    target_qids: tuple[str, ...] = ("Q01", "Q04", "Q07", "Q09"),
    min_records: int = 10,
    max_records: int = 15,
) -> list[str]:
    """Select 10-15 public corpus records dynamically from BM25 results + statutory extracts."""
    selected: list[str] = [
        "statute-contract-extract",
        "statute-arbitration-extract",
        "statute-limitation-extract",
    ]
    q_by_id = {q["query_id"]: q for q in queries}
    for qid in target_qids:
        q = q_by_id.get(qid)
        if not q:
            continue
        hits = bm25_retriever.search(q["question"], top_k=8, filters=SearchFilters.from_query_row(q))
        for hit in hits:
            if hit.document_id not in selected:
                selected.append(hit.document_id)
            if len(selected) >= max_records:
                break
        if len(selected) >= max_records:
            break

    if len(selected) < min_records:
        for doc_id in DEFAULT_GRAPH_RECORD_IDS:
            if doc_id not in selected:
                selected.append(doc_id)
            if len(selected) >= min_records:
                break
    return selected[:max_records]


class LegalKnowledgeGraph:
    """Source-backed NetworkX MultiDiGraph over 10-15 public legal corpus records."""

    def __init__(self, graph: nx.MultiDiGraph | None = None, selected_record_ids: list[str] | None = None) -> None:
        self.graph = graph if graph is not None else nx.MultiDiGraph()
        self.selected_record_ids = selected_record_ids or []

    @classmethod
    def build_from_corpus(
        cls,
        documents_jsonl_path: pathlib.Path | str,
        selected_record_ids: list[str],
    ) -> "LegalKnowledgeGraph":
        """Build graph strictly from documents.jsonl text for the 10-15 selected records."""
        if not (10 <= len(selected_record_ids) <= 15):
            raise ValueError(f"Graph must cover 10-15 records; got {len(selected_record_ids)}")

        target_set = set(selected_record_ids)
        records_by_id: dict[str, dict[str, Any]] = {}
        with pathlib.Path(documents_jsonl_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec["document_id"] in target_set:
                    records_by_id[rec["document_id"]] = rec

        g = nx.MultiDiGraph()

        # 1. Add document nodes with provenance metadata
        for doc_id in selected_record_ids:
            rec = records_by_id.get(doc_id)
            if rec is None:
                raise KeyError(f"Selected graph document_id not found in corpus: {doc_id}")
            node_id = f"DOC::{doc_id}"
            g.add_node(
                node_id,
                node_type="document",
                document_id=doc_id,
                document_type=rec["document_type"],
                title=rec.get("title") or doc_id,
                court=rec.get("court"),
                decision_date=rec.get("decision_date"),
                case_family_id=rec.get("case_family_id"),
                source_document_id=doc_id,
                offset_start=0,
                offset_end=min(240, len(rec["text"])),
                supporting_text=rec["text"][:240],
            )

        # 2. Extract statutory section definitions directly from statutory extract text
        statute_section_defs: list[tuple[str, str, re.Pattern[str]]] = [
            ("statute-contract-extract", "STATUTE_SECTION::ContractAct_S74", re.compile(r"74\.\s+Compensation for breach of contract where penalty stipulated for\.")),
            ("statute-contract-extract", "STATUTE_SECTION::ContractAct_S73", re.compile(r"73\.\s+Compensation for loss or damage caused by breach of contract\.")),
            ("statute-contract-extract", "STATUTE_SECTION::ContractAct_S56", re.compile(r"56\.\s+Agreement to do impossible act\.")),
            ("statute-arbitration-extract", "STATUTE_SECTION::ArbitrationAct_S11", re.compile(r"11\.\s+Appointment of arbitrators\.")),
            ("statute-arbitration-extract", "STATUTE_SECTION::ArbitrationAct_S8", re.compile(r"8\.\s+Power to refer parties to arbitration where there is an arbitration agreement\.")),
        ]

        label_lookup = {n: lbl for n, _, lbl in SECTION_PATTERNS}
        for doc_id, sec_node, heading_re in statute_section_defs:
            rec = records_by_id.get(doc_id)
            if not rec:
                continue
            text = rec["text"]
            m = heading_re.search(text)
            if m:
                start = m.start()
                end = min(len(text), start + 520)
                snippet = text[start:end]
                g.add_node(
                    sec_node,
                    node_type="statute_section",
                    label=label_lookup.get(sec_node, sec_node),
                    source_document_id=doc_id,
                    offset_start=start,
                    offset_end=end,
                    supporting_text=snippet,
                )
                # Bidirectional traceable link between statutory section and its extract document
                g.add_edge(
                    sec_node,
                    f"DOC::{doc_id}",
                    relation="defined_in",
                    source_document_id=doc_id,
                    offset_start=start,
                    offset_end=end,
                    supporting_text=snippet,
                )
                g.add_edge(
                    f"DOC::{doc_id}",
                    sec_node,
                    relation="defines_section",
                    source_document_id=doc_id,
                    offset_start=start,
                    offset_end=end,
                    supporting_text=snippet,
                )

        # 3. Extract sentence-level citations and legal concepts from judgments (never mere doc co-occurrence)
        for doc_id, rec in records_by_id.items():
            if rec["document_type"] != "judgment":
                continue
            text = rec["text"]
            doc_node = f"DOC::{doc_id}"

            # Walk sentence spans with exact Unicode offsets
            cursor = 0
            added_edges_for_doc: set[tuple[str, str]] = set()
            for sent in SENTENCE_SPLIT_RE.split(text):
                if not sent:
                    continue
                idx = text.find(sent, cursor)
                if idx == -1:
                    continue
                s_start = idx
                s_end = idx + len(sent)
                cursor = s_end

                # Statutory section citation in this exact sentence
                for sec_node, pat, sec_label in SECTION_PATTERNS:
                    if (doc_node, sec_node) in added_edges_for_doc:
                        continue
                    if pat.search(sent):
                        # Disambiguate Contract Act vs Arbitration Act if needed using context/section number
                        if sec_node.startswith("STATUTE_SECTION::ArbitrationAct") and "arbitration" not in text.lower():
                            continue
                        if sec_node not in g:
                            g.add_node(
                                sec_node,
                                node_type="statute_section",
                                label=sec_label,
                                source_document_id=doc_id,
                                offset_start=s_start,
                                offset_end=s_end,
                                supporting_text=sent,
                            )
                        g.add_edge(
                            doc_node,
                            sec_node,
                            relation="cites_provision",
                            source_document_id=doc_id,
                            offset_start=s_start,
                            offset_end=s_end,
                            supporting_text=sent,
                        )
                        g.add_edge(
                            sec_node,
                            doc_node,
                            relation="cited_by_judgment",
                            source_document_id=doc_id,
                            offset_start=s_start,
                            offset_end=s_end,
                            supporting_text=sent,
                        )
                        added_edges_for_doc.add((doc_node, sec_node))

                # Legal concept discussed in this exact sentence
                for concept_node, pat, concept_label in CONCEPT_PATTERNS:
                    if (doc_node, concept_node) in added_edges_for_doc:
                        continue
                    if pat.search(sent):
                        if concept_node not in g:
                            g.add_node(
                                concept_node,
                                node_type="legal_concept",
                                label=concept_label,
                                source_document_id=doc_id,
                                offset_start=s_start,
                                offset_end=s_end,
                                supporting_text=sent,
                            )
                        g.add_edge(
                            doc_node,
                            concept_node,
                            relation="discusses_doctrine",
                            source_document_id=doc_id,
                            offset_start=s_start,
                            offset_end=s_end,
                            supporting_text=sent,
                        )
                        g.add_edge(
                            concept_node,
                            doc_node,
                            relation="discussed_in_judgment",
                            source_document_id=doc_id,
                            offset_start=s_start,
                            offset_end=s_end,
                            supporting_text=sent,
                        )
                        added_edges_for_doc.add((doc_node, concept_node))

        return cls(graph=g, selected_record_ids=list(selected_record_ids))

    def save(self, out_dir: pathlib.Path | str) -> pathlib.Path:
        dir_path = pathlib.Path(out_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        graph_path = dir_path / "legal_knowledge_graph.json"
        data = {
            "selected_record_ids": self.selected_record_ids,
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "graph_data": nx.node_link_data(self.graph, edges="links"),
        }
        graph_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return graph_path

    @classmethod
    def load(cls, graph_json_path: pathlib.Path | str) -> "LegalKnowledgeGraph":
        raw = json.loads(pathlib.Path(graph_json_path).read_text(encoding="utf-8"))
        g = nx.node_link_graph(raw["graph_data"], directed=True, multigraph=True, edges="links")
        return cls(graph=g, selected_record_ids=raw["selected_record_ids"])

    def summary(self) -> dict[str, Any]:
        doc_nodes = [n for n, d in self.graph.nodes(data=True) if d.get("node_type") == "document"]
        return {
            "selected_record_count": len(self.selected_record_ids),
            "selected_record_ids": self.selected_record_ids,
            "document_nodes_count": len(doc_nodes),
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
        }


class GraphRAGRetriever:
    """Optional source-backed GraphRAG wrapper over any base retriever."""

    def __init__(self, knowledge_graph: LegalKnowledgeGraph, chunks: list[dict[str, Any]]) -> None:
        self.kg = knowledge_graph
        self.chunks_by_doc: dict[str, list[dict[str, Any]]] = {}
        for c in chunks:
            self.chunks_by_doc.setdefault(c["document_id"], []).append(c)

    def _find_best_chunk(self, document_id: str, offset_start: int, offset_end: int) -> dict[str, Any] | None:
        candidates = self.chunks_by_doc.get(document_id, [])
        if not candidates:
            return None
        best = None
        best_overlap = -1
        for c in candidates:
            ov = max(0, min(int(c["offset_end"]), offset_end) - max(int(c["offset_start"]), offset_start))
            if ov > best_overlap:
                best_overlap = ov
                best = c
        return best or candidates[0]

    def _seed_nodes_from_query_and_results(
        self,
        query: str,
        base_results: list[RetrievalResult],
    ) -> list[str]:
        seeds: list[str] = []
        for sec_node, pat, _ in SECTION_PATTERNS:
            if pat.search(query) and sec_node in self.kg.graph:
                seeds.append(sec_node)
        for concept_node, pat, _ in CONCEPT_PATTERNS:
            if pat.search(query) and concept_node in self.kg.graph:
                seeds.append(concept_node)
        for res in base_results[:5]:
            d_node = f"DOC::{res.document_id}"
            if d_node in self.kg.graph and d_node not in seeds:
                seeds.append(d_node)
        return seeds

    def search(
        self,
        query: str,
        base_retriever: Any,
        top_k: int = 5,
        filters: SearchFilters | None = None,
        enable_graph: bool = True,
    ) -> GraphSearchOutput:
        """Run base retrieval and optionally expand via filter-compliant graph paths."""
        base_results: list[RetrievalResult] = base_retriever.search(query=query, top_k=top_k, filters=filters)
        if not enable_graph:
            return GraphSearchOutput(
                query=query,
                graph_enabled=False,
                results=base_results,
                examined_paths=[],
                added_chunk_ids=[],
                contribution_note="GraphRAG disabled; returning baseline ranked results.",
            )

        g = self.kg.graph
        seeds = self._seed_nodes_from_query_and_results(query, base_results)
        examined_paths: list[GraphPathExplanation] = []
        existing_chunk_ids = {r.chunk_id for r in base_results}
        expanded_results: list[RetrievalResult] = []
        added_chunk_ids: list[str] = []

        # Traverse 1-2 hops from seeds, inspecting all candidate paths and enforcing SearchFilters
        visited_targets: set[tuple[str, str]] = set()
        for seed in seeds:
            if seed not in g:
                continue
            for _, nbr1, data1 in g.out_edges(seed, data=True):
                hop1_rel = {
                    "from": seed,
                    "to": nbr1,
                    "relation": data1.get("relation"),
                    "source_document_id": data1.get("source_document_id"),
                    "offset_start": data1.get("offset_start"),
                    "offset_end": data1.get("offset_end"),
                    "supporting_text": data1.get("supporting_text", "")[:240],
                }
                nbr1_attrs = g.nodes[nbr1]
                if nbr1_attrs.get("node_type") == "document":
                    self._maybe_collect_doc_hit(
                        path_nodes=[seed, nbr1],
                        relations=[hop1_rel],
                        target_attrs=nbr1_attrs,
                        filters=filters,
                        existing_chunk_ids=existing_chunk_ids,
                        expanded_results=expanded_results,
                        added_chunk_ids=added_chunk_ids,
                        examined_paths=examined_paths,
                        visited_targets=visited_targets,
                        seed=seed,
                        edge_offset=(data1.get("offset_start", 0), data1.get("offset_end", 240)),
                    )
                else:
                    # 2nd hop from intermediate section/concept node to linked document node
                    for _, nbr2, data2 in g.out_edges(nbr1, data=True):
                        nbr2_attrs = g.nodes[nbr2]
                        if nbr2_attrs.get("node_type") != "document":
                            continue
                        hop2_rel = {
                            "from": nbr1,
                            "to": nbr2,
                            "relation": data2.get("relation"),
                            "source_document_id": data2.get("source_document_id"),
                            "offset_start": data2.get("offset_start"),
                            "offset_end": data2.get("offset_end"),
                            "supporting_text": data2.get("supporting_text", "")[:240],
                        }
                        self._maybe_collect_doc_hit(
                            path_nodes=[seed, nbr1, nbr2],
                            relations=[hop1_rel, hop2_rel],
                            target_attrs=nbr2_attrs,
                            filters=filters,
                            existing_chunk_ids=existing_chunk_ids,
                            expanded_results=expanded_results,
                            added_chunk_ids=added_chunk_ids,
                            examined_paths=examined_paths,
                            visited_targets=visited_targets,
                            seed=seed,
                            edge_offset=(data2.get("offset_start", 0), data2.get("offset_end", 240)),
                        )

        # Combine baseline results and newly discovered graph-linked passages (keep baseline top-k order + up to 2 graph hits, or insert at rank <= top_k if baseline < top_k)
        merged = list(base_results)
        for idx, extra in enumerate(expanded_results[:3]):
            extra.rank = len(merged) + 1
            merged.append(extra)

        # If fewer than top_k baseline results existed, merged naturally fills top_k; otherwise keep top_k visible + graph evidence
        note = (
            f"GraphRAG examined {len(examined_paths)} path(s) and surfaced {len(added_chunk_ids)} "
            f"additional filter-compliant source passage(s)."
            if added_chunk_ids
            else f"GraphRAG examined {len(examined_paths)} path(s); no additional unseen passages cleared active filters."
        )
        return GraphSearchOutput(
            query=query,
            graph_enabled=True,
            results=merged,
            examined_paths=examined_paths,
            added_chunk_ids=added_chunk_ids,
            contribution_note=note,
        )

    def _maybe_collect_doc_hit(
        self,
        path_nodes: list[str],
        relations: list[dict[str, Any]],
        target_attrs: dict[str, Any],
        filters: SearchFilters | None,
        existing_chunk_ids: set[str],
        expanded_results: list[RetrievalResult],
        added_chunk_ids: list[str],
        examined_paths: list[GraphPathExplanation],
        visited_targets: set[tuple[str, str]],
        seed: str,
        edge_offset: tuple[int, int],
    ) -> None:
        doc_id = target_attrs["document_id"]
        if (seed, doc_id) in visited_targets:
            return
        visited_targets.add((seed, doc_id))

        if not matches_filters(target_attrs, filters):
            examined_paths.append(
                GraphPathExplanation(
                    nodes=path_nodes,
                    relations=relations,
                    retrieved_document_id=doc_id,
                    blocked_by_filter_reason="Target record excluded by active court/decision_date_to/document_type filter.",
                )
            )
            return

        chunk = self._find_best_chunk(doc_id, int(edge_offset[0]), int(edge_offset[1]))
        if chunk is None:
            return

        if chunk["chunk_id"] in existing_chunk_ids:
            examined_paths.append(
                GraphPathExplanation(
                    nodes=path_nodes,
                    relations=relations,
                    retrieved_chunk_id=chunk["chunk_id"],
                    retrieved_document_id=doc_id,
                )
            )
            return

        existing_chunk_ids.add(chunk["chunk_id"])
        added_chunk_ids.append(chunk["chunk_id"])
        examined_paths.append(
            GraphPathExplanation(
                nodes=path_nodes,
                relations=relations,
                retrieved_chunk_id=chunk["chunk_id"],
                retrieved_document_id=doc_id,
            )
        )
        expanded_results.append(
            RetrievalResult(
                chunk_id=chunk["chunk_id"],
                document_id=chunk["document_id"],
                case_family_id=chunk["case_family_id"],
                document_type=chunk["document_type"],
                title=chunk.get("title", ""),
                court=chunk.get("court"),
                decision_date=chunk.get("decision_date"),
                language=chunk.get("language", "en"),
                split=chunk.get("split", "unknown"),
                offset_start=int(chunk["offset_start"]),
                offset_end=int(chunk["offset_end"]),
                text=chunk["text"],
                text_sha256=chunk["text_sha256"],
                page_numbers=list(chunk.get("page_numbers", [])),
                score=0.5,
                method="graph_expansion",
                rank=0,
                metadata={"graph_path": path_nodes},
            )
        )
