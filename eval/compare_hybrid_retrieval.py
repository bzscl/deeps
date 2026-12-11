"""Compare the application retrievers locally using isolated PostgreSQL and Milvus indexes.

Run as `python -m eval.compare_hybrid_retrieval DATASET.jsonl OUTPUT_DIR`.
Each sample needs its question, knowledge base, PDF path, filename and evidence-page groups.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import quantiles
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

from dotenv import load_dotenv
from sqlalchemy.engine import make_url

from app.core.database import Database, db
from app.knowledge.chunker import DocumentChunker, ParentChildDocumentChunker
from app.knowledge.embeddings import EmbeddingProvider
from app.knowledge.ingestion import DocumentIngestionService
from app.knowledge.milvus_store import MilvusStore
from app.knowledge.repository import KnowledgeRepository
from app.knowledge.retriever import KnowledgeRetriever, RetrievedChunk


LOOPBACK = {"localhost", "127.0.0.1", "::1"}
DEPTHS = (1, 3, 5, 8)


def evidence(sample: dict, hits: list[dict]) -> tuple[int, list[int], int | None]:
    groups = [set(group) for group in sample["reference_pdf_page_groups"]]
    matched = set()
    document_match = 0
    first_rank = None
    for rank, hit in enumerate(hits, 1):
        if hit["filename"] != sample["source_document"]:
            continue
        document_match = 1
        if hit["page_start"] is None:
            continue
        pages = set(range(hit["page_start"], (hit["page_end"] or hit["page_start"]) + 1))
        overlap = {index for index, group in enumerate(groups, 1) if group & pages}
        matched.update(overlap)
        if overlap and first_rank is None:
            first_rank = rank
    return document_match, sorted(matched), first_rank


def summarize(rows: list[dict], variant: str, depth: int) -> dict:
    results = [evidence(row, row[variant]["hits"][:depth]) for row in rows]
    n = len(rows)
    units = sum(len(row["reference_pdf_page_groups"]) for row in rows)
    questions_hit = sum(bool(result[1]) for result in results)
    docs_hit = sum(result[0] for result in results)
    units_hit = sum(len(result[1]) for result in results)
    return {
        "questions": n, "page_hit_questions": questions_hit,
        "page_hit_pct": round(questions_hit / n * 100, 2),
        "document_hit_questions": docs_hit, "document_hit_pct": round(docs_hit / n * 100, 2),
        "evidence_groups": units, "evidence_groups_hit": units_hit,
        "evidence_recall_pct": round(units_hit / units * 100, 2),
        "mrr": round(sum(1 / rank for _, _, rank in results if rank) / n, 4),
    }


def capture(hit: RetrievedChunk) -> dict:
    return {
        "filename": hit.filename, "page_start": hit.page_start, "page_end": hit.page_end,
        "chunk_index": hit.chunk_index, "parent_context": bool(hit.parent_content),
        "dense_score": hit.score, "bm25_score": hit.bm25_score, "rrf_score": hit.fusion_score,
    }


def build_indexes(repository, embedding, vector_store, owner, documents):
    counts = {}
    mappings = {}
    for variant, chunker in (
        ("baseline", DocumentChunker()), ("hybrid", ParentChildDocumentChunker()),
    ):
        mappings[variant] = {}
        counts[variant] = {"documents": 0, "children": 0}
        with DocumentIngestionService(
            repository=repository, embedding_provider=embedding, vector_store=vector_store, chunker=chunker,
        ) as ingestion:
            for name, paths in documents.items():
                base = repository.create_knowledge_base(
                    owner, f"{variant} {name}", "", embedding.model, embedding.dimension,
                )["id"]
                mappings[variant][name] = base
                for filename, (source, digest, size) in paths.items():
                    doc = repository.create_document(owner, base, filename, str(source), digest, "application/pdf", size)
                    job = ingestion.ingest_document(owner, base, doc["id"])
                    counts[variant]["documents"] += 1
                    counts[variant]["children"] += job.chunk_count
                    print(f"{variant}: indexed document {counts[variant]['documents']} ({job.chunk_count} chunks)", flush=True)
    return mappings, counts


def compare(dataset: Path, output: Path) -> None:
    load_dotenv()
    url = make_url(db.database_url)
    if url.get_backend_name() != "postgresql" or url.host not in LOOPBACK:
        raise RuntimeError("The benchmark requires a local PostgreSQL database.")
    for key, default in (
        ("MILVUS_URI", "http://127.0.0.1:19530"),
        ("EMBEDDING_BASE_URL", "http://127.0.0.1:8180"),
    ):
        if urlsplit(os.getenv(key, default)).hostname not in LOOPBACK:
            raise RuntimeError(f"{key} is not local.")
    raw_data = dataset.read_bytes()
    samples = [json.loads(line) for line in raw_data.decode("utf-8-sig").splitlines() if line.strip()]
    if not samples or len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("Expected a nonempty dataset with unique sample IDs.")
    documents = {}
    for sample in samples:
        by_name = documents.setdefault(sample["knowledge_base"], {})
        source = Path(sample["source_path"]).resolve(strict=True)
        filename = sample["source_document"]
        if filename in by_name:
            if by_name[filename][0] != source:
                raise ValueError(f"Multiple source files for {filename}")
        else:
            data = source.read_bytes()
            by_name[filename] = (source, sha256(data).hexdigest(), len(data))
        if not sample["reference_pdf_page_groups"]:
            raise ValueError(f"Missing evidence pages for {sample['sample_id']}")
    output.mkdir(parents=True, exist_ok=True)
    namespace = "rag_compare_" + uuid4().hex
    existing_options = url.query.get("options", "")
    isolated_url = url.update_query_dict({"options": f"{existing_options} -csearch_path={namespace}".strip()})
    isolated_db = Database(isolated_url.render_as_string(hide_password=False))
    rows = []
    with ExitStack() as cleanup:
        with db.engine.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA "{namespace}"')

        def remove_schema():
            with db.engine.begin() as connection:
                connection.exec_driver_sql(f'DROP SCHEMA "{namespace}" CASCADE')

        cleanup.callback(remove_schema)
        cleanup.callback(isolated_db.dispose)
        isolated_db.initialize()
        embedding = EmbeddingProvider()
        cleanup.callback(embedding.close)
        vector_store = MilvusStore(collection_name=namespace, dimension=embedding.dimension)
        cleanup.callback(vector_store.client.close)
        vector_store.initialize()
        cleanup.callback(vector_store.client.drop_collection, namespace)
        repository = KnowledgeRepository(isolated_db)
        owner = isolated_db.create_user("rag_benchmark", "benchmark@localhost", "unused")["id"]
        mappings, counts = build_indexes(repository, embedding, vector_store, owner, documents)
        retrievers = {
            variant: KnowledgeRetriever(repository, embedding, vector_store, hybrid=variant == "hybrid")
            for variant in mappings
        }
        for index, sample in enumerate(samples):
            row = {key: sample[key] for key in (
                "sample_id", "knowledge_base", "source_document", "reference_pdf_page_groups",
            )}
            variants = list(retrievers)
            if index % 2:
                variants.reverse()
            for variant in variants:
                start = perf_counter()
                hits = retrievers[variant].retrieve(
                    owner, mappings[variant][sample["knowledge_base"]], sample["user_input"],
                    limit=8, min_score=0.65,
                )
                row[variant] = {"latency_ms": (perf_counter() - start) * 1000, "hits": list(map(capture, hits))}
            rows.append(row)
            if (index + 1) % 25 == 0 or index + 1 == len(samples):
                print(f"Compared {index + 1}/{len(samples)} questions", flush=True)

    metrics = {
        "dataset": str(dataset), "dataset_sha256": sha256(raw_data).hexdigest(),
        "embedding": embedding.model, "min_dense_cosine": 0.65,
        "evaluation": "Same PDFs and questions, isolated database and collection, evidence scored on child pages.",
        "indexed": counts, "groups": {},
    }
    groups = {"all": rows}
    for name in documents:
        groups[name] = [row for row in rows if row["knowledge_base"] == name]
    for name, group in groups.items():
        result = {}
        for variant in mappings:
            timings = [row[variant]["latency_ms"] for row in group]
            cuts = quantiles(timings, n=100, method="inclusive") if len(timings) > 1 else timings * 99
            result[variant] = {f"top_{k}": summarize(group, variant, k) for k in DEPTHS}
            result[variant]["latency_ms"] = {"p50": round(cuts[49], 1), "p95": round(cuts[94], 1)}
        metrics["groups"][name] = result
    with (output / "per-question.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.dataset, args.output)
