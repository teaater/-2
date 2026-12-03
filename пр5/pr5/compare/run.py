"""Run the judged queries against semantic and BM25 search at two chunk sizes."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import documents, embeddings, index, keyword


DEFAULT_QUERY_FILE = Path(__file__).with_name("queries.json")


def evaluate_pass(queries: list[dict], chunk_size: int, top_k: int) -> dict:
    documents.CHUNK_SIZE = chunk_size
    chunks = documents.load_chunks()
    vectors = embeddings.embed_passages([chunk.text for chunk in chunks])
    vector_index = index.build(chunks, vectors, embeddings.MODEL_NAME)
    keyword_index = keyword.build(chunks)
    output = {"chunk_size": chunk_size, "chunks": len(chunks), "methods": {}}

    for method in ("semantic", "keyword"):
        rows = []
        for item in queries:
            query = item["query"]
            expected = item.get("expected_document", "")
            filters = item.get("filters") or None
            started = time.perf_counter()
            if method == "semantic":
                query_vector = embeddings.embed_query(query)
                hits = index.search(vector_index, query_vector, top_k=top_k, filters=filters, threshold=None)
            else:
                hits = keyword.search(keyword_index, query, top_k=top_k, filters=filters)
            elapsed = time.perf_counter() - started

            expected_position = next(
                (position for position, hit in enumerate(hits, start=1) if hit.chunk.source == expected),
                None,
            ) if expected else None
            ahead = []
            if expected and expected_position:
                ahead = list(dict.fromkeys(hit.chunk.source for hit in hits[:expected_position - 1]))
            expected_hit = next((hit for hit in hits if hit.chunk.source == expected), None) if expected else None
            rows.append({
                "type": item.get("type", ""),
                "query": query,
                "expected_document": expected,
                "filters": filters or {},
                "expected_position": expected_position,
                "top_score": hits[0].score if hits else None,
                "expected_score": expected_hit.score if expected_hit else None,
                "configured_semantic_threshold": index.SIMILARITY_THRESHOLD if method == "semantic" else None,
                "top_result_below_threshold": (
                    method == "semantic" and bool(hits) and index.SIMILARITY_THRESHOLD is not None
                    and hits[0].score < index.SIMILARITY_THRESHOLD
                ),
                "documents_ahead": ahead,
                "elapsed_seconds": elapsed,
                "top_results": [
                    {"source": hit.chunk.source, "score": hit.score}
                    for hit in hits
                ],
            })
        judged = [row for row in rows if row["expected_document"]]
        output["methods"][method] = {
            "hit_at_1": sum(row["expected_position"] == 1 for row in judged) / len(judged) if judged else 0,
            "hit_at_3": sum(row["expected_position"] is not None and row["expected_position"] <= 3 for row in judged) / len(judged) if judged else 0,
            "queries": rows,
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERY_FILE)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--variant-chunk-size", type=int, default=450)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    query_data = json.loads(args.queries.read_text(encoding="utf-8"))["queries"]
    baseline_size = documents.CHUNK_SIZE
    overlap = documents.CHUNK_OVERLAP
    if args.variant_chunk_size <= overlap or args.variant_chunk_size == baseline_size:
        parser.error("variant chunk size must differ from baseline and exceed CHUNK_OVERLAP")

    results = {
        "model": embeddings.MODEL_NAME,
        "top_k": args.top_k,
        "chunk_overlap": overlap,
        "timing_note": "Semantic timing includes query embedding; keyword timing includes tokenization and BM25 scoring.",
        "runs": [
            evaluate_pass(query_data, baseline_size, args.top_k),
            evaluate_pass(query_data, args.variant_chunk_size, args.top_k),
        ],
    }
    output_path = Path(__file__).with_name("results.json")
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for run in results["runs"]:
        print(f"CHUNK_SIZE={run['chunk_size']} ({run['chunks']} chunks)")
        for method, metrics in run["methods"].items():
            print(f"  {method}: hit@1={metrics['hit_at_1']:.3f}, hit@3={metrics['hit_at_3']:.3f}")
    print(f"Detailed results: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
