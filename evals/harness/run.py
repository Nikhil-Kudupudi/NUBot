"""Run the golden set against one or more retrievers and print a results table.

    python -m evals.harness.run --describe
    python -m evals.harness.run --validate
    python -m evals.harness.run --k 10
    python -m evals.harness.run --k 10 --variants dense,dense_clean,bm25,hybrid,dense_dedupe

Nothing here talks to an LLM or to GCS, so a run costs nothing and needs no
credentials. Embeddings are cached under evals/results/.cache so only the first
run pays the encoding cost.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import yaml

from .corpus import DEFAULT_INDEX, deduplicate, describe, drop_tiny, load_chunks
from .metrics import aggregate, duplicate_rate, hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden" / "questions.yaml"
RESULTS = ROOT / "results"
CACHE = RESULTS / ".cache"


def load_golden(path: Path = GOLDEN) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = []
    for q in data["questions"]:
        q.setdefault("answerable", True)
        out.append(q)
    return out


def validate(golden: list[dict], chunks) -> list[str]:
    """Every relevant_urls entry must exist in the index. Returns problems."""
    known = {c.url for c in chunks}
    problems = []
    seen_ids = set()
    for q in golden:
        if q["id"] in seen_ids:
            problems.append(f"{q['id']}: duplicate id")
        seen_ids.add(q["id"])
        if q["answerable"] and not q["relevant_urls"]:
            problems.append(f"{q['id']}: answerable but no relevant_urls")
        if not q["answerable"] and q["relevant_urls"]:
            problems.append(f"{q['id']}: unanswerable but has relevant_urls")
        for url in q["relevant_urls"]:
            if url not in known:
                problems.append(f"{q['id']}: url not in index -> {url}")
    return problems


def _cached_embeddings(key: str, build):
    import numpy as np

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    emb = build()
    np.save(path, emb)
    return emb


def build_variants(names: list[str], index_dir: Path):
    """Each variant is (label, retriever, corpus_description).

    Two corpora are ever encoded: the text as indexed, and the cleaned text.
    The deduplicated corpus is a subset of the cleaned one, so its vectors are
    selected by row rather than recomputed, and each retriever is built at most
    once however many variants reuse it.
    """
    import numpy as np

    from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, PageDedupeRetriever

    raw = load_chunks(index_dir, clean=False)
    clean = load_chunks(index_dir, clean=True)
    deduped = drop_tiny(deduplicate(clean))

    @functools.lru_cache(maxsize=None)
    def embeddings_for(key: str):
        chunks = {"raw": raw, "clean": clean}[key]
        return _cached_embeddings(key, lambda: DenseRetriever(chunks).embeddings)

    @functools.lru_cache(maxsize=None)
    def dense(key: str):
        chunks = {"raw": raw, "clean": clean}[key]
        return DenseRetriever(chunks, embeddings=embeddings_for(key))

    @functools.lru_cache(maxsize=None)
    def dense_deduped():
        # Row-select the cleaned corpus's vectors; no second encode.
        position = {c.chunk_id: i for i, c in enumerate(clean)}
        rows = [position[c.chunk_id] for c in deduped]
        return DenseRetriever(deduped, embeddings=np.asarray(embeddings_for("clean"))[rows])

    @functools.lru_cache(maxsize=None)
    def bm25():
        return BM25Retriever(clean)

    built = []
    for name in names:
        if name == "dense":  # what the pipeline runs today
            built.append(("dense (current)", dense("raw"), describe(raw)))
        elif name == "dense_clean":
            built.append(("dense + text cleanup", dense("clean"), describe(clean)))
        elif name == "bm25":
            built.append(("bm25", bm25(), describe(clean)))
        elif name == "hybrid":
            built.append(("hybrid rrf", HybridRetriever(dense("clean"), bm25()), describe(clean)))
        elif name == "dense_dedupe":
            built.append(("dense + dedupe index", dense_deduped(), describe(deduped)))
        elif name == "dense_pagededupe":
            built.append(
                ("dense + 1 chunk per page", PageDedupeRetriever(dense("clean")), describe(clean))
            )
        else:
            raise SystemExit(f"unknown variant: {name}")
    return built


def evaluate(retriever, golden: list[dict], k: int) -> dict:
    answerable = [q for q in golden if q["answerable"]]
    unanswerable = [q for q in golden if not q["answerable"]]

    rows, latencies = [], []
    for q in answerable:
        relevant = set(q["relevant_urls"])
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], k)
        latencies.append((time.perf_counter() - t0) * 1000)
        urls = [c.url for c in hits]
        rows.append(
            {
                "id": q["id"],
                "hit": hit_at_k(urls, relevant, k),
                "recall": recall_at_k(urls, relevant, k),
                "mrr": reciprocal_rank(urls, relevant),
                "ndcg": ndcg_at_k(urls, relevant, k),
                "dup_rate": duplicate_rate(urls, k),
            }
        )

    # For unanswerable questions there is no right page, so the only thing
    # worth measuring here is how much of the result list is wasted on
    # duplicates -- the generation-side question (does it decline?) needs an
    # LLM and is out of scope for a retrieval harness.
    una_dup = [duplicate_rate([c.url for c in retriever.search(q["question"], k)], k)
               for q in unanswerable]

    agg = aggregate(rows)
    agg["p50_ms"] = sorted(latencies)[len(latencies) // 2] if latencies else 0.0
    agg["unanswerable_dup_rate"] = sum(una_dup) / len(una_dup) if una_dup else 0.0
    return {"aggregate": agg, "per_question": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--variants", default="dense,dense_clean,bm25,hybrid,dense_dedupe,dense_pagededupe")
    p.add_argument("--describe", action="store_true", help="print corpus stats and exit")
    p.add_argument("--validate", action="store_true", help="check the golden set and exit")
    p.add_argument("--out", type=Path, default=RESULTS / "latest.json")
    p.add_argument(
        "--min-hit",
        type=float,
        default=None,
        help="exit non-zero if the FIRST variant's Hit@k falls below this (CI gate)",
    )
    args = p.parse_args(argv)

    if args.describe:
        raw = load_chunks(args.index, clean=False)
        clean = load_chunks(args.index, clean=True)
        deduped = drop_tiny(deduplicate(clean))
        for label, c in [("as indexed", raw), ("text cleaned", clean), ("cleaned + deduped", deduped)]:
            print(f"{label:>20}: {describe(c)}")
        return 0

    golden = load_golden()
    if args.validate:
        problems = validate(golden, load_chunks(args.index))
        if problems:
            print(f"{len(problems)} problem(s):")
            for pr in problems:
                print("  -", pr)
            return 1
        answerable = sum(1 for q in golden if q["answerable"])
        print(f"golden set ok: {len(golden)} questions "
              f"({answerable} answerable, {len(golden) - answerable} unanswerable)")
        return 0

    problems = validate(golden, load_chunks(args.index))
    if problems:
        print("golden set is invalid; run --validate", file=sys.stderr)
        return 1

    results = {}
    for label, retriever, corpus in build_variants(args.variants.split(","), args.index):
        print(f"running {label} ...", file=sys.stderr)
        res = evaluate(retriever, golden, args.k)
        res["corpus"] = corpus
        results[label] = res

    k = args.k
    header = f"| retriever | chunks | Hit@{k} | Recall@{k} | MRR | nDCG@{k} | dup rate | p50 ms |"
    print()
    print(header)
    print("|" + "---|" * 8)
    for label, res in results.items():
        a = res["aggregate"]
        print(
            f"| {label} | {res['corpus']['chunks']} | {a['hit']:.3f} | {a['recall']:.3f} | "
            f"{a['mrr']:.3f} | {a['ndcg']:.3f} | {a['dup_rate']:.3f} | {a['p50_ms']:.0f} |"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"k": k, "results": results}, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}", file=sys.stderr)

    if args.min_hit is not None:
        label, res = next(iter(results.items()))
        got = res["aggregate"]["hit"]
        if got < args.min_hit:
            print(
                f"\nFAIL: {label} Hit@{k} = {got:.3f}, below the {args.min_hit:.3f} gate",
                file=sys.stderr,
            )
            return 1
        print(f"\nOK: {label} Hit@{k} = {got:.3f} >= {args.min_hit:.3f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
