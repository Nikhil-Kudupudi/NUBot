"""Retrieval metrics, written out rather than imported.

Ground truth is a *page URL*, not a chunk id. The index holds 8,368 chunks over
755 pages and more than half of those chunks are exact duplicates of another,
so "did we return chunk 4471" is not a meaningful question. "Did we return a
chunk from the page that answers this" is.

A ranking is therefore a list of URLs in rank order, which may repeat.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def _first_hit_rank(ranked_urls: Sequence[str], relevant: set[str]) -> int | None:
    """1-based rank of the first relevant URL, or None if there is none."""
    for i, url in enumerate(ranked_urls, start=1):
        if url in relevant:
            return i
    return None


def hit_at_k(ranked_urls: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant page appears in the top k, else 0.0."""
    if not relevant:
        raise ValueError("hit_at_k is undefined with no relevant pages")
    return 1.0 if any(u in relevant for u in ranked_urls[:k]) else 0.0


def recall_at_k(ranked_urls: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant pages that appear in the top k.

    Deduplicated on the way in: a page retrieved three times in the top k is
    one page found, not three. Without that, an index full of duplicates
    scores better than one without, which is backwards.
    """
    if not relevant:
        raise ValueError("recall_at_k is undefined with no relevant pages")
    found = {u for u in ranked_urls[:k] if u in relevant}
    return len(found) / len(relevant)


def reciprocal_rank(ranked_urls: Sequence[str], relevant: set[str]) -> float:
    """1/rank of the first relevant page; 0.0 if none was retrieved."""
    rank = _first_hit_rank(ranked_urls, relevant)
    return 0.0 if rank is None else 1.0 / rank


def ndcg_at_k(ranked_urls: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary-gain nDCG@k, counting each relevant page once.

    A duplicate of an already-credited page contributes no gain, for the same
    reason as in recall_at_k.
    """
    if not relevant:
        raise ValueError("ndcg_at_k is undefined with no relevant pages")

    dcg, credited = 0.0, set()
    for i, url in enumerate(ranked_urls[:k], start=1):
        if url in relevant and url not in credited:
            credited.add(url)
            dcg += 1.0 / math.log2(i + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def duplicate_rate(ranked_urls: Sequence[str], k: int) -> float:
    """Fraction of the top k that repeats a page already seen above it.

    Not a quality metric on its own -- it is the measurement that showed the
    index was spending its result slots on copies of the same page.
    """
    top = list(ranked_urls[:k])
    if not top:
        return 0.0
    return 1.0 - (len(set(top)) / len(top))


def aggregate(per_question: Iterable[dict]) -> dict:
    """Mean of each metric across questions. Empty input gives an empty dict."""
    rows = list(per_question)
    if not rows:
        return {}
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}
