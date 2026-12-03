"""The retrievers being compared.

`Dense` reproduces what the pipeline does today -- same model, same index, same
`similarity_search` call -- so the baseline row in the results table is the real
system and not an approximation of it. The others exist to measure what the
current one gives up.
"""

from __future__ import annotations

import functools
import re
from typing import Protocol, Sequence

from .corpus import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # what chunk_data.py uses


@functools.lru_cache(maxsize=2)
def load_model(model_name: str = EMBED_MODEL):
    """One model instance per process.

    Constructing SentenceTransformer re-checks the HuggingFace Hub each time.
    Unauthenticated that call is rate limited, and building a fresh model per
    retriever variant turned a 2-minute encode into a 25-minute stall that
    looked like slow CPU and was not.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Chunk]: ...


def _tokenise(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Lexical baseline. No model, no index build beyond counting words.

    Worth having because a question containing a rare exact token -- a course
    code, a surname -- is one a 384-dimension embedding is bad at and a term
    frequency table is good at.
    """

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = list(chunks)
        self._bm25 = BM25Okapi([_tokenise(c.text) for c in self.chunks])

    def search(self, query: str, k: int) -> list[Chunk]:
        scores = self._bm25.get_scores(_tokenise(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i] for i in order]


class DenseRetriever:
    """What the pipeline runs today: MiniLM embeddings, cosine over FAISS.

    Built from the chunk list rather than loaded from index.faiss so that a
    deduplicated or re-chunked corpus can be embedded and compared on equal
    terms. Encoding 8k chunks on CPU takes a couple of minutes; the result is
    cached on disk by `run.py`.
    """

    name = "dense"

    def __init__(self, chunks: Sequence[Chunk], embeddings=None, model_name: str = EMBED_MODEL):
        import numpy as np

        self.chunks = list(chunks)
        self._model = load_model(model_name)
        if embeddings is None:
            embeddings = self._model.encode(
                [c.text for c in self.chunks],
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
        self._emb = np.asarray(embeddings, dtype="float32")

    @property
    def embeddings(self):
        return self._emb

    def search(self, query: str, k: int) -> list[Chunk]:
        import numpy as np

        q = self._model.encode([query], normalize_embeddings=True)
        scores = (self._emb @ np.asarray(q, dtype="float32").T).ravel()
        order = np.argsort(-scores)[:k]
        return [self.chunks[i] for i in order]


class HybridRetriever:
    """Reciprocal rank fusion over the two above.

    RRF rather than a weighted score sum because BM25 scores and cosine
    similarities are on unrelated scales, and normalising them per query
    introduces its own bias. RRF only uses rank, so there is nothing to tune
    but `c`.
    """

    name = "hybrid_rrf"

    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever, c: int = 60):
        self.dense, self.bm25, self.c = dense, bm25, c

    def search(self, query: str, k: int) -> list[Chunk]:
        pool = max(k * 5, 50)
        scores: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for retriever in (self.dense, self.bm25):
            for rank, chunk in enumerate(retriever.search(query, pool), start=1):
                scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (self.c + rank)
                by_id[chunk.chunk_id] = chunk
        best = sorted(scores, key=lambda cid: -scores[cid])[:k]
        return [by_id[cid] for cid in best]


class PageDedupeRetriever:
    """Wraps another retriever and allows each page at most `per_page` slots.

    Not a retrieval method -- a result-list policy. It is here because the
    measured problem is that duplicate chunks of one page consume the whole
    top-k, and this is the cheapest thing that could fix it.
    """

    def __init__(self, inner: Retriever, per_page: int = 1):
        self.inner, self.per_page = inner, per_page
        self.name = f"{inner.name}+pagededupe"

    def search(self, query: str, k: int) -> list[Chunk]:
        seen: dict[str, int] = {}
        out: list[Chunk] = []
        for chunk in self.inner.search(query, k * 10):
            n = seen.get(chunk.url, 0)
            if n < self.per_page:
                seen[chunk.url] = n + 1
                out.append(chunk)
            if len(out) == k:
                break
        return out
