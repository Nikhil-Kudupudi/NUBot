"""Load the FAISS index the pipeline already builds, and describe what is in it.

`services/backend/src/dataflow/rag_model.py` downloads the index from GCS and
loads it at import time, so importing it needs credentials. The eval harness
reads the index from a local directory instead and never imports the serving
module -- which also means an eval run cannot accidentally hit the live LLM.
"""

from __future__ import annotations

import collections
import pickle
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

DEFAULT_INDEX = Path(__file__).resolve().parents[2] / "prefectWorkflows" / "faiss_index"

# Scraped HTML leaves these behind. A soft hyphen inside "Cen­ters" makes the
# word invisible to a whitespace tokenizer and changes what the embedder sees,
# so both BM25 and dense retrieval get a slightly different word than the one
# the user typed.
_INVISIBLE = {
    "­": "",   # soft hyphen
    "​": "",   # zero-width space
    "﻿": "",   # BOM
    "\xa0": " ",    # non-breaking space
    "’": "'",  # curly apostrophe
    "‘": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
}


def normalise(text: str) -> str:
    """Strip the scrape artifacts and collapse whitespace."""
    for bad, good in _INVISIBLE.items():
        text = text.replace(bad, good)
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    url: str
    title: str


def load_chunks(index_dir: Path | str = DEFAULT_INDEX, *, clean: bool = True) -> list[Chunk]:
    """Read the docstore out of `index.pkl`.

    The pickle is this project's own build artifact, written by
    `chunk_data.py`; it is not third-party input.
    """
    index_dir = Path(index_dir)
    with open(index_dir / "index.pkl", "rb") as fh:
        docstore, _index_to_id = pickle.load(fh)

    chunks = []
    for chunk_id, doc in docstore._dict.items():
        text = normalise(doc.page_content) if clean else doc.page_content
        chunks.append(
            Chunk(
                chunk_id=str(chunk_id),
                text=text,
                url=doc.metadata.get("url", ""),
                title=doc.metadata.get("title", ""),
            )
        )
    return chunks


def deduplicate(chunks: list[Chunk]) -> list[Chunk]:
    """Keep the first chunk of each distinct text.

    Over half of this index is exact duplicates -- site navigation and
    boilerplate repeated on every page, one block appearing 80 times. With
    k=10 those copies can fill the result list and push the answer out.
    """
    seen, kept = set(), []
    for c in chunks:
        key = c.text.strip().lower()
        if key and key not in seen:
            seen.add(key)
            kept.append(c)
    return kept


def drop_tiny(chunks: list[Chunk], min_chars: int = 150) -> list[Chunk]:
    """Drop fragments too short to answer anything -- mostly repeated titles."""
    return [c for c in chunks if len(c.text) >= min_chars]


def describe(chunks: list[Chunk]) -> dict:
    """Summary used by `run.py --describe` and quoted in the README."""
    texts = collections.Counter(c.text.strip().lower() for c in chunks)
    redundant = sum(n - 1 for n in texts.values() if n > 1)
    lengths = sorted(len(c.text) for c in chunks)
    return {
        "chunks": len(chunks),
        "pages": len({c.url for c in chunks}),
        "distinct_texts": len(texts),
        "redundant_copies": redundant,
        "redundant_pct": round(100 * redundant / len(chunks), 1) if chunks else 0.0,
        "tiny_chunks": sum(1 for n in lengths if n < 150),
        "median_chars": lengths[len(lengths) // 2] if lengths else 0,
    }
