"""Tests the `_one_chunk_per_page` function as it is actually shipped.

`rag_model.py` cannot simply be imported: at module scope it constructs a GCS
client, downloads the FAISS index and loads it, so an import needs credentials
and touches live infrastructure. Rather than skip the test or copy the logic
here -- where it could drift from the deployed version without anyone noticing
-- this pulls the function out of the source file with `ast` and executes just
that definition.

If someone edits the function in rag_model.py, these tests exercise the edit.
"""

import ast
from pathlib import Path

import pytest

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "services" / "backend" / "src" / "dataflow" / "rag_model.py"
)


def _load_from_source(name: str):
    """Exec a single top-level function out of rag_model.py, nothing else.

    Top-level constant assignments come too, because the function's default
    arguments reference them -- and that is deliberate: the test then reads
    the same CONTEXT_DOCS the request path uses, rather than a copy.
    """
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    wanted = [
        node
        for node in tree.body
        if (isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets)
            and _is_literal(node.value))
        or (isinstance(node, ast.FunctionDef) and node.name == name)
    ]
    if not any(isinstance(n, ast.FunctionDef) for n in wanted):
        raise AssertionError(f"{name} not found in {SOURCE}")
    ns: dict = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(SOURCE), "exec"), ns)
    return ns[name]


def _is_literal(node) -> bool:
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError):
        return False


def _constant(name: str):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {SOURCE}")


one_chunk_per_page = _load_from_source("_one_chunk_per_page")


class Doc:
    """Stands in for a langchain Document: only `.metadata` is read."""

    def __init__(self, url, tag=None):
        self.metadata = {"url": url}
        self.tag = tag

    def __repr__(self):
        return f"Doc({self.metadata['url']}, {self.tag})"


class TestConstants:
    def test_context_docs_is_ten(self):
        assert _constant("CONTEXT_DOCS") == 10

    def test_over_fetches_enough_to_fill_ten_pages(self):
        # 60 left two golden questions with a short context; 100 fills them.
        assert _constant("CANDIDATE_DOCS") >= 100

    def test_one_chunk_per_page(self):
        assert _constant("MAX_CHUNKS_PER_PAGE") == 1


class TestOneChunkPerPage:
    def test_keeps_the_highest_ranked_chunk_of_each_page(self):
        docs = [Doc("a", 1), Doc("a", 2), Doc("b", 3)]
        assert [d.tag for d in one_chunk_per_page(docs)] == [1, 3]

    def test_preserves_rank_order(self):
        docs = [Doc(u) for u in ["c", "a", "b"]]
        assert [d.metadata["url"] for d in one_chunk_per_page(docs)] == ["c", "a", "b"]

    def test_stops_at_the_limit(self):
        docs = [Doc(str(i)) for i in range(50)]
        assert len(one_chunk_per_page(docs, limit=10)) == 10

    def test_returns_fewer_when_there_are_not_enough_distinct_pages(self):
        # The real failure mode at CANDIDATE_DOCS=60: a short context rather
        # than a wrong one. Worth a test so it stays a known behaviour.
        docs = [Doc("a") for _ in range(50)]
        assert len(one_chunk_per_page(docs, limit=10)) == 1

    def test_per_page_above_one(self):
        docs = [Doc("a", 1), Doc("a", 2), Doc("a", 3), Doc("b", 4)]
        assert [d.tag for d in one_chunk_per_page(docs, per_page=2)] == [1, 2, 4]

    def test_empty_input(self):
        assert one_chunk_per_page([]) == []

    def test_missing_url_metadata_groups_together_rather_than_crashing(self):
        # Documents from an older index build may lack `url`. They collapse to
        # one slot, which is safe; the alternative is a KeyError in the
        # request path.
        docs = [Doc("a"), Doc("a")]
        for d in docs:
            d.metadata = {}
        assert len(one_chunk_per_page(docs)) == 1

    def test_the_duplication_case_this_exists_for(self):
        # Eight copies of one page then two real pages: without the cap the
        # top 10 is 80% one page; with it, three distinct pages.
        docs = [Doc("dup") for _ in range(8)] + [Doc("real-1"), Doc("real-2")]
        kept = one_chunk_per_page(docs)
        assert [d.metadata["url"] for d in kept] == ["dup", "real-1", "real-2"]


@pytest.mark.parametrize("limit", [1, 5, 10, 25])
def test_never_returns_more_than_limit(limit):
    docs = [Doc(str(i)) for i in range(100)]
    assert len(one_chunk_per_page(docs, limit=limit)) == limit
