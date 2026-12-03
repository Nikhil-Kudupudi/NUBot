"""Corpus cleaning and filtering, on hand-built chunks rather than the real index."""

from evals.harness.corpus import Chunk, deduplicate, describe, drop_tiny, normalise


def chunk(cid, text, url="u1", title="t"):
    return Chunk(chunk_id=cid, text=text, url=url, title=title)


class TestNormalise:
    def test_soft_hyphen_rejoins_the_word(self):
        # Straight out of the corpus: "Cen­ters for Dis­ease Con­trol".
        # Left alone, a tokenizer never sees the word "centers".
        assert normalise("Cen­ters") == "Centers"

    def test_zero_width_space_removed(self):
        assert normalise("a​b") == "ab"

    def test_nbsp_becomes_a_real_space(self):
        assert normalise("a\xa0b") == "a b"

    def test_curly_quotes_flattened(self):
        assert normalise("Khoury’s") == "Khoury's"
        assert normalise("“quoted”") == '"quoted"'

    def test_dashes_flattened(self):
        assert normalise("a—b") == "a-b"

    def test_whitespace_collapsed_and_trimmed(self):
        assert normalise("  a\n\n  b\t ") == "a b"

    def test_plain_text_unchanged(self):
        assert normalise("Khoury College") == "Khoury College"


class TestDeduplicate:
    def test_keeps_first_of_identical_texts(self):
        out = deduplicate([chunk("1", "same"), chunk("2", "same"), chunk("3", "other")])
        assert [c.chunk_id for c in out] == ["1", "3"]

    def test_is_case_and_space_insensitive(self):
        out = deduplicate([chunk("1", "Same Text"), chunk("2", "  same text  ")])
        assert len(out) == 1

    def test_different_pages_with_identical_boilerplate_collapse(self):
        # This is the real case: the same nav block scraped from 80 pages.
        out = deduplicate([chunk("1", "Deadlines", url="a"), chunk("2", "Deadlines", url="b")])
        assert len(out) == 1

    def test_drops_empty_text(self):
        assert deduplicate([chunk("1", "   ")]) == []


class TestDropTiny:
    def test_removes_below_threshold(self):
        out = drop_tiny([chunk("1", "x" * 10), chunk("2", "y" * 200)], min_chars=150)
        assert [c.chunk_id for c in out] == ["2"]

    def test_boundary_is_inclusive(self):
        assert len(drop_tiny([chunk("1", "x" * 150)], min_chars=150)) == 1


class TestDescribe:
    def test_counts_redundancy(self):
        stats = describe([chunk("1", "a"), chunk("2", "a"), chunk("3", "b")])
        assert stats["chunks"] == 3
        assert stats["distinct_texts"] == 2
        assert stats["redundant_copies"] == 1

    def test_counts_pages_not_chunks(self):
        stats = describe([chunk("1", "a", url="p"), chunk("2", "b", url="p")])
        assert stats["pages"] == 1

    def test_empty_corpus_does_not_divide_by_zero(self):
        assert describe([])["redundant_pct"] == 0.0
