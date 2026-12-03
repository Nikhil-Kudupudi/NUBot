# Retrieval evaluation

NUBot answers questions from a FAISS index of 755 Khoury College pages. Until now there was no way
to say whether retrieval was any good — the pipeline logged latency and token counts to MLflow, and
`langfair` checked the *output* for toxicity and bias, but nothing measured whether the right page
came back.

This harness answers that, and it is what found the problem below.

## The headline

**53% of the index is duplicate text.** 8,368 chunks hold only 3,923 distinct passages. One
navigation block appears 80 times. Those copies compete for the same ten result slots, so the
retriever spends its budget returning the same page repeatedly instead of finding the answer.

Thirteen pages have *no* unique content at all — they survive in the index only as boilerplate.

## Results

Run with `python -m evals.harness.run --k 10`. 46 answerable questions, ground truth at page level.

| retriever | chunks | Hit@10 | Recall@10 | MRR | nDCG@10 | dup rate | p50 ms |
|---|---|---|---|---|---|---|---|
| **dense (current)** | 8,368 | 0.913 | 0.913 | 0.701 | 0.751 | 0.578 | 4 |
| dense + text cleanup | 8,368 | 0.913 | 0.913 | 0.667 | 0.724 | 0.572 | 4 |
| bm25 | 8,368 | 0.696 | 0.696 | 0.459 | 0.516 | 0.591 | 14 |
| hybrid rrf | 8,368 | 0.891 | 0.891 | 0.617 | 0.681 | 0.570 | 24 |
| dense + dedupe index | 3,902 | 0.935 | 0.924 | 0.710 | 0.757 | 0.228 | 4 |
| **dense + 1 chunk per page** | 8,368 | **0.957** | **0.957** | **0.725** | **0.782** | **0.000** | 4 |

### Reading this

**The cheapest change wins.** Capping the result list to one chunk per page — a few lines, no
reindexing, no new dependency — removes the wasted slots entirely. The retriever was already
finding the right page; it was spending nine of its ten slots proving it.

Two numbers, and the difference matters:

| | Hit@10 | MRR |
|---|---|---|
| baseline, index as built | 0.913 | 0.701 |
| **+ cap, index as built** — this is the serving change, shipped in `rag_model.py` | **0.935** | **0.751** |
| + cap, on cleaned text — the table row above | 0.957 | 0.725 |

The 0.957 row needs the corpus re-embedded after cleaning, so it is a pipeline change. Only 0.935
is available without rebuilding the index, and that is what the deployed code delivers. Quoting
0.957 for the serving fix would be overclaiming by roughly half the gain.

The over-fetch is 100 candidates rather than 60: at 60, two of the 46 questions could not fill ten
distinct pages and reached the prompt with a short context. Quality is identical either way.

**Deduplicating the index gets most of the same gain and halves the corpus** — 8,368 chunks to
3,902, Hit@10 0.935. Worth doing anyway for index size and build time, but it is a pipeline change
where the result-list cap is a one-liner.

**Two results that went against expectation, kept because they did:**

- *Hybrid RRF is worse than dense alone* (0.891 vs 0.913, MRR 0.617 vs 0.701). BM25 scores 0.696
  on its own and fusing it in drags the ranking down. On this corpus, questions are paraphrases of
  page topics rather than rare exact tokens, which is the case dense retrieval already handles.
  The standard advice — add hybrid search — would have made this system measurably worse.
- *Text cleanup does not help, and slightly hurts MRR* (0.701 to 0.667). Stripping soft hyphens and
  curly quotes is still correct for BM25 tokenisation, but MiniLM was evidently robust to them.
  Fixing an obvious data defect changed nothing a user would notice.

Neither would have been visible without measurement, which is the argument for the harness.

**dup rate** is the fraction of the top 10 that repeats a page already seen above it. It is not a
quality metric on its own — a long, genuinely relevant page legitimately contributes several chunks
— which is why `dense + 1 chunk per page` is measured separately rather than assumed to be better.

## What is measured, and what is not

| | |
|---|---|
| **Measured** | Did retrieval return the page that answers the question — Hit@k, Recall@k, MRR, nDCG@k |
| **Measured** | How much of the result list is spent on repeats |
| **Measured** | Retrieval latency, p50 |
| **Not measured** | Whether the generated answer is faithful to what was retrieved |
| **Not measured** | Whether the system declines when it should |

The last two need an LLM in the loop and are the obvious next step. `langfair` already covers a
third axis — toxicity, stereotype and counterfactual fairness of the output — which is unusual to
have and worth keeping. It answers *"is this answer harmful?"*, not *"did we find the right page?"*.

## Ground truth is a page, not a chunk

Because of the duplication, "chunk 4471 is the right answer" is not a well-formed claim — the same
text exists under several ids. Every metric therefore works on page URLs, and credits a page once
however many times it appears. Without that, an index full of duplicates would *score better* than
a clean one, which is backwards.

## The golden set

`golden/questions.yaml` — 54 questions, 46 answerable and 8 not.

Categories: admissions (masters, PhD, certificate, Align), programs, co-op, research areas, funding,
campus. Every `relevant_urls` entry is checked against the live index by `--validate`, which fails
if a re-scrape removes a page the eval depends on. That check is in CI, because a silently
invalidated golden set is worse than no golden set.

**The 8 unanswerable questions are the point of the exercise**, not padding — another institution's
tuition, a future award, the user's own application status, a professor's home address. These are
where a RAG system invents an answer. The harness currently only reports how its result list
behaves on them; deciding whether the system *declines* is generation-side work.

The set is small. 46 questions is enough to catch a regression that halves retrieval quality and
too few to claim a 2% improvement is real. Treat the numbers as directional and widen the set
before relying on a small delta.

## Running it

```bash
pip install pytest pyyaml numpy rank-bm25 sentence-transformers langchain-core langchain-community

python -m evals.harness.run --describe        # corpus stats
python -m evals.harness.run --validate        # check the golden set
python -m evals.harness.run --k 10            # full comparison
python -m pytest evals/tests -q               # metric and corpus unit tests
```

No API key, no GCS credentials, no cost. The harness reads the committed index under
`prefectWorkflows/faiss_index/` and never imports `rag_model.py` — which matters, because that
module downloads from GCS and loads FAISS *at import time*, so importing it requires credentials
and would make an eval run hit live infrastructure.

Embeddings are cached under `results/.cache/` after the first run.

## The variants

| Name | What it is |
|---|---|
| `dense` | What the pipeline runs today: MiniLM `all-MiniLM-L6-v2`, cosine, k=10 |
| `dense_clean` | Same, after stripping scrape artifacts — soft hyphens, zero-width spaces, NBSP, curly quotes |
| `bm25` | Lexical baseline. Good at the rare exact token a 384-dim embedding blurs |
| `hybrid` | Reciprocal rank fusion of the two. RRF rather than weighted scores because BM25 scores and cosine similarities are on unrelated scales |
| `dense_dedupe` | Dense over a deduplicated, tiny-chunk-filtered index |
| `dense_pagededupe` | Dense, but at most one chunk per page in the result list |

## Why the text cleanup matters

The scrape left soft hyphens inside words — `Cen­ters for Dis­ease Con­trol` renders
as "Centers for Disease Control" in a browser and tokenises as something else entirely. 1,000
occurrences across 46 chunks, plus 170 zero-width spaces and 922 non-breaking spaces. Both BM25 and
the embedder see a different word from the one a user types.

## CI

`.github/workflows/rag-evals.yml` runs the unit tests on every relevant PR, validates the golden
set, and gates on `Hit@10` for the **deployed** configuration — so a change that helps an
experimental retriever while hurting the one in production still fails.

## Next

1. Faithfulness and answer relevancy (Ragas or DeepEval) on top of these retrieval numbers.
2. Abstention: measure whether the system declines the 8 unanswerable questions.
3. A reranker over the hybrid candidates — the usual next gain once retrieval is measured.
4. Chunk-size sweep. The current 1000/200 are the LangChain defaults and have never been compared
   against anything.
