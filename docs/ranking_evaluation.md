# Ranking Evaluation Report (Week 4 Day 4)

**Project:** Haystack — Intelligent Document Search and Question Answering System  
**Evaluated Split:** Original `9` held-out queries (`Q_009, Q_013, Q_014, Q_017, Q_022, Q_027, Q_031, Q_032, Q_036`) — unchanged from Phase 4.

## 1. Evaluation Protocols

All three modes (`bm25_only`, `bm25_baseline_ml`, `bm25_tuned_ml`) were compared on **identical candidate pools** using two separate protocols:

1. **`judged_pool_10`:** Reranks the exact `10` labeled candidate documents per query (`4` relevant, `6` irrelevant). Every document has a known ground-truth label (`100%` coverage).
2. **`full_corpus_top20_pool`:** Retrieves the top `20` candidates from the full `180`-document corpus via Haystack BM25 (fixed *a priori*, not tuned on held-out queries), reranks that identical pool across all 3 modes, and reports metrics with `judged_relevant`, `judged_irrelevant`, and `unjudged` counts explicitly separated.

## 2. Aggregate Results (`models/ranking_results.csv`)

### A. Judged Candidate Pool (10 Labeled Docs / Query)

| Mode | P@1 | P@3 | P@5 | R@3 | R@5 | MRR | nDCG@3 | nDCG@5 | Cov@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25_only` | 1.0000 | 0.8148 | 0.6667 | 0.6111 | 0.8333 | 1.0000 | 0.8696 | 0.8691 | 100.0% |
| `bm25_baseline_ml` | 1.0000 | 0.7778 | 0.6444 | 0.5833 | 0.8056 | 1.0000 | 0.8436 | 0.8474 | 100.0% |
| `bm25_tuned_ml` | 1.0000 | 0.7778 | 0.6667 | 0.5833 | 0.8333 | 1.0000 | 0.8436 | 0.8642 | 100.0% |

### B. Full Corpus Top-20 BM25 Pool (Lower-Bound: Unjudged Treated as 0)

| Mode | P@1 | P@3 | P@5 | R@3 | R@5 | MRR | nDCG@3 | nDCG@5 | Cov@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25_only` | 1.0000 | 0.7778 | 0.5556 | 0.5833 | 0.6944 | 1.0000 | 0.8436 | 0.7746 | 64.4% |
| `bm25_baseline_ml` | 0.8889 | 0.6667 | 0.5111 | 0.5000 | 0.6389 | 0.9444 | 0.7325 | 0.6970 | 55.6% |
| `bm25_tuned_ml` | 0.8889 | 0.6667 | 0.5333 | 0.5000 | 0.6667 | 0.9259 | 0.7256 | 0.7081 | 60.0% |

## 3. Full-Corpus Judgment Coverage & Candidate Recall

- **Known-relevant recall in BM25 top-20 pool:** **`86.1%`** (`31/36` relevant documents across the 9 held-out queries).
- **Average judgment coverage at Top-5 (BM25 full corpus):** `64.4%` (unjudged docs/query = `1.78`).
- **Average judgment coverage at Top-10 (BM25 full corpus):** `41.1%` (unjudged docs/query = `5.89`).

## 4. Honest Interpretation & Key Deltas vs BM25-Only

**Judged Pool (10 docs):**
- `bm25_baseline_ml` vs `bm25_only`: P@1 `+0.00 pp` | MRR `+0.00 pp` | nDCG@5 `-2.17 pp`
- `bm25_tuned_ml` vs `bm25_only`: P@1 `+0.00 pp` | MRR `+0.00 pp` | nDCG@5 `-0.49 pp`

**Full Corpus Top-20 Pool:**
- `bm25_baseline_ml` vs `bm25_only`: P@1 `-11.11 pp` | MRR `-5.56 pp` | nDCG@5 `-7.76 pp`
- `bm25_tuned_ml` vs `bm25_only`: P@1 `-11.11 pp` | MRR `-7.41 pp` | nDCG@5 `-6.65 pp`

## 5. Limitations

- **Repeated held-out evaluation:** The `9` held-out queries (`90` pairs) were previously evaluated in Phases 4 and 5, so this comparison is not a completely fresh blind test.
- **Incomplete corpus judgments:** Only `10` of `180` documents are judged per query (`170` unjudged). Full-corpus metrics treat unjudged documents as `0` solely as a conservative lower bound—they do **not** prove unjudged documents are irrelevant.
- **Synthetic KB & lexical overlap bias:** Queries share terminology with target synthetic documents, making BM25 itself a very strong baseline on this corpus.
- **Small query sample (`n = 9`):** Moving a single relevant document by 1 rank shifts aggregate P@1 by `11.1 pp`.
