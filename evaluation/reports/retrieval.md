# Retrieval benchmark: BM25 vs dense vs hybrid

Made by `evaluation/bench_retrieval.py` on 2026-11-08; raw numbers in `runs/bench_retrieval.json`. docs/architecture.md stage 5 (retrieve) is measured by recall@k and MRR; this is that measurement.

## Setup

| | Thai | Thai, all-splits corpus | English |
|---|---|---|---|
| dataset | `iapp/iapp_wiki_qa_squad` (MIT), validation questions, revision `c4e4341` | `iapp/iapp_wiki_qa_squad` (MIT), validation questions, revision `c4e4341` | `rajpurkar/squad` (CC BY-SA 4.0), validation questions, revision `7b6d24c` |
| corpus (passages) | 190 unique contexts, mean 890 characters | 1,903 unique contexts of all splits, mean 897 characters | 2,067 unique contexts, mean 774 characters |
| questions | all 742 | all 742 | 1,000 of 10,570, sampled with seed 0 (capped) |

- Gold = the context the question was written on; recall@k = share of questions whose gold passage is in the top k; MRR@10 = mean of 1/rank, 0 beyond rank 10.
- Texts go through `qgen.text.normalize` first. BM25 tokens are `qgen.text.words` (Thai: newmm words; English: lower-cased words), k1 = 1.2, b = 0.75.
- Dense: Ollama 0.40.15 at `http://127.0.0.1:11434`; passages through `embed_documents` in batches of 32, each question through `embed_queries` in its own request (Qwen3-Embedding gets its query instruction, BGE-M3 none). Vectors in Qdrant local mode on disk, searched without a lesson filter.
- Hybrid: reciprocal rank fusion, k = 1, of each retriever's top 50.
- Index build s: BM25 = tokenize + build; dense = embed every passage (measured when the vectors were made; they are cached) + Qdrant upsert; hybrid = both. Query ms: mean per question; dense = one embedding request + Qdrant search; hybrid = BM25 + dense + fusion.
- Hardware: RTX 4060 8 GB shared with other processes, so milliseconds vary between runs; recall and MRR do not.
- Thai, all-splits corpus: the same validation questions, searched among the contexts of the train, validation and test splits, because 190 passages leave every method near the ceiling. The task's split-only Thai set is reported too.
- Cap: a split with more than 1.2 x 1,000 questions is sampled down to 1,000 questions; the corpus stays whole.

## Thai: iapp_wiki_qa_squad (742 questions, 190 passages)

| method | embedder | R@1 | R@5 | R@10 | MRR@10 | index build s | query ms |
|---|---|---:|---:|---:|---:|---:|---:|
| bm25 | - | 0.945 | 0.981 | 0.987 | 0.961 | 0.9 | 0.2 |
| dense | bge-m3 | 0.930 | 0.968 | 0.978 | 0.945 | 7.7 | 20.8 |
| hybrid | bge-m3 | 0.949 | 0.987 | 0.991 | 0.965 | 8.6 | 21.1 |
| dense | qwen3-embedding:0.6b | 0.916 | 0.958 | 0.968 | 0.934 | 10.9 | 19.9 |
| hybrid | qwen3-embedding:0.6b | 0.950 | 0.988 | 0.995 | **0.967** | 11.8 | 20.1 |

Dense cost split: bge-m3 embed 7.2 s + upsert 0.5 s, query = embed 18.7 ms + search 2.1 ms; qwen3-embedding:0.6b embed 10.4 s + upsert 0.5 s, query = embed 17.6 ms + search 2.2 ms.

## Thai, all-splits corpus: iapp_wiki_qa_squad, all-splits corpus (742 questions, 1,903 passages)

| method | embedder | R@1 | R@5 | R@10 | MRR@10 | index build s | query ms |
|---|---|---:|---:|---:|---:|---:|---:|
| bm25 | - | 0.903 | 0.954 | 0.966 | 0.926 | 4.3 | 0.3 |
| dense | bge-m3 | 0.894 | 0.926 | 0.941 | 0.909 | 54.7 | 30.4 |
| hybrid | bge-m3 | 0.911 | 0.953 | 0.965 | **0.932** | 59.0 | 30.8 |
| dense | qwen3-embedding:0.6b | 0.865 | 0.916 | 0.929 | 0.889 | 82.7 | 29.4 |
| hybrid | qwen3-embedding:0.6b | 0.895 | 0.953 | 0.969 | 0.924 | 87.0 | 29.7 |

Dense cost split: bge-m3 embed 48.8 s + upsert 5.9 s, query = embed 18.7 ms + search 11.7 ms; qwen3-embedding:0.6b embed 75.9 s + upsert 6.7 s, query = embed 17.6 ms + search 11.7 ms.

## English: SQuAD v1.1 (1,000 questions, 2,067 passages)

| method | embedder | R@1 | R@5 | R@10 | MRR@10 | index build s | query ms |
|---|---|---:|---:|---:|---:|---:|---:|
| bm25 | - | 0.739 | 0.898 | 0.924 | 0.807 | 0.4 | 0.1 |
| dense | bge-m3 | 0.741 | 0.941 | 0.969 | 0.827 | 49.5 | 27.8 |
| hybrid | bge-m3 | 0.801 | 0.968 | 0.982 | **0.872** | 49.9 | 28.0 |
| dense | qwen3-embedding:0.6b | 0.713 | 0.925 | 0.961 | 0.804 | 45.1 | 28.9 |
| hybrid | qwen3-embedding:0.6b | 0.779 | 0.965 | 0.980 | 0.859 | 45.5 | 29.1 |

Dense cost split: bge-m3 embed 43.5 s + upsert 6.0 s, query = embed 18.7 ms + search 9.1 ms; qwen3-embedding:0.6b embed 39.1 s + upsert 6.0 s, query = embed 17.6 ms + search 11.3 ms.

## Sweeps (MRR@10 / recall@10)

Computed from the stored candidate lists; no new embeddings.

| RRF k | Thai bge-m3 | Thai qwen3-embedding:0.6b | Thai, all-splits corpus bge-m3 | Thai, all-splits corpus qwen3-embedding:0.6b | English bge-m3 | English qwen3-embedding:0.6b |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.966 / 0.991 | 0.967 / 0.995 | 0.933 / 0.964 | 0.925 / 0.969 | 0.872 / 0.982 | 0.855 / 0.980 |
| 1 | 0.965 / 0.991 | 0.967 / 0.995 | 0.932 / 0.965 | 0.924 / 0.969 | 0.872 / 0.982 | 0.859 / 0.980 |
| 3 | 0.967 / 0.991 | 0.966 / 0.995 | 0.929 / 0.965 | 0.922 / 0.970 | 0.870 / 0.983 | 0.859 / 0.979 |
| 10 | 0.967 / 0.991 | 0.961 / 0.993 | 0.924 / 0.968 | 0.916 / 0.968 | 0.865 / 0.981 | 0.858 / 0.978 |
| 30 | 0.967 / 0.991 | 0.959 / 0.989 | 0.920 / 0.965 | 0.914 / 0.966 | 0.858 / 0.970 | 0.852 / 0.973 |
| 60 | 0.966 / 0.991 | 0.958 / 0.988 | 0.920 / 0.965 | 0.914 / 0.965 | 0.857 / 0.971 | 0.851 / 0.973 |
| 100 | 0.966 / 0.991 | 0.958 / 0.988 | 0.920 / 0.964 | 0.913 / 0.965 | 0.857 / 0.970 | 0.851 / 0.973 |

| fusion depth | Thai bge-m3 | Thai qwen3-embedding:0.6b | Thai, all-splits corpus bge-m3 | Thai, all-splits corpus qwen3-embedding:0.6b | English bge-m3 | English qwen3-embedding:0.6b |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.964 / 0.988 | 0.967 / 0.993 | 0.931 / 0.964 | 0.926 / 0.969 | 0.868 / 0.981 | 0.855 / 0.975 |
| 20 | 0.965 / 0.991 | 0.967 / 0.995 | 0.931 / 0.966 | 0.925 / 0.969 | 0.870 / 0.982 | 0.858 / 0.979 |
| 50 | 0.965 / 0.991 | 0.967 / 0.995 | 0.932 / 0.965 | 0.924 / 0.969 | 0.872 / 0.982 | 0.859 / 0.980 |
| 100 | 0.965 / 0.991 | 0.966 / 0.995 | 0.931 / 0.965 | 0.924 / 0.969 | 0.873 / 0.982 | 0.860 / 0.980 |

| BM25 k1, b | Thai | Thai, all-splits corpus | English |
|---|---:|---:|---:|
| 0.9, 0.75 | 0.963 / 0.987 | 0.926 / 0.966 | 0.811 / 0.924 |
| 1.2, 0.4 | 0.957 / 0.984 | 0.924 / 0.961 | 0.800 / 0.927 |
| 1.2, 0.75 | 0.961 / 0.987 | 0.926 / 0.966 | 0.807 / 0.924 |
| 1.2, 0.9 | 0.960 / 0.987 | 0.922 / 0.964 | 0.808 / 0.922 |
| 1.5, 0.75 | 0.961 / 0.985 | 0.922 / 0.966 | 0.806 / 0.921 |
| 2.0, 0.75 | 0.958 / 0.985 | 0.919 / 0.964 | 0.797 / 0.919 |

## Held-out check of the RRF constant

The questions of each set are split in two at random; RRF k is chosen on one half by MRR@10 and scored on the other half, then the halves swap. The numbers are held-out MRR@10, averaged over the two folds, so no figure here was tuned on its own questions.

| Set | Embedder | k chosen (fold 1, fold 2) | Hybrid, chosen k | Hybrid, k = 60 | BM25 | Dense |
|---|---|---|---:|---:|---:|---:|
| Thai | bge-m3 | 0, 3 | 0.965 | 0.966 | 0.961 | 0.945 |
| Thai | qwen3-embedding:0.6b | 1, 0 | 0.967 | 0.958 | 0.961 | 0.934 |
| Thai, all-splits corpus | bge-m3 | 0, 0 | 0.933 | 0.920 | 0.926 | 0.909 |
| Thai, all-splits corpus | qwen3-embedding:0.6b | 0, 0 | 0.925 | 0.914 | 0.926 | 0.889 |
| English | bge-m3 | 1, 0 | 0.871 | 0.857 | 0.807 | 0.827 |
| English | qwen3-embedding:0.6b | 3, 10 | 0.857 | 0.851 | 0.807 | 0.804 |

With k chosen on the other half, hybrid beats BM25 alone in 5 of 6 (set, embedder) cells and beats hybrid with k = 60 in 5 of 6.

## What this means for our defaults

Hybrid with bge-m3 has the best MRR@10 of the three methods in every set (Thai 0.965 vs 0.945 dense and 0.961 BM25; Thai, all-splits corpus 0.932 vs 0.909 dense and 0.926 BM25; English 0.872 vs 0.827 dense and 0.807 BM25). Hybrid is at least as good as dense by itself on every metric in every set, which is why single-lesson topic mode now ranks with hybrid instead of the dense rank_chunks; BM25 by itself trails it by 0.004 to 0.065 MRR@10, and dense by itself is below BM25 in 2 of 3 sets, so neither single retriever is safe in both languages. bge-m3 beats qwen3-embedding:0.6b on MRR@10 in 5 of 6 (set, method) pairs (the exception: Thai hybrid 0.967 vs 0.965); embedding the 1,903 passages of Thai, all-splits corpus took 49 s with bge-m3 and 76 s with qwen3-embedding:0.6b, so bge-m3 stays the job embedder; it is also the model the duplicate-check thresholds were set with. Small RRF constants work best here: over the sweep's 6 columns, k = 0, 1 are within 0.001 of the best mean MRR@10 (0.920, against 0.911 for the usual 60), and the code's k = 1 moves bge-m3 hybrid by -0.001 Thai, +0.012 Thai, all-splits corpus, +0.015 English against 60; k was picked on these same questions, so the hybrid rows are slightly optimistic. A hybrid query takes 21-31 ms, of which 19 ms is embedding the question (BM25 by itself: 0.3 ms), and embedding is most of building the dense index (49 of 55 s for Thai, all-splits corpus), so the embedder call is what to cut when retrieval is slow.

Defaults in the code: library search mode `hybrid` with RRF k = 1 over the top 50 of each retriever, single-lesson topic ranking `hybrid`, and the job embedder `bge-m3`.
