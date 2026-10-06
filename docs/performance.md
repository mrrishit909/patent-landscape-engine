# Performance

Docker stack (one uvicorn process, one worker, Postgres 16) after the demo: 4,000 patents, 600 papers, 5,569 claims, 15,959 claim
elements, 19,313 citations, one search session with 40 evidence cells. Reproduce with `make demo`, then `make load-test`.

## Reads: a document's citation graph and an assignee's portfolio, alternating, closed loop, 10 s per level

| Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|
| 1 | 1283 | 128.3 req/s | 7.2 ms | 12.9 ms | 22.1 ms | 0.00% |
| 8 | 1630 | 162.5 req/s | 38.2 ms | 104.0 ms | 183.7 ms | 0.00% |
| 32 | 1513 | 149.6 req/s | 166.6 ms | 271.8 ms | 357.7 ms | 0.00% |

Hardware: arm64, 12 cores, client and server on the same machine. Throughput levels off at about 150 requests a second because
one Python process serves them; the citation graph and PageRank live in memory with the search index, so a read is a few
small queries plus graph lookups. Each tenant's index is built on first use and rebuilt only when its corpus changes.

## Compute (in-process, one core)

| Work | Time |
|---|---|
| Generate the corpus: 4,600 documents, families, 19,313 citations | 5.3 s |
| Build the index: TF-IDF, BM25, 160-dimension LSA, 52,523 passages, citation graph and PageRank | 1.4 s |
| BM25 over the corpus | under 1 ms |
| Prior-art search: BM25 top 150 plus citations, element re-ranking over passages | about 26 ms |
| Evidence matrix and closest two-reference combination over the top 10 | about 31 ms |
| Clustering (k-means on LSA) and white space (phrase pairs, papers against patents) | 0.6 s |
| Evaluation: three corpora, 450 inventions, six methods | 76 s |

Not measured: millions of documents. The passage matrix and the brute-force cosine would need an approximate-nearest-neighbour
index and a sharded inverted index at that size; the element re-ranker only ever touches a few hundred candidates, so it would not
change.
