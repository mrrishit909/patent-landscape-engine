# Evaluation

Corpora the demo never uses (seeds 21, 31, 41), each 4,000 patents and 600 papers, 150 benchmark inventions per corpus
(450 in all). A benchmark invention is an existing patent's concepts with one or two swapped, written with another template and,
70% of the time, a non-canonical wording of each concept. Relevance is judged from the hidden concepts, never from the text.
Reproduce with `python -m pl.evaluate`.

**What is circular.** The claim parser is rule-based and the claims it reads were written by templates in the same generator, so its
element splits are close to perfect here and say little about real claims. The retrieval numbers are not circular in the same way:
the retrievers see only text, the wording varies, and relevance comes from concepts they never see. The evidence matrix sits between:
its passages are template sentences, which makes them easier to match than real specifications.

## Retrieval

| Method | nDCG@10 | Recall@50 of near-anticipations | MRR of the first near-anticipation |
|---|---|---|---|
| BM25 (keywords) | 0.699 | 0.426 | 0.697 |
| TF-IDF cosine | 0.582 | 0.316 | 0.573 |
| LSA (dense, learned from the corpus) | 0.591 | 0.323 | 0.581 |
| Fusion of the three | 0.633 | 0.360 | 0.624 |
| Element re-ranking, no citation expansion | 0.786 | 0.460 | 0.784 |
| Element re-ranking + citations (the system) | 0.786 | 0.462 | 0.784 |

A near-anticipation discloses every element but one (or all).

## What paraphrase costs

The same inventions written with every concept in its canonical wording, against the benchmark's mixed wording (nDCG@10):

| Method | Canonical wording | Mixed wording | Lost |
|---|---|---|---|
| BM25 | 0.796 | 0.699 | 0.096 |
| Element re-ranking + citations | 0.896 | 0.786 | 0.110 |

## Evidence matrix and combinations

- Claim parser: the right number of elements on 100.0% of inventions (circular, see above).
- Evidence cells (element x top-10 reference, 18,110 cells): precision 0.984, recall 0.961, F1 0.972 at similarity 0.30.
- Closest combination: the best pair among the top 10 truly covers every element for 435 of 450 inventions; some pair in the whole corpus does for 450.

## White space

The four highest-scoring phrase pairs on each corpus, and how many name the planted gap (sodium-ion cells with thermal management):

- corpus 21: 4 of 4: change material + na-ion (20 papers, 0 patents); immersion cooling + sodium-ion (50 papers, 3 patents); cold plate + layered oxide (19 papers, 1 patent); dielectric fluid bath + oxide chemistry (8 papers, 0 patents)
- corpus 31: 4 of 4: immersion cooling + na-ion (22 papers, 0 patents); heat-exchange panel + layered oxide chemistry (11 papers, 1 patent); liquid heat-exchange + sodium layered (11 papers, 1 patent); phase change material + sodium-ion (39 papers, 6 patents)
- corpus 41: 4 of 4: coolant channel plate + na-ion (18 papers, 0 patents); pcm thermal buffer + sodium-ion (32 papers, 2 patents); immersion cooling + layered oxide chemistry (24 papers, 3 patents); cold plate + sodium layered (19 papers, 3 patents)

Run time 76 s on one core.
