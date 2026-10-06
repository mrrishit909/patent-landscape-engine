"""Held-out evaluation on corpora the demo never uses (seeds 21, 31, 41), 150 benchmark inventions each. Relevance comes from
the hidden concepts: a document's gain is the share of the invention's elements it discloses, in any wording, squared.
The evidence threshold (0.30) was tuned on inventions from the demo corpus, not these.

    python -m pl.evaluate > docs/evaluation.md
"""
import time

import numpy as np

from . import engine as E, world as W

SEEDS = (21, 31, 41)
N = 150
METHODS = [("bm25", "BM25 (keywords)", {}), ("tfidf", "TF-IDF cosine", {}), ("lsa", "LSA (dense, learned from the corpus)", {}), ("hybrid", "Fusion of the three", {}),
           ("element_rerank", "Element re-ranking, no citation expansion", {"cite_expand": False}), ("element_rerank", "Element re-ranking + citations (the system)", {})]


def ndcg(gains, ranked, ideal, k=10):
    disc = 1 / np.log2(np.arange(2, k + 2))
    return float((gains[ranked[:k]] * disc[:len(ranked[:k])]).sum() / max((ideal[:k] * disc).sum(), 1e-12))


def pair_exists(dis, concepts):
    """Truth: is there any two documents that together disclose every element?"""
    m = set(concepts)
    subsets = {frozenset(d & m) for d in dis}
    return any(a | b == m for a in subsets for b in subsets)


def main():
    t0 = time.time()
    res = {name: {"ndcg": [], "recall50": [], "mrr": []} for _, name, _ in METHODS}
    para = {"bm25": [], "element_rerank": []}
    canon = {"bm25": [], "element_rerank": []}
    cells, parsed, pairs, ws = [], [], [], []
    for seed in SEEDS:
        C = W.corpus(seed)
        dis = C["disclosed"]
        ix = E.Index(C["docs"], C["citations"])
        Q = W.inventions(seed, N, C["docs"])
        Qc = W.inventions(seed, N, C["docs"], canonical_p=1.0)
        for q, qc in zip(Q, Qc):
            gains = np.array([W.truth_gain(x, q["concepts"]) for x in dis])
            ideal = np.sort(gains)[::-1]
            n = len(q["concepts"])
            rel = set(np.flatnonzero(gains >= ((n - 1) / n) ** 2 - 1e-9))
            for m, name, kw in METHODS:
                r = ix.search(q["claim"], m, k=50, **kw)
                rk = np.array(r["ranked"])
                res[name]["ndcg"].append(ndcg(gains, rk, ideal))
                res[name]["recall50"].append(len(rel & set(rk.tolist())) / max(len(rel), 1))
                first = next((i for i, d in enumerate(rk) if d in rel), None)
                res[name]["mrr"].append(0 if first is None else 1 / (first + 1))
                if name.endswith("(the system)"):
                    els = r["elements"]
                    parsed.append(len(els) == n)
                    if len(els) == n:
                        ev = ix.evidence(els, rk[:10].tolist(), 0.30)
                        for e, c in enumerate(q["concepts"]):
                            for j, d in enumerate(rk[:10]):
                                cells.append((ev[e][j]["disclosed"], c in dis[d]))
                        bp = ix.best_pair(els, rk[:10].tolist(), 0.30)
                        pairs.append((bool(set().union(dis[bp["docs"][0]], dis[bp["docs"][1]]) >= set(q["concepts"])), pair_exists(dis, q["concepts"])))
            for key in para:
                for qq, store in ((q, para), (qc, canon)):
                    rk = np.array(ix.search(qq["claim"], key, k=10)["ranked"])
                    store[key].append(ndcg(gains, rk, ideal))
        top = ix.white_space()[:4]
        hits = 0
        for x in top:
            def con(p):
                return {k for k, forms in enumerate(W.CONCEPTS) for f in forms if p in f.lower() or (len(p) > 6 and p.split()[0] in f.lower().split()[0])}
            a, b = con(x["a"]), con(x["b"])
            hits += bool((a & {W.GAP[0]} and b & set(W.GAP[1:])) or (b & {W.GAP[0]} and a & set(W.GAP[1:])))
        ws.append((seed, hits, len(top), [f"{x['a']} + {x['b']} ({x['papers']} papers, {x['patents']} patents)" for x in top]))
    out = ["# Evaluation", "", f"Corpora the demo never uses (seeds {', '.join(map(str, SEEDS))}), each 4,000 patents and 600 papers, {N} benchmark inventions per corpus",
           f"({N * len(SEEDS)} in all). A benchmark invention is an existing patent's concepts with one or two swapped, written with another template and,",
           "70% of the time, a non-canonical wording of each concept. Relevance is judged from the hidden concepts, never from the text.",
           "Reproduce with `python -m pl.evaluate`.", "",
           "**What is circular.** The claim parser is rule-based and the claims it reads were written by templates in the same generator, so its",
           "element splits are close to perfect here and say little about real claims. The retrieval numbers are not circular in the same way:",
           "the retrievers see only text, the wording varies, and relevance comes from concepts they never see. The evidence matrix sits between:",
           "its passages are template sentences, which makes them easier to match than real specifications.", "",
           "## Retrieval", "", "| Method | nDCG@10 | Recall@50 of near-anticipations | MRR of the first near-anticipation |", "|---|---|---|---|"]
    for _, name, _ in METHODS:
        r = res[name]
        out.append(f"| {name} | {np.mean(r['ndcg']):.3f} | {np.mean(r['recall50']):.3f} | {np.mean(r['mrr']):.3f} |")
    out += ["", "A near-anticipation discloses every element but one (or all).", "",
            "## What paraphrase costs", "", "The same inventions written with every concept in its canonical wording, against the benchmark's mixed wording (nDCG@10):", "",
            "| Method | Canonical wording | Mixed wording | Lost |", "|---|---|---|---|"]
    for k, name in (("bm25", "BM25"), ("element_rerank", "Element re-ranking + citations")):
        a, b = np.mean(canon[k]), np.mean(para[k])
        out.append(f"| {name} | {a:.3f} | {b:.3f} | {a - b:.3f} |")
    tp = sum(1 for p, y in cells if p and y)
    pp = sum(1 for p, _ in cells if p)
    yy = sum(1 for _, y in cells if y)
    prec, rec = tp / max(pp, 1), tp / max(yy, 1)
    found = sum(1 for got, _ in pairs if got)
    exists = sum(1 for _, ex in pairs if ex)
    out += ["", "## Evidence matrix and combinations", "",
            f"- Claim parser: the right number of elements on {100 * np.mean(parsed):.1f}% of inventions (circular, see above).",
            f"- Evidence cells (element x top-10 reference, {len(cells):,} cells): precision {prec:.3f}, recall {rec:.3f}, F1 {2 * prec * rec / max(prec + rec, 1e-9):.3f} at similarity 0.30.",
            f"- Closest combination: the best pair among the top 10 truly covers every element for {found} of {len(pairs)} inventions; some pair in the whole corpus does for {exists}.",
            "", "## White space", "", "The four highest-scoring phrase pairs on each corpus, and how many name the planted gap (sodium-ion cells with thermal management):", ""]
    for seed, hits, n, txt in ws:
        out.append(f"- corpus {seed}: {hits} of {n}: " + "; ".join(txt).replace(' 1 patents', ' 1 patent'))
    out += ["", f"Run time {time.time() - t0:.0f} s on one core."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
