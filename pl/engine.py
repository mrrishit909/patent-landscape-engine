"""Search and analytics over the corpus as text: a claim parser, three retrievers (BM25, TF-IDF, LSA) and their fusion, a
claim-element re-ranker that scores each document by how many of the invention's elements it covers, citation expansion,
an evidence matrix of the best passage per element, the closest combination of two references, landscape clustering with
a white-space score, and citation centrality. No language model: the dense space is LSA learned from this corpus.
"""
import re

import networkx as nx
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

VERSION = "pl-1.0"
BOILERPLATE = ["embodiment", "provided", "comprising", "comprises", "wherein", "configured", "disposed", "system", "claim", "battery", "pack", "cells", "cell", "plurality",
               "arranged", "coupled", "adjacent", "integrated", "positioned", "operable", "adapted", "connected", "study", "embodiments", "includes", "apparatus"]
STOP_AFTER = re.compile(r"\s+(that|which|configured|disposed|coupled|arranged|in thermal|operable|positioned|connected|adapted|integrated|in which|mounted|monitors)\b.*$", re.I)
LEAD = re.compile(r"^(and\s+)?(wherein\s+the\s+\w+\s+further\s+comprises\s+)?((a plurality of|plurality of|one or more|an|a|the)\s+)?", re.I)


def parse_claim(text):
    """Claim elements: the body after 'comprising:', split on semicolons, each cut to its noun phrase.
    ponytail: rule-based, tuned to English patent claim conventions; a learned parser when claims vary more."""
    body = re.split(r"\bcompris(?:ing|es)\s*:?", text, maxsplit=1, flags=re.I)[-1]
    out = []
    for part in re.split(r";|\.\s*$", body):
        p = LEAD.sub("", part.strip().rstrip(".").strip())
        p = STOP_AFTER.sub("", p).strip(" ,")
        if len(p) >= 3:
            out.append(p)
    return out


def sentences(d):
    return [d["title"]] + d["claims"] + [s.strip() + "." for s in d["description"].split(".") if s.strip()]


STOP = sorted(ENGLISH_STOP_WORDS | set(BOILERPLATE))
_STOPSET = set(STOP)


def phrases(text):
    """1-3 word phrases that never cross a stop word or punctuation; a single word only if hyphenated ('sodium-ion')."""
    out = []
    for chunk in re.split(r"[.;:,()]", text.lower()):
        run = []
        for t in re.findall(r"[\w-]+", chunk) + [None]:
            if t is None or t in _STOPSET:
                for n in (1, 2, 3):
                    for i in range(len(run) - n + 1):
                        g = run[i:i + n]
                        if n > 1 or "-" in g[0]:
                            out.append(" ".join(g))
                run = []
            else:
                run.append(t)
    return out


class Index:
    """Built once per corpus from the stored text."""

    w_dense = 0.6                 # LSA share of the passage similarity in the re-ranker

    def __init__(self, docs, citations, dims=160, seed=0):
        self.docs = docs
        text = [" ".join(sentences(d)) for d in docs]
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words=STOP, token_pattern=r"(?u)\b[\w-]+\b")
        X = self.tfidf.fit_transform(text)
        self.X = X
        self.svd = TruncatedSVD(dims, random_state=seed)
        self.Z = normalize(self.svd.fit_transform(X))
        self.count = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[\w-]+\b")
        C = self.count.fit_transform(text).tocsc().astype(float)
        dl = np.asarray(C.sum(axis=1)).ravel()
        df = np.asarray((C > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        k1, b = 1.2, 0.75
        C = C.tocoo()
        denom = C.data + k1 * (1 - b + b * dl[C.row] / dl.mean())
        self.bm = sparse.csr_matrix((C.data * (k1 + 1) / denom, (C.row, C.col)), shape=C.shape)
        self.pass_doc, ptext = [], []
        for i, d in enumerate(docs):
            for s in sentences(d):
                self.pass_doc.append(i)
                ptext.append(s)
        self.pass_doc = np.array(self.pass_doc)
        self.ptext = ptext
        P = self.tfidf.transform(ptext)
        self.P = normalize(P)
        self.PZ = normalize(self.svd.transform(P))
        self.doc_pass = np.split(np.arange(len(ptext)), np.flatnonzero(np.diff(self.pass_doc)) + 1)
        self.G = nx.DiGraph()
        self.G.add_nodes_from(range(len(docs)))
        self.G.add_edges_from(citations)
        self.pagerank = nx.pagerank(self.G.reverse(copy=False), alpha=0.85)

    # -------------------------------------------------- retrievers
    def bm25(self, q):
        v = self.count.transform([q])
        return np.asarray(self.bm @ (v.toarray().ravel() * self.idf)).ravel()

    def tfidf_cos(self, q):
        return np.asarray((normalize(self.X) @ normalize(self.tfidf.transform([q])).T).todense()).ravel()

    def lsa(self, q):
        return self.Z @ normalize(self.svd.transform(self.tfidf.transform([q]))).ravel()

    @staticmethod
    def rrf(*scores, k=60):
        out = np.zeros(len(scores[0]))
        for s in scores:
            rank = np.empty(len(s))
            rank[np.argsort(-s)] = np.arange(len(s))
            out += 1 / (k + rank + 1)
        return out

    def element_sims(self, elements, cand):
        """-> (elements x candidates) best passage similarity, and the passage index behind each."""
        E_t = normalize(self.tfidf.transform(elements))
        E_z = normalize(self.svd.transform(self.tfidf.transform(elements)))
        sims = np.zeros((len(elements), len(cand)))
        best = np.zeros((len(elements), len(cand)), dtype=int)
        for j, d in enumerate(cand):
            ps = self.doc_pass[d]
            s = (1 - self.w_dense) * np.asarray((self.P[ps] @ E_t.T).todense()).T + self.w_dense * (E_z @ self.PZ[ps].T)
            k = s.argmax(axis=1)
            sims[:, j], best[:, j] = s[np.arange(len(elements)), k], ps[k]
        return sims, best

    def search(self, claim, method="element_rerank", k=20, pool=150, threshold=0.42, cite_expand=True):
        """-> dict with ranked doc indices, scores and the parsed elements."""
        elements = parse_claim(claim)
        if method == "bm25":
            s = self.bm25(claim)
        elif method == "tfidf":
            s = self.tfidf_cos(claim)
        elif method == "lsa":
            s = self.lsa(claim)
        elif method == "hybrid":
            s = self.rrf(self.bm25(claim), self.lsa(claim), self.tfidf_cos(claim))
        else:
            s = self.bm25(claim)          # first stage: BM25 beat LSA and the fusion as a candidate generator
        order = np.argsort(-s)
        if method in ("bm25", "tfidf", "lsa", "hybrid"):
            return {"elements": elements, "ranked": order[:k].tolist(), "scores": s[order[:k]].tolist()}
        cand = list(order[:pool])
        if cite_expand:
            for d in order[:10]:
                cand += list(self.G.successors(int(d))) + list(self.G.predecessors(int(d)))
        cand = list(dict.fromkeys(int(c) for c in cand))
        sims, _ = self.element_sims(elements, cand)
        covered = 1 / (1 + np.exp(-(sims - threshold) * 25))           # soft "this element is disclosed"
        score = covered.sum(axis=0) + 0.2 * sims.mean(axis=0)
        o = np.argsort(-score)
        return {"elements": elements, "ranked": [cand[i] for i in o[:k]], "scores": score[o[:k]].tolist(), "pool": len(cand)}

    def evidence(self, elements, docs_idx, threshold=0.42):
        sims, best = self.element_sims(elements, docs_idx)
        return [[{"score": float(sims[e, j]), "disclosed": bool(sims[e, j] >= threshold), "passage": self.ptext[best[e, j]]} for j in range(len(docs_idx))] for e in range(len(elements))]

    def best_pair(self, elements, docs_idx, threshold=0.42):
        """Closest combination: two references that together disclose the most elements (ties by summed similarity)."""
        sims, _ = self.element_sims(elements, docs_idx)
        hit = sims >= threshold
        best = None
        for a in range(len(docs_idx)):
            for b in range(a + 1, len(docs_idx)):
                cov = int((hit[:, a] | hit[:, b]).sum())
                key = (cov, float(np.maximum(sims[:, a], sims[:, b]).sum()))
                if best is None or key > best[0]:
                    best = (key, a, b)
        (cov, _), a, b = best
        return {"docs": [docs_idx[a], docs_idx[b]], "covered": cov, "of": len(elements)}

    # -------------------------------------------------- landscape
    def landscape(self, k=12, since=2021, seed=0):
        km = KMeans(k, n_init=4, random_state=seed).fit(self.Z)
        lab = km.labels_
        terms = np.array(self.tfidf.get_feature_names_out())
        out = []
        pats = np.array([d["kind"] == "patent" for d in self.docs])
        recent = np.array([d["year"] >= since for d in self.docs])
        tot_p, tot_n = (pats & recent).sum(), (~pats & recent).sum()
        for c in range(k):
            m = lab == c
            cen = np.asarray(self.X[m].mean(axis=0)).ravel()
            top = [t for t in terms[np.argsort(-cen)] if " " in t or len(t) > 5][:5]
            rp, rn = int((m & pats & recent).sum()), int((m & ~pats & recent).sum())
            score = ((rn + 1) / (tot_n + k)) / ((rp + 1) / (tot_p + k))
            assignees = {}
            for i in np.flatnonzero(m & pats):
                assignees[self.docs[i]["assignee"]] = assignees.get(self.docs[i]["assignee"], 0) + 1
            out.append({"cluster": c, "terms": top, "patents": int((m & pats).sum()), "papers": int((m & ~pats).sum()), "patents_recent": rp, "papers_recent": rn,
                        "white_space": float(score) if rn >= 15 else 0.0, "assignees": assignees, "members": np.flatnonzero(m)})
        return out, lab

    def white_space(self, since=2021, min_papers=8, top=8):
        """Pairs of phrases that recent papers put together far more often than recent patents do. Phrases are 1-3 word
        n-grams in at least 15 documents; a pair whose phrases overlap ('sodium', 'sodium-ion cell') is skipped."""
        texts = [" ".join(sentences(d)) for d in self.docs]
        cv = CountVectorizer(analyzer=phrases, min_df=15, binary=True)
        B = cv.fit_transform(texts).tocsr()
        names = cv.get_feature_names_out()
        recent = np.array([d["year"] >= since for d in self.docs])
        pat = np.array([d["kind"] == "patent" for d in self.docs])
        Bn, Bp = B[recent & ~pat], B[recent & pat]
        cn = (Bn.T @ Bn).tocoo()
        cp = (Bp.T @ Bp).tocsr()
        n_n, n_p = Bn.shape[0], Bp.shape[0]
        out = []
        for i, j, v in zip(cn.row, cn.col, cn.data):
            if i >= j or v < min_papers:
                continue
            a, b = names[i], names[j]
            if set(a.split()) & set(b.split()):
                continue
            pv = cp[i, j]
            out.append({"a": a, "b": b, "papers": int(v), "patents": int(pv), "score": float(((v + 1) / n_n) / ((pv + 1) / n_p))})
        out.sort(key=lambda x: -x["score"])
        keep, seen = [], set()
        for x in out:                          # one pair per phrase, so the list is not ten spellings of the same gap
            if any(x["a"] in y or y in x["a"] or x["b"] in y or y in x["b"] for y in seen):
                continue
            seen |= {x["a"], x["b"]}
            keep.append(x)
            if len(keep) == top:
                break
        return keep
