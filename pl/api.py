"""Public API (modular monolith). Blueprint services map to: patent ingest (corpus load), claim parser (elements at ingest
and for every query), citation graph (centrality, forward and backward citations), embedding index (TF-IDF, BM25 and an LSA
space learned from the corpus), prior-art search (fusion, element re-ranking, citation expansion), claim chart (evidence
matrix, claim comparison, export), landscape clustering (clusters, white space) and portfolio analytics (assignees).

    uvicorn pl.api:app          python -m core.jobs pl.api      # the worker
"""
import csv
import io
import threading
import time
import uuid

import numpy as np
from fastapi import Depends, Header
from fastapi.encoders import jsonable_encoder
from fastapi.responses import PlainTextResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from core import audit, db, jobs
from core.app import Ctx, Problem, create_app, run

from . import engine as E, world as W

READ = {"corpus:read", "jobs:read"}
WORK = READ | {"search:run", "landscape:run"}
PERMISSIONS = {"viewer": READ, "analyst": WORK, "attorney": WORK | {"corpus:load", "search:sign_off", "audit:read"}}
app = create_app("patent-landscape-engine", PERMISSIONS)
auth = app.state.auth
IdemKey = Header(None, alias="Idempotency-Key")
EVIDENCE_THRESHOLD = 0.30            # an element counts as disclosed by a passage at this similarity (tuned on training inventions)
_ix, _lock = {}, threading.Lock()


def worker_ctx(job):
    return Ctx(job["tenant_id"], uuid.UUID(job["payload"]["actor_id"]), "worker", "system")


def pid(t, number):
    return uuid.uuid5(t, f"doc-{number}")


def corpus_seed(c):
    r = c.execute("SELECT seed FROM corpus").fetchone()
    if not r:
        raise Problem(409, "no_corpus", "load the corpus first: POST /v1/corpus:load")
    return r["seed"]


def index(c, tenant):
    """The search index for this tenant's corpus, rebuilt when the corpus changes. -> (Index, rows in index order)"""
    n = c.execute("SELECT count(*) AS n FROM patent").fetchone()["n"]
    if not n:
        raise Problem(409, "no_corpus", "load the corpus first: POST /v1/corpus:load")
    with _lock:
        hit = _ix.get(tenant)
        if hit and hit[0] == n:
            return hit[1], hit[2]
        rows = c.execute("""SELECT p.patent_id, p.number, p.doc_type, p.title, p.description, p.year, a.name AS assignee,
                                   coalesce(array_agg(cl.text ORDER BY cl.claim_no) FILTER (WHERE cl.text IS NOT NULL), '{}') AS claims
                              FROM patent p LEFT JOIN assignee a USING (assignee_id) LEFT JOIN claim cl USING (patent_id)
                             GROUP BY p.patent_id, a.name ORDER BY p.number""").fetchall()
        docs = [{"kind": r["doc_type"], "number": r["number"], "title": r["title"], "description": r["description"], "year": r["year"], "claims": list(r["claims"]), "assignee": r["assignee"]} for r in rows]
        pos = {r["patent_id"]: i for i, r in enumerate(rows)}
        cites = [(pos[x["citing_id"]], pos[x["cited_id"]]) for x in c.execute("SELECT citing_id, cited_id FROM citation")]
        ix = E.Index(docs, cites)
        _ix[tenant] = (n, ix, rows)
        return ix, rows


def truth_for(seed, numbers):
    """Simulation truth (hidden concepts behind every document), looked up by number. Shown only to judge the search."""
    C = W.corpus(seed)
    by = {d["number"]: C["disclosed"][i] for i, d in enumerate(C["docs"])}
    return [by.get(n, set()) for n in numbers]


# ---------------------------------------------------------------- ingest

class LoadIn(BaseModel):
    seed: int = Field(13, ge=0, le=10 ** 6)


@app.post("/v1/corpus:load", status_code=202, tags=["ingest"], summary="(+) Load the synthetic battery-pack corpus in a background job: 4,000 patents in families with claims, inventors, classifications and citations, and 600 papers; every claim is parsed into elements at ingest")
def load(body: LoadIn, ctx: Ctx = Depends(auth("corpus:load")), idem: str | None = IdemKey):
    def work(c):
        if c.execute("SELECT 1 FROM corpus").fetchone():
            raise Problem(409, "corpus_exists")
        return 202, jobs.enqueue(c, ctx, "corpus.load", body.model_dump())
    return run(ctx, idem, body, work)


@jobs.handler("corpus.load")
def load_job(c, job):
    t, seed = job["tenant_id"], job["payload"]["seed"]
    C = W.corpus(seed)
    docs = C["docs"]
    r = np.random.default_rng(seed)
    aid = {k: uuid.uuid5(t, f"assignee-{k}") for k in range(len(W.ASSIGNEES))}
    db.load(c, "assignee", ["assignee_id", "tenant_id", "name"], [(aid[k], t, a[0]) for k, a in enumerate(W.ASSIGNEES)])
    fams = {i: d.get("family_of", i) for i, d in enumerate(docs) if d["kind"] == "patent"}
    root = {}
    for i in fams:                                   # follow continuation chains to the root (bounded: same-year links can loop)
        j = i
        for _ in range(20):
            if fams.get(j, j) == j:
                break
            j = fams[j]
        root[i] = j
    fid = {j: uuid.uuid5(t, f"family-{docs[j]['number']}") for j in set(root.values())}
    db.load(c, "family", ["family_id", "tenant_id", "root_number"], [(f, t, docs[j]["number"]) for j, f in fid.items()])
    c.execute("INSERT INTO corpus (tenant_id, seed) VALUES (%s,%s)", [t, seed])
    db.load(c, "patent", ["patent_id", "tenant_id", "number", "doc_type", "title", "description", "year", "assignee_id", "family_id"],
            [(pid(t, d["number"]), t, d["number"], d["kind"], d["title"], d["description"], d["year"], aid[d["assignee"]] if d["assignee"] is not None else None, fid[root[i]] if i in root else None) for i, d in enumerate(docs)])
    pats = [(i, d) for i, d in enumerate(docs) if d["kind"] == "patent"]
    db.load(c, "publication", ["patent_id", "tenant_id", "publication_number", "kind_code", "published_year"], [(pid(t, d["number"]), t, d["number"] + "B2", "B2", d["year"] + int(r.integers(2, 4))) for _, d in pats])
    claims, elements = [], []
    for _, d in pats:
        for k, text in enumerate(d["claims"], 1):
            cid = uuid.uuid5(t, f"claim-{d['number']}-{k}")
            claims.append((cid, t, pid(t, d["number"]), k, text, k == 1))
            elements += [(cid, e, el, t) for e, el in enumerate(E.parse_claim(text), 1)] if k == 1 else []
    db.load(c, "claim", ["claim_id", "tenant_id", "patent_id", "claim_no", "text", "independent"], claims)
    db.load(c, "claim_element", ["claim_id", "element_no", "text", "tenant_id"], elements)
    first = ["A.", "B.", "C.", "D.", "E.", "J.", "K.", "L.", "M.", "S."]
    last = ["Okafor", "Lindqvist", "Tanaka", "Moreau", "Haddad", "Novak", "Reyes", "Chen", "Patel", "Brennan", "Kowalski", "Sato"]
    db.load(c, "inventor", ["inventor_id", "tenant_id", "patent_id", "name"], [(uuid.uuid5(t, f"inv-{d['number']}-{k}"), t, pid(t, d["number"]), f"{first[r.integers(10)]} {last[r.integers(12)]}") for _, d in pats for k in range(int(r.integers(1, 4)))])
    db.load(c, "citation", ["citing_id", "cited_id", "tenant_id"], [(pid(t, docs[a]["number"]), pid(t, docs[b]["number"]), t) for a, b in C["citations"]])
    db.load(c, "classification", ["patent_id", "cpc", "tenant_id"], [(pid(t, d["number"]), cpc, t) for d in docs for cpc in d["cpc"]])
    audit.record(c, worker_ctx(job), "corpus.loaded", "corpus", seed, {"patents": len(pats), "papers": len(docs) - len(pats), "citations": len(C["citations"])})
    return {"patents": len(pats), "papers": len(docs) - len(pats), "claims": len(claims), "claim_elements": len(elements), "citations": len(C["citations"]),
            "families": len(fid), "assignees": len(aid), "years": [min(d["year"] for d in docs), max(d["year"] for d in docs)]}


# ---------------------------------------------------------------- prior-art search

class SearchIn(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    claim: str = Field(min_length=20, max_length=5000, description="the proposed independent claim, 'An apparatus comprising: ...; ...; and ...'")
    k: int = Field(10, ge=3, le=50)
    benchmark_id: str | None = Field(None, description="(+) a generated invention whose hidden truth is known; the response then scores itself")


METHODS_COMPARED = ("bm25", "lsa", "hybrid")


@app.post("/v1/search/prior-art", status_code=201, tags=["search"], summary="Break a proposed claim into elements, retrieve prior art (BM25 first stage, citation expansion, element re-ranking on TF-IDF and LSA passage similarity), build the evidence matrix and the closest two-reference combination; stored as a search session")
def prior_art(body: SearchIn, ctx: Ctx = Depends(auth("search:run")), idem: str | None = IdemKey):
    def work(c):
        seed = corpus_seed(c)
        ix, rows = index(c, ctx.tenant_id)
        t0 = time.perf_counter()
        r = ix.search(body.claim, "element_rerank", k=body.k)
        els = r["elements"]
        if len(els) < 2:
            raise Problem(422, "too_few_elements", f"the parser found {len(els)} element(s): write the claim as 'comprising: element; element; and element'")
        top = r["ranked"]
        ev = ix.evidence(els, top, EVIDENCE_THRESHOLD)
        pair = ix.best_pair(els, top, EVIDENCE_THRESHOLD)
        ms = round((time.perf_counter() - t0) * 1000)
        sid = uuid.uuid7()
        results = []
        for j, d in enumerate(top):
            row = rows[d]
            cov = [ev[e][j]["disclosed"] for e in range(len(els))]
            results.append({"rank": j + 1, "number": row["number"], "doc_type": row["doc_type"], "title": row["title"], "assignee": row["assignee"], "year": row["year"],
                            "score": round(r["scores"][j], 3), "elements_disclosed": int(sum(cov)), "disclosed": cov, "pagerank_pct": round(100 * pr_pct(ix, d), 1)})
        c.execute("INSERT INTO search_session (session_id, tenant_id, title, claim_text, elements, method, results, created_by) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                  [sid, ctx.tenant_id, body.title, body.claim, Jsonb(els), f"{E.VERSION} bm25 + element re-rank + citations", Jsonb(results), ctx.actor_id])
        db.load(c, "evidence_match", ["session_id", "patent_id", "element_no", "score", "disclosed", "passage", "tenant_id"],
                [(sid, rows[d]["patent_id"], e + 1, ev[e][j]["score"], ev[e][j]["disclosed"], ev[e][j]["passage"], ctx.tenant_id) for j, d in enumerate(top) for e in range(len(els))])
        audit.record(c, ctx, "search.run", "search_session", sid, {"title": body.title, "elements": len(els), "top": results[0]["number"]})
        out = {"session_id": sid, "elements": els, "results": results, "ms": ms, "candidates_considered": r["pool"],
               "evidence": [{"number": rows[d]["number"], "cells": [{"element": e + 1, **ev[e][j]} for e in range(len(els))]} for j, d in enumerate(top[:6])],
               "closest_combination": {"numbers": [rows[x]["number"] for x in pair["docs"]], "titles": [rows[x]["title"] for x in pair["docs"]], "covered": pair["covered"], "of": pair["of"]},
               "how": "elements by the claim parser; candidates: the top 150 by BM25 plus the citations of the top 10; each candidate scored by how many elements its best-matching passage covers (40% TF-IDF cosine, 60% LSA cosine per passage, soft-thresholded) with average similarity as the tie-break; an element counts as disclosed at similarity 0.30"}
        if body.benchmark_id:
            out["simulation_truth"] = judge(ix, rows, seed, body)
        return 201, out
    return run(ctx, idem, body, work)


def pr_pct(ix, d):
    """Centrality percentile of a document in the citation graph."""
    if not hasattr(ix, "_pr_rank"):
        v = np.array([ix.pagerank[i] for i in range(len(ix.docs))])
        ix._pr_rank = np.argsort(np.argsort(v)) / max(len(v) - 1, 1)
    return float(ix._pr_rank[d])


def judge(ix, rows, seed, body):
    inv = W.demo_invention(seed) if body.benchmark_id == "INV-DEMO" else next((q for q in W.inventions(seed, 300, W.corpus(seed)["docs"]) if q["id"] == body.benchmark_id), None)
    if not inv:
        raise Problem(404, "benchmark_not_found")
    numbers = [r["number"] for r in rows]
    dis = truth_for(seed, numbers)
    gains = np.array([W.truth_gain(x, inv["concepts"]) for x in dis])
    n = len(inv["concepts"])
    best = np.argsort(-gains)
    def ndcg(ranked):
        disc = 1 / np.log2(np.arange(2, 12))
        return float((gains[ranked[:10]] * disc[:len(ranked[:10])]).sum() / (gains[best[:10]] * disc).sum())
    per = {}
    for m in METHODS_COMPARED + ("element_rerank",):
        rk = ix.search(body.claim, m, k=10)["ranked"]
        per[m] = {"ndcg10": round(ndcg(np.array(rk)), 3), "top10_with_all_but_one": int(sum(gains[d] >= ((n - 1) / n) ** 2 - 1e-9 for d in rk))}
    return {"what": "the concepts behind every document and the invention, which no search sees", "invention_concepts": [W.CONCEPTS[c][0] for c in inv["concepts"]],
            "documents_disclosing_all": int((gains >= 1 - 1e-9).sum()), "documents_disclosing_all_but_one": int((gains >= ((n - 1) / n) ** 2 - 1e-9).sum() - (gains >= 1 - 1e-9).sum()),
            "by_method": per, "in_white_space": bool(set(inv["concepts"]) & {W.GAP[0]} and set(inv["concepts"]) & set(W.GAP[1:]))}


class CompareIn(BaseModel):
    claim: str = Field(min_length=20, max_length=5000)
    number: str = Field(min_length=3, max_length=30)


@app.post("/v1/claims/compare", tags=["search"], summary="A claim chart for one reference: each element of the claim against that document's best passage")
def compare(body: CompareIn, ctx: Ctx = Depends(auth("search:run"))):
    with db.tx(ctx.tenant_id) as c:
        ix, rows = index(c, ctx.tenant_id)
    pos = next((i for i, r in enumerate(rows) if r["number"] == body.number), None)
    if pos is None:
        raise Problem(404, "document_not_found")
    els = E.parse_claim(body.claim)
    if not els:
        raise Problem(422, "too_few_elements")
    ev = ix.evidence(els, [pos], EVIDENCE_THRESHOLD)
    return {"number": body.number, "title": rows[pos]["title"], "elements": [{"element": e, **ev[k][0]} for k, e in enumerate(els)], "disclosed": sum(ev[k][0]["disclosed"] for k in range(len(els))), "of": len(els)}


class ExportIn(BaseModel):
    session_id: uuid.UUID
    format: str = Field("csv", pattern="^(csv|json)$")


@app.post("/v1/claim-charts/export", tags=["search"], summary="The evidence matrix of a search session as CSV or JSON")
def export(body: ExportIn, ctx: Ctx = Depends(auth("corpus:read"))):
    with db.tx(ctx.tenant_id) as c:
        s = c.execute("SELECT * FROM search_session WHERE session_id = %s", [body.session_id]).fetchone()
        if not s:
            raise Problem(404, "session_not_found")
        rows = c.execute("""SELECT p.number, e.element_no, e.score, e.disclosed, e.passage FROM evidence_match e JOIN patent p USING (patent_id)
                             WHERE e.session_id = %s ORDER BY p.number, e.element_no""", [body.session_id]).fetchall()
    if body.format == "json":
        return jsonable_encoder({"session_id": body.session_id, "elements": s["elements"], "signed_off": s["signed_off_by"] is not None, "cells": rows})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["reference", "element_no", "element", "similarity", "disclosed", "passage"])
    for r in rows:
        w.writerow([r["number"], r["element_no"], s["elements"][r["element_no"] - 1], f"{r['score']:.3f}", "yes" if r["disclosed"] else "no", r["passage"]])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv")


class SignOffIn(BaseModel):
    note: str = Field(min_length=3, max_length=500)


@app.post("/v1/search-sessions/{session_id}/sign-off", tags=["search"], summary="(+) An attorney signs off the search as the basis for a filing decision; never the person who ran it")
def sign_off(session_id: uuid.UUID, body: SignOffIn, ctx: Ctx = Depends(auth("search:run")), idem: str | None = IdemKey):
    def work(c):
        s = c.execute("SELECT * FROM search_session WHERE session_id = %s", [session_id]).fetchone()
        if not s:
            raise Problem(404, "session_not_found")
        if s["created_by"] == ctx.actor_id:
            raise Problem(409, "four_eyes", "the person who ran the search cannot sign it off")
        if "search:sign_off" not in PERMISSIONS[ctx.role]:
            raise Problem(403, "forbidden", "sign-off needs an attorney")
        if s["signed_off_by"]:
            raise Problem(409, "already_signed_off")
        c.execute("UPDATE search_session SET signed_off_by = %s, signed_off_at = now(), sign_off_note = %s WHERE session_id = %s", [ctx.actor_id, body.note, session_id])
        audit.record(c, ctx, "search.signed_off", "search_session", session_id, {"note": body.note})
        return 200, {"session_id": session_id, "signed_off_by": ctx.actor_name, "note": body.note}
    return run(ctx, idem, body, work)


# ---------------------------------------------------------------- graph, landscape, portfolio

@app.get("/v1/patents/{number}/graph", tags=["graph"], summary="A document's citations backward and forward, its family, and its centrality")
def graph(number: str, ctx: Ctx = Depends(auth("corpus:read"))):
    with db.tx(ctx.tenant_id) as c:
        ix, rows = index(c, ctx.tenant_id)
        p = c.execute("SELECT p.*, a.name AS assignee FROM patent p LEFT JOIN assignee a USING (assignee_id) WHERE number = %s", [number]).fetchone()
        if not p:
            raise Problem(404, "document_not_found")
        fam = c.execute("SELECT number, year FROM patent WHERE family_id = %s AND number <> %s ORDER BY year", [p["family_id"], number]).fetchall() if p["family_id"] else []
        inv = [r["name"] for r in c.execute("SELECT name FROM inventor WHERE patent_id = %s ORDER BY name", [p["patent_id"]])]
        cpc = [r["cpc"] for r in c.execute("SELECT cpc FROM classification WHERE patent_id = %s", [p["patent_id"]])]
    i = next(k for k, r in enumerate(rows) if r["number"] == number)
    item = lambda j: {"number": rows[j]["number"], "title": rows[j]["title"], "year": rows[j]["year"], "assignee": rows[j]["assignee"]}     # noqa: E731
    back, fwd = sorted(ix.G.successors(i)), sorted(ix.G.predecessors(i))
    return jsonable_encoder({"number": number, "title": p["title"], "doc_type": p["doc_type"], "assignee": p["assignee"], "year": p["year"], "inventors": inv, "cpc": cpc,
                             "family": fam, "cites": [item(j) for j in back], "cited_by": [item(j) for j in fwd][:30], "cited_by_count": len(fwd), "pagerank_percentile": round(100 * pr_pct(ix, i), 1)})


class LandscapeIn(BaseModel):
    clusters: int = Field(12, ge=4, le=30)
    since: int = Field(2021, ge=2008, le=2025)


@app.post("/v1/landscapes", tags=["landscape"], summary="Clusters of the field with who files in each, and white space: pairs of ideas recent papers combine far more often than recent patents")
def landscapes(body: LandscapeIn, ctx: Ctx = Depends(auth("landscape:run"))):
    with db.tx(ctx.tenant_id) as c:
        seed = corpus_seed(c)
        ix, rows = index(c, ctx.tenant_id)
        audit.record(c, ctx, "landscape.run", "corpus", seed, {"clusters": body.clusters, "since": body.since})
    t0 = time.perf_counter()
    cl, _ = ix.landscape(body.clusters, body.since)
    ws = ix.white_space(body.since)
    ms = round((time.perf_counter() - t0) * 1000)
    names = sorted({r["assignee"] for r in rows if r["assignee"]})
    clusters = [{**{k: v for k, v in x.items() if k not in ("members", "assignees")}, "leader": max(x["assignees"], key=x["assignees"].get) if x["assignees"] else None,
                 "leader_share": round(max(x["assignees"].values()) / max(x["patents"], 1), 3) if x["assignees"] else 0,
                 "assignees": {a: x["assignees"].get(a, 0) for a in names}} for x in cl]
    clusters.sort(key=lambda x: -x["patents"])
    hits = [gap_pair(x) for x in ws]
    return jsonable_encoder({"clusters": clusters, "white_space": [{**x, "in_planted_gap": h} for x, h in zip(ws, hits)], "assignees": names, "ms": ms,
                             "simulation_truth": {"what": "the planted white space: sodium-ion cells with thermal management, common in papers since 2021 and rare in patents", "top_pairs_in_gap": sum(hits[:4]), "of": min(4, len(hits))}})


def gap_pair(x):
    """Evaluation only: does a phrase pair name the planted gap (sodium-ion on one side, its thermal partners on the other)?"""
    def concepts(p):
        return {k for k, forms in enumerate(W.CONCEPTS) for f in forms if p in f.lower() or (len(p) > 6 and p.split()[0] in f.lower().split()[0])}
    a, b = concepts(x["a"]), concepts(x["b"])
    na, th = {W.GAP[0]}, set(W.GAP[1:])
    return bool((a & na and b & th) or (b & na and a & th))


@app.get("/v1/assignees/{name}/portfolio", tags=["landscape"], summary="An assignee's portfolio: size by year and classification, citations received, centrality, its most-cited patents")
def portfolio(name: str, ctx: Ctx = Depends(auth("corpus:read"))):
    with db.tx(ctx.tenant_id) as c:
        ix, rows = index(c, ctx.tenant_id)
        a = c.execute("SELECT * FROM assignee WHERE name = %s", [name]).fetchone()
        if not a:
            raise Problem(404, "assignee_not_found")
        cpc = c.execute("SELECT cl.cpc, count(*) AS n FROM classification cl JOIN patent p USING (patent_id) WHERE p.assignee_id = %s GROUP BY 1 ORDER BY 2 DESC", [a["assignee_id"]]).fetchall()
    mine = [i for i, r in enumerate(rows) if r["assignee"] == name]
    fwd = {i: ix.G.in_degree(i) for i in mine}
    self_cites = sum(1 for i in mine for j in ix.G.predecessors(i) if rows[j]["assignee"] == name)
    years = {}
    for i in mine:
        years[rows[i]["year"]] = years.get(rows[i]["year"], 0) + 1
    pr = sum(ix.pagerank[i] for i in mine) / sum(ix.pagerank[i] for i, r in enumerate(rows) if r["doc_type"] == "patent")
    top = sorted(mine, key=lambda i: -fwd[i])[:5]
    return jsonable_encoder({"assignee": name, "patents": len(mine), "share_of_patents": round(len(mine) / sum(1 for r in rows if r["doc_type"] == "patent"), 3), "share_of_centrality": round(pr, 3),
                             "citations_received": sum(fwd.values()), "self_citation_share": round(self_cites / max(sum(fwd.values()), 1), 3), "by_year": dict(sorted(years.items())),
                             "by_cpc": cpc, "most_cited": [{"number": rows[i]["number"], "title": rows[i]["title"], "year": rows[i]["year"], "cited_by": fwd[i]} for i in top]})
