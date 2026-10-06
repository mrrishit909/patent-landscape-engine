"""Integration, end-to-end and security tests against a real Postgres."""
import psycopg
import pytest

from core import db, jobs, scenario

from .conftest import bearer

ATTORNEY, ANALYST, VIEWER, OTHER = bearer("ipteam", "attorney"), bearer("ipteam", "analyst"), bearer("ipteam", "viewer"), bearer("other", "attorney")


def test_nothing_runs_before_the_corpus(client):
    assert client.post("/v1/search/prior-art", headers=ANALYST, json={"title": "x" * 5, "claim": "An apparatus comprising: a cold plate; and a busbar."}).json()["code"] == "no_corpus"
    assert client.post("/v1/corpus:load", headers=ANALYST, json={}).status_code == 403


@pytest.fixture(scope="module")
def demo(client):
    results, _ = scenario.run(client, drain=jobs.drain)
    return results


def one(sql, params=(), tenant=None):
    with db.tx(tenant) as c:
        return c.execute(sql, params).fetchone()


def test_demo_journey(demo):
    load = demo["load"]["result"]
    assert load["patents"] == 4000 and load["papers"] == 600 and one("SELECT count(*) AS n FROM citation")["n"] == load["citations"] and one("SELECT count(*) AS n FROM claim_element")["n"] == load["claim_elements"]
    s = demo["search"]
    t = s["simulation_truth"]
    assert s["elements"][0] == "Na-ion battery cells" and len(s["elements"]) == 4 and len(s["results"]) == 10
    assert t["documents_disclosing_all"] == 0 and t["in_white_space"] and t["by_method"]["element_rerank"]["ndcg10"] > t["by_method"]["bm25"]["ndcg10"]
    assert s["closest_combination"]["covered"] == 4 and one("SELECT count(*) AS n FROM evidence_match")["n"] == 40
    assert demo["bad"]["code"] == "too_few_elements"
    assert demo["chart"]["disclosed"] == s["results"][0]["elements_disclosed"] and demo["graph"]["number"] == s["results"][0]["number"]
    assert len(demo["export"]["cells"]) == 40
    land = demo["land"]
    assert land["simulation_truth"]["top_pairs_in_gap"] == 4 and len(land["clusters"]) == 12 and sum(c["patents"] for c in land["clusters"]) == 4000
    assert demo["mine"]["patents"] > 0 and demo["rival"]["most_cited"]
    assert demo["self"]["code"] == "four_eyes" and one("SELECT signed_off_by FROM search_session")["signed_off_by"] is not None
    assert demo["audit"]["chain_valid"] and {"corpus.loaded", "search.run", "landscape.run", "search.signed_off"} <= {e["action"] for e in demo["audit"]["events"]}


def test_validation_export_and_replay(client, demo):
    sid = demo["search"]["session_id"]
    csv = client.post("/v1/claim-charts/export", headers=VIEWER, json={"session_id": sid, "format": "csv"})
    assert csv.headers["content-type"].startswith("text/csv") and csv.text.count("\n") == 41
    assert client.post("/v1/claims/compare", headers=ANALYST, json={"claim": "An apparatus comprising: a cold plate; and a busbar.", "number": "US0"}).status_code == 404
    assert client.get("/v1/assignees/Nobody Inc/portfolio", headers=VIEWER).status_code == 404
    assert client.post("/v1/landscapes", headers=VIEWER, json={}).status_code == 403
    h = {**ANALYST, "Idempotency-Key": "search-replay"}
    body = {"title": "Cold plate pack", "claim": "A pack comprising: a cold plate; a busbar; and a vent valve."}
    a, b = client.post("/v1/search/prior-art", headers=h, json=body), client.post("/v1/search/prior-art", headers=h, json=body)
    assert a.json() == b.json() and b.headers.get("Idempotent-Replay") == "true"
    assert client.post(f"/v1/search-sessions/{sid}/sign-off", headers=ATTORNEY, json={"note": "again"}).json()["code"] == "already_signed_off"


def test_tenant_isolation_and_append_only_audit(client, demo):
    sid, num = demo["search"]["session_id"], demo["search"]["results"][0]["number"]
    assert client.post("/v1/claim-charts/export", headers=OTHER, json={"session_id": sid, "format": "json"}).status_code == 404
    assert client.get(f"/v1/patents/{num}/graph", headers=OTHER).json()["code"] == "no_corpus"
    with db.tx() as c:
        other = c.execute("SELECT DISTINCT tenant_id FROM api_tokens WHERE actor_name LIKE '%%Brightline%%'").fetchone()["tenant_id"]
    assert one("SELECT count(*) AS n FROM patent", tenant=other)["n"] == 0 and one("SELECT count(*) AS n FROM search_session", tenant=other)["n"] == 0
    with pytest.raises(psycopg.errors.RaiseException), db.tx() as c:
        c.execute("UPDATE audit_events SET action = 'edited'")
