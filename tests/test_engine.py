"""Parser, retrievers, evidence and white space on the demo corpus, without a database."""
import numpy as np
import pytest

from pl import engine as E, world as W


@pytest.fixture(scope="module")
def ix():
    C = W.corpus(13)
    return E.Index(C["docs"], C["citations"]), C


def test_parser_splits_elements_and_drops_relations():
    assert E.parse_claim(W.demo_invention()["claim"]) == ["Na-ion battery cells", "dielectric fluid bath", "early venting alarm", "burst membrane in the lid of the tray"]
    assert E.parse_claim("A battery system comprising: a cold plate disposed between adjacent cells; and an aerogel firewall.") == ["cold plate", "aerogel firewall"]
    assert E.parse_claim("A better battery that lasts longer.") == ["better battery"]


def test_phrases_never_cross_a_stop_word_or_sentence():
    p = E.phrases("A study of sodium-ion cell and phase change material. Kalman filter design")
    assert "phase change material" in p and "sodium-ion" in p and not any("sodium-ion phase" in x or "material kalman" in x for x in p)


def test_element_reranking_beats_keywords_on_held_in_inventions(ix):
    index, C = ix
    Q = W.inventions(500, 40, C["docs"])
    def score(method):
        out = []
        for q in Q:
            gains = np.array([W.truth_gain(x, q["concepts"]) for x in C["disclosed"]])
            rk = index.search(q["claim"], method, k=10)["ranked"]
            out.append(gains[rk].sum() / np.sort(gains)[::-1][:10].sum())
        return np.mean(out)
    assert score("element_rerank") > score("bm25") + 0.03


def test_evidence_and_closest_combination_on_the_demo(ix):
    index, C = ix
    inv = W.demo_invention()
    r = index.search(inv["claim"], k=10)
    ev = index.evidence(r["elements"], r["ranked"], 0.30)
    agree = [ev[e][j]["disclosed"] == (c in C["disclosed"][d]) for e, c in enumerate(inv["concepts"]) for j, d in enumerate(r["ranked"])]
    assert np.mean(agree) >= 0.85          # misses are paraphrases with no shared word ('burst membrane' vs 'pressure relief port')
    pair = index.best_pair(r["elements"], r["ranked"], 0.30)
    assert pair["covered"] == 4 and set(inv["concepts"]) <= C["disclosed"][pair["docs"][0]] | C["disclosed"][pair["docs"][1]]
    assert not any(set(inv["concepts"]) <= d for d in C["disclosed"])         # novel: no single document has all four


def test_white_space_names_the_planted_gap(ix):
    index, _ = ix
    top = index.white_space()[:4]
    sodium = ("sodium", "na-ion", "layered oxide")
    assert all(any(s in x["a"] or s in x["b"] for s in sodium) for x in top) and all(x["papers"] > 3 * x["patents"] for x in top)
