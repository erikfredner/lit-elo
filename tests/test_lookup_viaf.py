"""Tests for scripts/lookup_viaf.py, scripts/wikidata.py and the ISNI extraction in build_author_work_mapping.py (no network)."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_author_work_mapping as build  # noqa: E402
import lookup_viaf as L  # noqa: E402
import wikidata as W  # noqa: E402


def record(viaf_id="1", headings=("Faulkner, William, 1897-1962",), birth="1897-09-25", death="1962-07-06", **kw):
    return {"viaf_id": viaf_id, "headings": list(headings), "birth": birth, "death": death, "date_type": "lived", **kw}


# ── Identifiers and records ───────────────────────────────────────────────────

def test_parse_identifiers_separates_viaf_ids():
    assert L.parse_identifiers("0000000121287491 | VIAFID:41027358") == (["0000000121287491"], ["41027358"])
    assert L.parse_identifiers("") == ([], [])


@pytest.mark.parametrize("value, year", [("1897-09-25", 1897), ("1897", 1897), ("-0384", -384), ("0", None), ("", None)])
def test_record_year(value, year):
    assert L._record_year(value) == year


def test_extract_record_from_namespaced_cluster():
    cluster = L._cluster({"ns2:VIAFCluster": {
        "ns2:viafID": "39376770",
        "ns2:nameType": "Personal",
        "ns2:fixed": {"ns2:gender": "b"},
        "ns2:birthDate": "1897-09-25",
        "ns2:mainHeadings": {"ns2:data": [
            {"ns2:text": "Faulkner, William", "ns2:sources": {"ns2:s": "BNF"}},
            {"ns2:text": "Faulkner, William, 1897-1962", "ns2:sources": {"ns2:s": ["LC", "DNB"]}},
        ]},
        "ns2:occupation": {"ns2:data": {"ns2:text": "novelists", "ns2:sources": {"ns2:s": "LC"}}},
        "ns2:sources": {"ns2:source": [{"content": "LC|n  79003304"}, {"content": "WKP|Q38392"}]},
        "ns2:xLinks": {"ns2:xLink": {"type": "Wikipedia", "content": "https://en.wikipedia.org/wiki/William_Faulkner"}},
    }})
    rec = L.extract_record(cluster)
    assert rec["viaf_id"] == "39376770"
    assert rec["gender"] == "male"
    assert rec["headings"][0] == "Faulkner, William, 1897-1962"  # most sources first
    assert rec["occupations"] == [["novelists", ["LC"]]]
    assert rec["wikidata_id"] == "Q38392"
    assert rec["wikipedia_url"] == "https://en.wikipedia.org/wiki/William_Faulkner"
    assert rec["sources"] == ["LC", "WKP"]


def test_summarize_normalizes_codes_and_prefers_lc_terms():
    rec = record(
        gender="female",
        nationality=[["US", ["LC", "DNB"]], ["usa", ["SIMACOB"]], ["GB", ["DNB"]], ["États-Unis", ["B2Q"]]],
        language=[["eng", ["LC"]], ["deu", ["DNB"]], ["ger", ["BNF"]]],
        occupations=[["Novelists.", ["LC"]], ["novelist", ["JPG"]], ["romanciers", ["B2Q"]]],
        fields_of_activity=[["literature", ["JPG"]], ["literatura", ["NUKAT"]]],
    )
    assert L.summarize(rec) == {
        "viaf_gender": "female",
        "nationality": "US; GB",
        "language": "ger; eng",
        "occupations": "novelists",  # LC's term; ULAN's singular only without LC
        "fields_of_activity": "literature",
    }


# ── Checking clusters against headings ────────────────────────────────────────

def test_check_cluster_ok():
    assert L.check_cluster("Faulkner, William(1897-1962)", record()) == "ok"


def test_check_cluster_dates_for_a_namesake():
    # the MLAIB's ISNI for Joel Barlow belongs to Benjamin Banneker's cluster
    banneker = record(headings=["Banneker, Benjamin, 1731-1806"], birth="1731-11-09", death="1806-10-19")
    assert L.check_cluster("Barlow, Joel(1754-1812)", banneker) == "dates"


def test_check_cluster_name_for_a_relative_sharing_a_death_year():
    bronson = record(headings=["Alcott, Amos Bronson, 1799-1888"], birth="1799-11-29", death="1888-03-04")
    assert L.check_cluster("Alcott, Louisa May(1832-1888)", bronson) == "name"


def test_check_cluster_ignores_unknown_and_bc_dates():
    assert L.check_cluster("Kingston, Maxine Hong(1940- )", record(headings=["Kingston, Maxine Hong"], birth="1940", death="0")) == "ok"
    ovid = record(headings=["Ovid, 43 B.C.-17 or 18 A.D."], birth="-0043", death="0017")
    assert L.check_cluster("Ovid(43 B.C.-17 A.D.)", ovid) == "ok"


# ── HTTP: SRU batches and merged clusters ─────────────────────────────────────

def test_fetch_records_follows_abandoned_cluster_redirects(monkeypatch):
    def cluster(viaf_id):
        return {"ns1:VIAFCluster": {"ns1:viafID": viaf_id, "ns1:mainHeadings": {"ns1:data": {"ns1:text": f"Name {viaf_id}"}}}}

    def fake_get_json(url):
        if url.startswith(L.VIAF_SEARCH):
            return {"searchRetrieveResponse": {"records": {"record": {"recordData": {
                "ns2:VIAFCluster": cluster("111")["ns1:VIAFCluster"]}}}}}
        if url.endswith("/222"):
            return {"ns0:abandoned_viaf_record": {"ns0:redirect": {"ns1:viafID": 222, "ns0:directto": 333}}}
        if url.endswith("/333"):
            return cluster("333")
        return None  # 404: a deleted cluster

    monkeypatch.setattr(L, "_get_json", fake_get_json)
    got = L.fetch_records(["111", "222", "444"])
    assert got["111"]["viaf_id"] == "111"
    assert got["222"]["viaf_id"] == "333"
    assert got["444"] == {"missing": True}


# ── Rejecting and retrying matches ────────────────────────────────────────────

ROW = {"heading": "Alcott, Louisa May(1832-1888)", "isni": "0000000121354848", "mlaib_record_count": "500"}
BRONSON = record("22289181", headings=["Alcott, Amos Bronson, 1799-1888"], birth="1799-11-29", death="1888-03-04")
LOUISA = record("29528997", headings=["Alcott, Louisa May, 1832-1888."], birth="1832-11-29", death="1888-03-06")


def test_reject_conflicts_policy():
    rows = [
        ROW,
        {"heading": "Barlow, Joel(1754-1812)"},
        {"heading": "Twain, Mark(1835-1910)"},
    ]
    cache = {
        ROW["heading"]: {"viaf_id": "22289181", "method": "isni", "term": ""},
        "Barlow, Joel(1754-1812)": {"viaf_id": "9", "method": "autosuggest", "term": "Joel Barlow"},
        "Twain, Mark(1835-1910)": {"viaf_id": "8", "method": "legacy", "term": ""},
    }
    records = {
        "22289181": BRONSON,
        "9": record("9", headings=["Banneker, Benjamin, 1731-1806"], birth="1731", death="1806"),
        "8": record("8", headings=["Clemens, Samuel Langhorne, 1835-1910"], birth="1835", death="1910"),
    }
    marked = L._reject_conflicts(rows, cache, records)
    assert marked == [ROW["heading"], "Barlow, Joel(1754-1812)"]
    # the ISNI match stays as a fallback; the autosuggest one is dropped
    assert cache[ROW["heading"]] == {"viaf_id": "22289181", "method": "isni", "term": "", "retry": True, "rejected": ["22289181"]}
    assert cache["Barlow, Joel(1754-1812)"]["viaf_id"] == ""
    # a legacy match whose only problem is the name (a pseudonym) is left alone
    assert "retry" not in cache["Twain, Mark(1835-1910)"]


@pytest.fixture
def no_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(L, "CACHE_FILE", tmp_path / "cache.json")
    monkeypatch.setattr(L, "RECORDS_FILE", tmp_path / "records.json")


def test_rejected_isni_match_is_replaced_by_autosuggest(monkeypatch, no_disk):
    monkeypatch.setattr(L, "viaf_from_isni", lambda isni: pytest.fail("the rejected ISNI is not looked up again"))
    monkeypatch.setattr(L, "viaf_autosuggest", lambda q: [
        {"nametype": "personal", "viafid": "22289181", "term": "Alcott, Amos Bronson, 1799-1888"},
        {"nametype": "personal", "viafid": "29528997", "term": "Alcott, Louisa May, 1832-1888"},
    ])
    monkeypatch.setattr(L, "fetch_records", lambda ids: {i: LOUISA for i in ids})
    cache = {ROW["heading"]: {"viaf_id": "22289181", "method": "isni", "term": ""}}
    L.query_viaf([ROW], cache, {"22289181": BRONSON})
    entry = cache[ROW["heading"]]
    assert (entry["viaf_id"], entry["method"], entry["rejected"]) == ("29528997", "autosuggest", ["22289181"])


def test_rejected_isni_match_is_kept_without_a_better_one(monkeypatch, no_disk):
    monkeypatch.setattr(L, "viaf_autosuggest", lambda q: [])
    cache = {ROW["heading"]: {"viaf_id": "22289181", "method": "isni", "term": ""}}
    L.query_viaf([ROW], cache, {"22289181": BRONSON})
    entry = cache[ROW["heading"]]
    assert (entry["viaf_id"], entry["method"], entry.get("kept"), "retry" in entry) == ("22289181", "isni", True, False)
    L.query_viaf([ROW], cache, {"22289181": BRONSON})  # and is not retried on later runs
    assert cache[ROW["heading"]].get("kept")


def test_seed_replaces_only_legacy_entries(tmp_path):
    table = tmp_path / "table.csv"
    table.write_text(
        "subjectAuthor,viaf_id,viaf_method,viaf_term\n"
        "A(1900-1950),1,isni,\nB(1900-1950),2,autosuggest,B 1900-1950\nC(1900-1950),3,isni,\nD,,,\n",
        encoding="utf-8",
    )
    cache = {"A(1900-1950)": {"viaf_id": "9", "method": "legacy", "term": ""},
             "B(1900-1950)": {"viaf_id": "8", "method": "isni", "term": ""}}
    assert L.seed_cache(cache, table, {"A(1900-1950)", "B(1900-1950)", "D"}) == 1
    assert cache["A(1900-1950)"]["viaf_id"] == "1"
    assert cache["B(1900-1950)"]["viaf_id"] == "8"
    assert "C(1900-1950)" not in cache and "D" not in cache


# ── ISNIs from the MLAIB XML ──────────────────────────────────────────────────

def test_isnis_after_reads_the_element_following_the_author():
    co = build.CO_NS
    bc = ET.fromstring(
        f'<bc xmlns:co="{co}"><co:subjectAuthor>A</co:subjectAuthor>'
        f'<co:subjectAuthor>B</co:subjectAuthor><co:isni>ISNI-0000 0001 2100 040x;VIAFID:41027358</co:isni>'
        f'<co:subjectAuthor>C</co:subjectAuthor><co:isni>000000008386804</co:isni></bc>'
    )
    a, b, c = bc.findall(f"{{{co}}}subjectAuthor")
    assert build._isnis_after(bc, a) == []  # B's ISNI is not A's
    assert build._isnis_after(bc, b) == ["000000012100040X", "VIAFID:41027358"]
    assert build._isnis_after(bc, c) == []  # a 15-digit typo is dropped


# ── Fallback queries ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("heading, short, dated", [
    ("Wilson, Mrs. Harriet E.(1808-ca. 1870)", "Harriet Wilson", "Wilson, Harriet E., 1808-1870"),
    ("Blume, Judy Kitchens(1938- )", "Judy Blume", "Blume, Judy Kitchens, 1938-"),
    ("Hamilton, Dr. Alexander(1712-1756)", "", "Hamilton, Alexander, 1712-1756"),  # short = the honorific-free query
    ("James, Henry, Jr.(1843-1916)", "", "James, Henry, Jr., 1843-1916"),
    ("Aesop(fl. 570 B.C.)", "", ""),
    ("Pindar(522-422 B.C.)", "", ""),
])
def test_fallback_queries(heading, short, dated):
    assert L.short_query(heading) == short
    assert L.dated_query(heading) == dated


def test_honorifics_are_not_name_tokens():
    assert L._viaf_query("Mrs. Harriet E. Wilson") == "Harriet E. Wilson"
    assert L.acceptable("Mrs. Harriet E. Wilson", "1808", "1870", (), "Harriet Wilson")  # undated, same name
    assert not L.acceptable("Humphry Davy", "1778", "1829", (), "Sir Humphry Davy Rolleston")


def test_find_viaf_id_falls_back_to_later_queries(monkeypatch):
    seen = []

    def fake(query):
        seen.append(query)
        return [{"nametype": "personal", "viafid": "4993717", "term": "Hamilton, Alexander, 1712-1756"}] if "1712" in query else [
            {"nametype": "personal", "viafid": "66496514", "term": "Alexander Hamilton, 1757-1804"}]

    monkeypatch.setattr(L, "viaf_autosuggest", fake)
    heading = "Hamilton, Dr. Alexander(1712-1756)"
    fallbacks = (L.short_query(heading), L.dated_query(heading))
    assert L.find_viaf_id(*L.parse_heading(heading), fallbacks=fallbacks) == ("4993717", "Hamilton, Alexander, 1712-1756")
    assert seen == ["Alexander Hamilton", "Hamilton, Alexander, 1712-1756"]  # the empty short query is skipped


# ── Wikidata ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("viaf, wikidata, expected", [
    ("male", ["male"], ("male", False)),
    ("unknown", ["female"], ("female", False)),  # VIAF has none: Wikidata's
    ("", ["female"], ("female", False)),
    ("male", ["trans woman"], ("male", True)),  # a disagreement stays VIAF's, for review
    ("female", ["female", "transgender"], ("female", True)),
    ("female", [], ("female", False)),
    ("unknown", [], ("unknown", False)),
])
def test_resolve_gender(viaf, wikidata, expected):
    assert L.resolve_gender(viaf, wikidata) == expected


def test_fetch_items_parses_rows_and_follows_redirects(monkeypatch):
    def fake_sparql(query):
        if "owl:sameAs" in query:
            return [{"item": W.ENTITY + "Q2", "target": W.ENTITY + "Q3"}]
        if "rdfs:label" in query:
            return [{"item": W.ENTITY + "Q189125", "label": "transgender"}]
        rows = []
        if "wd:Q1 " in query or "wd:Q1 }" in query:
            rows += [
                {"item": W.ENTITY + "Q1", "gender": W.ENTITY + "Q6581072", "birth": "1949-09-01T00:00:00Z",
                 "article": "https://en.wikipedia.org/wiki/Leslie_Feinberg", "viaf": "52773341"},
                {"item": W.ENTITY + "Q1", "gender": W.ENTITY + "Q189125", "birth": "1949-09-01T00:00:00Z",
                 "death": "2014-11-15T00:00:00Z", "viaf": "52773341"},
            ]
        if "wd:Q2" in query:
            rows.append({"item": W.ENTITY + "Q2"})  # a redirect: no statements
        if "wd:Q3" in query:
            rows.append({"item": W.ENTITY + "Q3", "birth": "-0043-03-20T00:00:00Z"})
        if "wd:Q4" in query:
            rows.append({"item": W.ENTITY + "Q4"})
        return rows

    monkeypatch.setattr(W, "sparql", fake_sparql)
    items = W.fetch_items(["Q1", "Q2", "Q4"])
    assert items["Q1"]["gender"] == ["female", "transgender"]
    assert (items["Q1"]["birth"], items["Q1"]["death"]) == (1949, 2014)
    assert items["Q1"]["wikipedia_url"] == "https://en.wikipedia.org/wiki/Leslie_Feinberg"
    assert items["Q1"]["viaf_ids"] == ["52773341"]
    assert (items["Q2"]["qid"], items["Q2"]["birth"]) == ("Q3", -43)
    assert items["Q4"]["missing"]


def test_item_for_prefers_viafs_link_then_p214_then_search():
    wd = {"items": {"Q1": {"qid": "Q1"}, "Q2": {"qid": "Q2"}, "Q3": {"qid": "Q3"}, "Q9": {"missing": True}},
          "by_viaf": {"20": "Q2"}, "search": {"H": "Q3"}}
    assert L.item_for("H", {"viaf_id": "10", "wikidata_id": "Q1"}, wd)["qid"] == "Q1"
    assert L.item_for("H", {"viaf_id": "20", "wikidata_id": "Q9"}, wd)["qid"] == "Q2"
    assert L.item_for("H", {"viaf_id": "30"}, wd)["qid"] == "Q3"
    assert L.item_for("H", {"viaf_id": "30"}, wd, search=False) == {}


THOMPSON = "Thompson, Hunter S.(1939-2005)"


def thompson_world(monkeypatch, item_viaf_ids):
    """a thin cluster no Wikidata item links to, and the item a name search finds"""
    monkeypatch.setattr(W, "items_by_viaf", lambda ids: {v: "" for v in ids})
    monkeypatch.setattr(W, "search", lambda name: ["Q100", "Q219780"])
    monkeypatch.setattr(W, "fetch_items", lambda qids: {
        "Q100": {"qid": "Q100", "gender": ["male"], "birth": 1975, "death": None, "viaf_ids": []},  # a namesake
        "Q219780": {"qid": "Q219780", "gender": ["male"], "birth": 1937, "death": 2005,
                    "wikipedia_url": "https://en.wikipedia.org/wiki/Hunter_S._Thompson", "viaf_ids": item_viaf_ids},
    })
    rich = record("41845616", headings=["Thompson, Hunter S."], birth="1937-07-18", death="2005-02-20",
                  sources=["LC", "DNB", "WKP"], wikidata_id="Q219780")
    monkeypatch.setattr(L, "fetch_records", lambda ids: {i: rich for i in ids})
    thin = record("99813027", headings=["Thompson, Hunter S., 1959-2005"], birth="1959", death="2005",
                  sources=["ISNI", "PTBNP"], gender="unknown")
    cache = {THOMPSON: {"viaf_id": "99813027", "method": "isni", "term": ""}}
    return cache, {"99813027": thin}


def test_query_wikidata_finds_the_item_and_moves_a_thin_cluster(monkeypatch):
    cache, records = thompson_world(monkeypatch, ["41845616"])
    wd = {}
    L.query_wikidata([{"heading": THOMPSON}], cache, records, wd)
    assert wd["search"] == {THOMPSON: "Q219780"}  # the namesake born 1975 shares no year
    assert cache[THOMPSON] == {"viaf_id": "41845616", "method": "wikidata", "term": "", "rejected": ["99813027"]}


def test_query_wikidata_keeps_the_cluster_but_uses_the_item(monkeypatch, no_disk, tmp_path):
    cache, records = thompson_world(monkeypatch, [])  # the item lists no other cluster
    wd = {}
    L.query_wikidata([{"heading": THOMPSON}], cache, records, wd)
    assert cache[THOMPSON]["viaf_id"] == "99813027"
    monkeypatch.setattr(L, "AUTHORS_CSV", tmp_path / "authors.csv")
    monkeypatch.setattr(L, "REVIEW_CSV", tmp_path / "review.csv")
    row = {"heading": THOMPSON, "mlaib_record_count": "137"}
    L.write_outputs([row], cache, records, wd, ["heading", "mlaib_record_count", *L.OUTPUT_FIELDS])
    assert (row["gender"], row["viaf_gender"], row["wikidata_id"]) == ("male", "unknown", "Q219780")
    assert row["wikipedia_url"] == "https://en.wikipedia.org/wiki/Hunter_S._Thompson"
