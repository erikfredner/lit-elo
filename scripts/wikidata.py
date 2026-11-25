"""Wikidata lookups for VIAF-linked authors: gender, English Wikipedia article, dates.

Used by lookup_viaf.py, which takes each cluster's Wikidata item from VIAF (its
WKP source) and asks Wikidata for the rest through the SPARQL endpoint, BATCH
items per query. Clusters VIAF does not link to Wikidata are matched through
the items' VIAF IDs (P214), and failing that by searching item names
(search()). Wikidata has no daily quota like VIAF's; requests are paced at one
per DELAY seconds.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date

SPARQL = "https://query.wikidata.org/sparql"
API = "https://www.wikidata.org/w/api.php"
# Wikimedia asks clients to identify themselves; this names the kind of client only
USER_AGENT = "author-metadata-script/0.1 (python-urllib)"
BATCH = 200
DELAY = 1.0
TIMEOUT = 120
MAX_RETRIES = 3
ENTITY = "http://www.wikidata.org/entity/"

# P21 values, by item; any other value is recorded by its English label
GENDERS = {
    "Q6581097": "male",
    "Q6581072": "female",
    "Q1052281": "trans woman",
    "Q2449503": "trans man",
    "Q48270": "non-binary",
    "Q1097630": "intersex",
}


class WikidataError(Exception):
    """a SPARQL query failed even after retries"""


_last_request = 0.0


def _json(url, data=None):
    """GET (or POST data to) a Wikidata URL as JSON, at most one request per DELAY seconds"""
    global _last_request
    error = None
    for attempt in range(1, MAX_RETRIES + 1):
        wait = DELAY - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, data=data, headers={
            "Accept": "application/sparql-results+json, application/json", "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            error = exc
            if exc.code == 429 and str(exc.headers.get("Retry-After", "")).isdigit():
                time.sleep(int(exc.headers["Retry-After"]))
        except (OSError, json.JSONDecodeError) as exc:
            error = exc
        finally:
            _last_request = time.monotonic()
        if attempt < MAX_RETRIES:
            time.sleep(2 ** attempt)
    raise WikidataError(f"{url}: {error}")


def sparql(query):
    """the result bindings of a SPARQL query, as dicts of plain values"""
    data = _json(SPARQL, urllib.parse.urlencode({"query": query, "format": "json"}).encode())
    try:
        return [{k: v["value"] for k, v in b.items()} for b in data["results"]["bindings"]]
    except (KeyError, TypeError) as exc:
        raise WikidataError(f"unexpected SPARQL response: {exc}") from exc


def search(name, limit=10):
    """QIDs of the items whose English label or alias matches a name, best first"""
    params = {"action": "wbsearchentities", "search": name, "language": "en", "type": "item",
              "limit": limit, "format": "json"}
    return [r["id"] for r in (_json(f"{API}?{urllib.parse.urlencode(params)}") or {}).get("search", [])]


def _qid(uri):
    return uri.rsplit("/", 1)[-1]


def _year(value):
    """1931 from '1931-02-18T00:00:00Z', -384 from '-0384-…'; None for blank nodes (unknown value)"""
    m = re.match(r"(-?)0*(\d{1,4})-", value or "")
    return (-int(m.group(2)) if m.group(1) else int(m.group(2))) if m else None


def _values(qids):
    return " ".join(f"wd:{q}" for q in qids if re.fullmatch(r"Q\d+", q))


def _fetch_batch(qids):
    """{qid: item} for up to BATCH items, without following redirects"""
    rows = sparql(f"""SELECT ?item ?gender ?article ?birth ?death ?viaf WHERE {{
  VALUES ?item {{ {_values(qids)} }}
  OPTIONAL {{ ?item wdt:P21 ?gender . }}
  OPTIONAL {{ ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . }}
  OPTIONAL {{ ?item wdt:P569 ?birth . }}
  OPTIONAL {{ ?item wdt:P570 ?death . }}
  OPTIONAL {{ ?item wdt:P214 ?viaf . }}
}}""")
    items = {}
    for row in rows:
        item = items.setdefault(_qid(row["item"]), {"gender": [], "wikipedia_url": "", "birth": None,
                                                     "death": None, "viaf_ids": [], "found": False})
        if row.get("gender", "").startswith(ENTITY) and _qid(row["gender"]) not in item["gender"]:
            item["gender"].append(_qid(row["gender"]))
        item["wikipedia_url"] = item["wikipedia_url"] or row.get("article", "")
        for key in ("birth", "death"):
            if (y := _year(row.get(key))) is not None and (item[key] is None or y < item[key]):
                item[key] = y
        if row.get("viaf") and row["viaf"] not in item["viaf_ids"]:
            item["viaf_ids"].append(row["viaf"])
        item["found"] = item["found"] or len(row) > 1
    return items


def _labels(qids):
    """English labels for items (gender values outside GENDERS)"""
    if not qids:
        return {}
    rows = sparql(f"""SELECT ?item ?label WHERE {{
  VALUES ?item {{ {_values(qids)} }}
  ?item rdfs:label ?label . FILTER(LANG(?label) = "en")
}}""")
    return {_qid(r["item"]): r["label"] for r in rows}


def _redirects(qids):
    """{old qid: qid it now redirects to} for merged items"""
    if not qids:
        return {}
    rows = sparql(f"""SELECT ?item ?target WHERE {{
  VALUES ?item {{ {_values(qids)} }}
  ?item owl:sameAs ?target .
}}""")
    return {_qid(r["item"]): _qid(r["target"]) for r in rows}


def fetch_items(qids):
    """{requested qid: item} with gender labels, English Wikipedia URL, birth/death years and VIAF IDs

    A merged item is fetched under the item it redirects to, whose QID the
    entry carries; an item with no statements at all (deleted) gets {"missing": True}.
    """
    items = {}
    for start in range(0, len(qids), BATCH):
        items.update(_fetch_batch(qids[start: start + BATCH]))
    empty = [q for q in qids if not items.get(q, {}).get("found")]
    redirects = _redirects(empty)
    targets = [t for t in dict.fromkeys(redirects.values()) if t not in items]
    for start in range(0, len(targets), BATCH):
        items.update(_fetch_batch(targets[start: start + BATCH]))
    labels = _labels(sorted({g for item in items.values() for g in item["gender"] if g not in GENDERS}))
    today = date.today().isoformat()
    out = {}
    for q in qids:
        qid = redirects.get(q, q)
        item = items.get(qid)
        if not item or not item["found"]:
            out[q] = {"missing": True, "fetched": today}
            continue
        out[q] = {
            "qid": qid,
            "gender": [GENDERS.get(g) or labels.get(g, g) for g in item["gender"]],
            "wikipedia_url": item["wikipedia_url"],
            "birth": item["birth"],
            "death": item["death"],
            "viaf_ids": item["viaf_ids"],
            "fetched": today,
        }
    return out


def items_by_viaf(viaf_ids):
    """{viaf_id: qid, or '' if no Wikidata item has that VIAF ID (P214)}"""
    found = {}
    for start in range(0, len(viaf_ids), BATCH):
        batch = viaf_ids[start: start + BATCH]
        values = " ".join(f'"{v}"' for v in batch if v.isdigit())
        for row in sparql(f"SELECT ?item ?viaf WHERE {{ VALUES ?viaf {{ {values} }} ?item wdt:P214 ?viaf . }}"):
            found.setdefault(row["viaf"], _qid(row["item"]))
    return {v: found.get(v, "") for v in viaf_ids}
