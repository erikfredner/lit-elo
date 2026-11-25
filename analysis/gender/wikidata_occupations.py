"""Fetch each ranked author's Wikidata occupations (P106), for the form analysis.

Reads the authors in data/analysis/gender/authors.csv (from build_dataset.py),
finds their Wikidata items through data/authors.csv (matched on MLAIB heading),
and writes data/analysis/gender/wikidata_occupations.csv: heading, wikidata_id,
occupation (English label; one row per occupation). Uses scripts/wikidata.py's
SPARQL client, 200 items per query (Wikidata has no quota). Independent of
Django.

Usage:
    uv run python analysis/gender/wikidata_occupations.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from wikidata import _qid, _values, sparql  # noqa: E402

OUT = REPO_ROOT / "data" / "analysis" / "gender"
BATCH = 200


def main() -> None:
    with open(OUT / "authors.csv") as f:
        ranked = {row["heading"] for row in csv.DictReader(f)}
    with open(REPO_ROOT / "data" / "authors.csv") as f:
        qids = {row["heading"]: row["wikidata_id"] for row in csv.DictReader(f)
                if row["heading"] in ranked and row["wikidata_id"]}
    by_qid = {}
    for heading, q in qids.items():
        by_qid.setdefault(q, []).append(heading)
    items = sorted(by_qid)
    rows = []
    for i in range(0, len(items), BATCH):
        for r in sparql(f"""SELECT ?item ?label WHERE {{
  VALUES ?item {{ {_values(items[i:i + BATCH])} }}
  ?item wdt:P106 ?occ . ?occ rdfs:label ?label . FILTER(lang(?label) = "en")
}}"""):
            rows += [(h, _qid(r["item"]), r["label"]) for h in by_qid[_qid(r["item"])]]
        print(f"  {min(i + BATCH, len(items))}/{len(items)} items", flush=True)
    with open(OUT / "wikidata_occupations.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["heading", "wikidata_id", "occupation"])
        out.writerows(sorted(set(rows)))
    print(f"{len(qids)} of {len(ranked)} authors have a Wikidata item; "
          f"{len({r[0] for r in rows})} have occupations ({len(rows)} rows) → {OUT}")


if __name__ == "__main__":
    main()
