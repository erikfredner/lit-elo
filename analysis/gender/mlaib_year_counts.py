"""Count American-literature MLAIB records per subject author and per subject work, by MLAIB year.

Scans data/mlaib_data/<year>/ the way scripts/build_author_work_mapping.py does
(direct <co:subjectAuthor> of an American-literature <co:basicClassification>),
but keeps the year directory, so scholarly attention can be split by era.
Writes, into data/analysis/gender/:

  mlaib_author_years.csv   heading, year, n   (records naming the heading; one per record)
  mlaib_work_years.csv     heading, title_norm, year, n   (one per subject-work mention, as in works.csv)

The sums come within about 10% of the stored mlaib_record_count. MLAIB lists
subject works almost only from about 1980, so the work counts describe recent
scholarship. Independent of Django; takes about 20 seconds on 8 cores.

Usage:
    uv run python analysis/gender/mlaib_year_counts.py
"""

from __future__ import annotations

import csv
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from build_author_work_mapping import _co, _is_american_lit, _normalize_title  # noqa: E402
from normalize_mlaib import parse_work_field  # noqa: E402

SRC = REPO_ROOT / "data" / "mlaib_data"
OUT = REPO_ROOT / "data" / "analysis" / "gender"


def count_chunk(job: tuple[int, list[str]]) -> tuple[Counter, Counter]:
    year, paths = job
    authors, works = Counter(), Counter()
    for path in paths:
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        descriptors = root.find(f".//{_co('descriptors')}")
        if descriptors is None:
            continue
        nat_lits = descriptors.find(_co("nationalLiteratures"))
        if nat_lits is None:
            continue
        headings = set()
        for bc in nat_lits.findall(_co("basicClassification")):
            if not _is_american_lit(bc):
                continue
            el = bc.find(_co("subjectAuthor"))
            if el is None or not (el.text and el.text.strip()):
                continue
            heading = el.text.strip()
            headings.add(heading)
            for wg in bc.findall(_co("workGroup")):
                sw = wg.find(_co("subjectWorks"))
                if sw is None:
                    continue
                for work_el in sw.findall(_co("work")):
                    if work_el.text and work_el.text.strip():
                        try:
                            title = _normalize_title(parse_work_field(work_el.text.strip())["title"])
                        except Exception:
                            continue
                        works[(heading, title, year)] += 1
        for heading in headings:
            authors[(heading, year)] += 1
    return authors, works


def main() -> None:
    jobs = []
    for year_dir in sorted(p for p in SRC.iterdir() if p.is_dir() and p.name.isdigit()):
        files = sorted(str(p) for p in year_dir.rglob("*.xml"))
        jobs += [(int(year_dir.name), files[i:i + 500]) for i in range(0, len(files), 500)]
    authors, works = Counter(), Counter()
    with Pool(os.cpu_count()) as pool:
        for k, (a, w) in enumerate(pool.imap_unordered(count_chunk, jobs), 1):
            authors.update(a)
            works.update(w)
            if k % 500 == 0:
                print(f"  {k:,}/{len(jobs):,} chunks", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "mlaib_author_years.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["heading", "year", "n"])
        out.writerows([h, y, n] for (h, y), n in sorted(authors.items()))
    with open(OUT / "mlaib_work_years.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["heading", "title_norm", "year", "n"])
        out.writerows([h, t, y, n] for (h, t, y), n in sorted(works.items()))
    print(f"{len(authors):,} author-years, {len(works):,} work-years → {OUT}")


if __name__ == "__main__":
    main()
