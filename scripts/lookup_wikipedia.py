"""Copy English Wikipedia URLs from data/authors.csv into Author.wikipedia_url.

scripts/lookup_viaf.py writes the wikipedia_url column: the English article
of each author's Wikidata item, or else the link in their VIAF cluster. This
script makes no requests; it matches DB authors to CSV rows the way
update_viaf_ids does (name, then birth year among namesakes) and writes the
URLs. A blank CSV URL never clears one in the DB.

(It used to fetch each VIAF cluster to read its Wikipedia link, cached in
data/.wikipedia_cache.json, which is no longer used.)

Usage:
    python scripts/lookup_wikipedia.py               # write the URLs
    python scripts/lookup_wikipedia.py --dry-run     # report what would change
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

# ── Django setup ───────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402
django.setup()

from django.db import transaction  # noqa: E402

from core.management.commands.update_viaf_ids import _author_name, csv_row_for  # noqa: E402
from core.models import Author  # noqa: E402

AUTHORS_CSV = REPO_ROOT / "data" / "authors.csv"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Report what would change without writing to the DB.")
    args = parser.parse_args(argv)

    if not AUTHORS_CSV.exists():
        print(f"Not found: {AUTHORS_CSV}", file=sys.stderr)
        return 1
    rows_by_name: dict[str, list[dict]] = defaultdict(list)
    with AUTHORS_CSV.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if "wikipedia_url" not in (reader.fieldnames or []):
            print(f"{AUTHORS_CSV} has no wikipedia_url column; run scripts/lookup_viaf.py first", file=sys.stderr)
            return 1
        for row in reader:
            rows_by_name[_author_name(row)].append(row)

    changed: list[Author] = []
    missing = 0
    for author in Author.objects.all():
        row = csv_row_for(author, rows_by_name.get(author.name, []))
        url = (row.get("wikipedia_url") or "").strip() if row else ""
        if not url:
            missing += not author.wikipedia_url
            continue
        if url != author.wikipedia_url:
            author.wikipedia_url = url
            changed.append(author)

    print(f"{len(changed)} authors to update; {missing} without a Wikipedia URL in the DB or the CSV")
    for author in changed[:10]:
        print(f"  {author.name} → {author.wikipedia_url}")
    if len(changed) > 10:
        print(f"  … and {len(changed) - 10} more")
    if args.dry_run:
        print("(dry run — no changes written)")
        return 0
    with transaction.atomic():
        Author.objects.bulk_update(changed, ["wikipedia_url"], batch_size=500)
    print(f"Updated {len(changed)} authors. "
          f"Total with a Wikipedia URL: {Author.objects.exclude(wikipedia_url='').count()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
