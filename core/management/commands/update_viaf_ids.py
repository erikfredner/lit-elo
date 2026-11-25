"""Management command: update viaf_id on existing Author records from data/authors.csv.

By default only fills authors whose viaf_id is blank; --overwrite also replaces
IDs that differ from the CSV's (the CSV is the output of scripts/lookup_viaf.py,
which checks each cluster against the author's MLAIB heading). A blank CSV ID
never clears one in the DB.

DB authors are matched on name (first + last). The CSV has namesakes, so a name
shared by several rows is matched on birth year too, and failing that goes to
the row with the most MLAIB records (the import keeps the most-studied
namesake under a name).

Usage:
    python manage.py update_viaf_ids
    python manage.py update_viaf_ids --overwrite --dry-run
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from core.models import Author

_DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def _author_name(row: dict) -> str:
    first = (row.get("first_name") or "").strip()
    last = (row.get("last_name") or "").strip()
    if first and last:
        return f"{first} {last}"
    return last or first


def csv_row_for(author: Author, rows: list[dict]) -> dict | None:
    """The CSV row for a DB author among the rows that share its name."""
    if not rows:
        return None
    birth = str(author.birth_year or "")
    same_birth = [r for r in rows if (r.get("birth") or "").strip() == birth]
    return max(same_birth or rows, key=lambda r: int(r.get("mlaib_record_count") or 0))


class Command(BaseCommand):
    help = "Update viaf_id on existing Author records from data/authors.csv."

    def add_arguments(self, parser):
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Report what would be updated without writing to the database.",
        )
        parser.add_argument(
            "--overwrite",
            action="store_true",
            help="Also replace viaf_ids that differ from the CSV's (blank CSV IDs never clear one).",
        )

    def handle(self, *args, **options):
        dry_run: bool = options["dry_run"]
        overwrite: bool = options["overwrite"]
        authors_csv = _DATA_DIR / "authors.csv"

        if not authors_csv.exists():
            raise CommandError(f"File not found: {authors_csv}")

        rows_by_name: dict[str, list[dict]] = defaultdict(list)
        with authors_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows_by_name[_author_name(row)].append(row)
        with_id = sum(1 for rows in rows_by_name.values() for r in rows if (r.get("viaf_id") or "").strip())
        self.stdout.write(f"CSV: {with_id} authors with a VIAF ID.")

        filled: list[Author] = []
        differing: list[tuple[Author, str]] = []  # (author, CSV viaf_id)
        for author in Author.objects.all():
            row = csv_row_for(author, rows_by_name.get(author.name, []))
            viaf_id = (row.get("viaf_id") or "").strip() if row else ""
            if not viaf_id or viaf_id == author.viaf_id:
                continue
            if author.viaf_id:
                differing.append((author, viaf_id))
            else:
                author.viaf_id = viaf_id
                filled.append(author)

        self.stdout.write(f"Blank IDs to fill: {len(filled)}")
        for a in filled[:20]:
            self.stdout.write(f"  {a.name} → {a.viaf_id}")
        if len(filled) > 20:
            self.stdout.write(f"  … and {len(filled) - 20} more")
        self.stdout.write(f"Differing IDs {'to replace' if overwrite else '(left alone without --overwrite)'}: "
                          f"{len(differing)}")
        for author, viaf_id in differing:
            self.stdout.write(f"  {author.name}: {author.viaf_id} → {viaf_id}")

        if dry_run:
            self.stdout.write("(dry run — no changes written)")
            return

        to_update = filled
        if overwrite:
            for author, viaf_id in differing:
                author.viaf_id = viaf_id
            to_update = filled + [a for a, _ in differing]
        if to_update:
            with transaction.atomic():
                Author.objects.bulk_update(to_update, ["viaf_id"], batch_size=500)
            self.stdout.write(self.style.SUCCESS(f"Updated {len(to_update)} authors."))
        else:
            self.stdout.write("Nothing to update.")
