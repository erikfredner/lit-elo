"""Tests for record parsing and per-record counting in scripts/build_author_work_mapping.py."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_author_work_mapping as build  # noqa: E402

CO = build.CO_NS


def block(literature, authors, works=(), genre="novel"):
    heads = "".join(f"<co:subjectAuthor>{a}</co:subjectAuthor>" for a in authors)
    subject_works = "".join(f"<co:work>{w}</co:work>" for w in works)
    return (
        "<co:basicClassification>"
        f"<co:specificLiteratures><co:literature><co:literature>{literature}</co:literature></co:literature></co:specificLiteratures>"
        f"{heads}<co:workGroup><co:genres><co:genre><co:genre>{genre}</co:genre></co:genre></co:genres>"
        f"<co:subjectWorks>{subject_works}</co:subjectWorks></co:workGroup>"
        "</co:basicClassification>"
    )


def record(*sections, theme=""):
    body = "".join(f"<co:nationalLiteratures>{s}{theme}</co:nationalLiteratures>" for s in sections)
    return ET.fromstring(f'<r xmlns:co="{CO}"><co:descriptors>{body}</co:descriptors></r>')


def tally(*records):
    authors, works = {}, {}
    for r in records:
        build._add_record(build.parse_record(r), authors, works)
    return (
        {e["last_name"]: e["record_count"] for e in authors.values()},
        {e["work_title"]: e["record_count"] for e in works.values()},
    )


def test_an_author_with_several_works_counts_one_record():
    authors, works = tally(record(block("American literature", ["Faulkner, William(1897-1962)"], ["Light in August(1932)", "Sanctuary(1931)"])))
    assert authors == {"Faulkner": 1}
    assert works == {"Light in August": 1, "Sanctuary": 1}


def test_every_national_literature_section_is_read():
    r = record(
        block("English literature", ["Blyton, Enid(1897-1968)"], ["Noddy series"]),
        block("American literature", ["Hemingway, Ernest(1899-1961)"], ["Fiesta(1926)"]),
        block("American literature", ["Faulkner, William(1897-1962)"], ["Sanctuary(1931)"]),
    )
    assert tally(r)[0] == {"Hemingway": 1, "Faulkner": 1}


def test_an_author_in_two_blocks_of_one_record_counts_once_and_merges_genres():
    r = record(
        block("American literature", ["Faulkner, William(1897-1962)"], ["Sanctuary(1931)"], genre="novel"),
        block("American literature", ["Faulkner, William(1897-1962)"], ["Sanctuary(1931)"], genre="film adaptation"),
    )
    (author,) = build.parse_record(r)
    assert author[2] == [("Sanctuary(1931)", "novel;film adaptation")]
    assert tally(r, r) == ({"Faulkner": 2}, {"Sanctuary": 2})


def test_co_authors_share_the_blocks_works():
    r = record(block("American literature", ["Upton, Bertha(1849-1912)", "Upton, Florence Kate(1873-1922)"], ["The Adventures of Two Dutch Dolls(1895)"]))
    assert [(a, [w for w, _ in ws]) for a, _, ws in build.parse_record(r)] == [
        ("Upton, Bertha(1849-1912)", ["The Adventures of Two Dutch Dolls(1895)"]),
        ("Upton, Florence Kate(1873-1922)", ["The Adventures of Two Dutch Dolls(1895)"]),
    ]


def test_authors_named_only_in_themes_are_not_subjects():
    theme = (
        "<co:furtherDescriptionOfTopic><co:literaryThemes><co:theme>"
        "<co:subjectAuthor>Blyton, Enid(1897-1968)</co:subjectAuthor></co:theme></co:literaryThemes></co:furtherDescriptionOfTopic>"
    )
    r = record(block("American literature", ["Upton, Bertha(1849-1912)"]), theme=theme)
    assert [a for a, _, _ in build.parse_record(r)] == ["Upton, Bertha(1849-1912)"]


# ── Keeping authors.csv's IDs, headings and metadata across rescans ────────────

def entry(heading, count, isni=""):
    from normalize_mlaib import parse_author_field

    ap = parse_author_field(heading)
    return {"author_raw": heading, "last_name": ap["last_name"], "first_name": ap["first_name"],
            "birth_year": ap["birth"] or "", "death_year": ap["death"] or "", "isni": isni, "record_count": count}


def read(path):
    import csv

    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_settle_heading_prefers_the_most_frequent_heading():
    from collections import Counter

    e = entry("Kingston, Maxine Hong(1940- )", 3)
    e["headings"] = Counter({"Kingston, Maxine Hong(1940- )": 1, "Kingston, Maxine Hong(1940-2030)": 2})
    build._settle_heading(e)
    assert (e["author_raw"], e["death_year"]) == ("Kingston, Maxine Hong(1940-2030)", 2030)


def test_a_rescan_keeps_ids_headings_and_metadata(tmp_path, capsys):
    import csv

    fields = build.AUTHOR_FIELDS + ["viaf_id", "gender", "wikipedia_url"]
    with (tmp_path / "authors.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerow({"author_id": 7, "first_name": "William", "last_name": "Faulkner", "birth": "1897", "death": "1962",
                    "mlaib_record_count": 100, "heading": "Faulkner, William(1897-1962)", "isni": "",
                    "viaf_id": "123", "gender": "male", "wikipedia_url": "https://en.wikipedia.org/wiki/William_Faulkner"})
        w.writerow({"author_id": 9, "first_name": "Gone", "last_name": "Author", "birth": "1900", "death": "",
                    "mlaib_record_count": 1, "heading": "Author, Gone(1900- )", "isni": "", "viaf_id": "", "gender": "",
                    "wikipedia_url": ""})

    # Faulkner turns up under a variant heading of the same key; Hemingway is new and more studied
    authors = [entry("Faulkner, William Cuthbert(1897-1962)", 150, isni="0000000121440329"), entry("Hemingway, Ernest(1899-1961)", 200)]
    extra, last_id = build.adopt_previous(authors, tmp_path / "authors.csv")
    assert (extra, last_id) == (["viaf_id", "gender", "wikipedia_url"], 9)
    assert "1 authors in authors.csv are not in the scan" in capsys.readouterr().err

    works = [{**entry("Faulkner, William Cuthbert(1897-1962)", 0), "work_title": "Sanctuary", "work_year": "1931", "genres": "novel",
              "record_count": 5},
             {**entry("Hemingway, Ernest(1899-1961)", 0), "work_title": "Fiesta", "work_year": "1926", "genres": "novel",
              "record_count": 4}]
    build._write_import_csvs(tmp_path, build._sort_authors(authors), works, extra, last_id)

    hemingway, faulkner = read(tmp_path / "authors.csv")
    assert faulkner == {"author_id": "7", "first_name": "William", "last_name": "Faulkner", "birth": "1897", "death": "1962",
                        "mlaib_record_count": "150", "heading": "Faulkner, William(1897-1962)", "isni": "0000000121440329",
                        "viaf_id": "123", "gender": "male", "wikipedia_url": "https://en.wikipedia.org/wiki/William_Faulkner"}
    assert (hemingway["author_id"], hemingway["viaf_id"], hemingway["gender"]) == ("10", "", "")
    assert {w["title"]: w["author_id"] for w in read(tmp_path / "works.csv")} == {"Sanctuary": "7", "Fiesta": "10"}
    assert [r["author_id"] for r in read(tmp_path / "authors.prev.csv")] == ["7", "9"]


def test_without_a_previous_file_authors_are_numbered_by_count(tmp_path):
    authors = build._sort_authors([entry("Faulkner, William(1897-1962)", 150), entry("Hemingway, Ernest(1899-1961)", 200)])
    build._write_import_csvs(tmp_path, authors, [], *build.adopt_previous(authors, tmp_path / "authors.csv"))
    rows = read(tmp_path / "authors.csv")
    assert [(r["last_name"], r["author_id"]) for r in rows] == [("Hemingway", "1"), ("Faulkner", "2")]
    assert list(rows[0]) == build.AUTHOR_FIELDS + ["viaf_id"]
