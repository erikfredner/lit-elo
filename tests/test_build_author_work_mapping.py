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
