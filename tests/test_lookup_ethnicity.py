"""Tests for scripts/lookup_ethnicity.py (no network, no MLAIB data)."""

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_author_work_mapping as build  # noqa: E402
import lookup_ethnicity as E  # noqa: E402


# ── names ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("group, expected", [
    ("African American women novelists", {("African American", E.BLACK)}),
    ("Ojibwa Indian women novelists", {("Ojibwe", E.NATIVE)}),
    ("Yurok Indian writers", {("Yurok", E.NATIVE)}),
    ("American Indian writers", {(None, E.NATIVE)}),
    ("Indian American women novelists", {("Indian American", E.ASIAN)}),
    ("West Indian writers", {("Caribbean American", None)}),
    ("Afro-Puerto Rican writers", {("Puerto Rican", E.LATINO), (None, E.BLACK)}),
    ("White Southern American novelists", {(None, E.WHITE)}),
    ("Jewish German writers in", {(None, E.JEWISH), ("German American", E.WHITE)}),
    ("women poets of color", {(None, E.POC)}),
    ("Southern American writers", set()),
    ("New England writers", set()),
    ("Black Mountain poets", set()),
])
def test_mlaib_groups(group, expected):
    assert set(E.match_names(group, whole=False)) == expected


@pytest.mark.parametrize("label, expected", [
    ("Filipinos", {("Filipino American", E.ASIAN)}),
    ("white people", {(None, E.WHITE)}),
    ("Laguna people", {("Laguna Pueblo", E.NATIVE)}),
    ("Igbo people", {("Nigerian American", E.BLACK)}),
    ("Indians", {("Indian American", E.ASIAN)}),          # a bare label: South Asian
    ("Russian-Jewish", {(None, E.JEWISH)}),               # Jewish, not Russian
    ("Indigenous peoples of the United States", {(None, E.NATIVE)}),
    ("Americans", set()),
])
def test_whole_labels(label, expected):
    assert set(E.match_names(label, whole=True)) == expected


def test_whole_label_with_unknown_words_is_unmapped():
    assert E.match_names("Atlantean people", whole=True) is None


# ── Wikipedia categories ──────────────────────────────────────────────────────

@pytest.mark.parametrize("cat, expected", [
    ("20th-century African-American women writers", [("identity", "African American", E.BLACK)]),
    ("Hispanic and Latino American novelists", [("identity", None, E.LATINO)]),
    ("Jewish emigrants from Nazi Germany to the United States", [("identity", None, E.JEWISH)]),
    ("Cherokee Nation people", [("identity", "Cherokee", E.NATIVE)]),
    ("American writers of Mexican descent", [("descent", "Mexican American", E.LATINO)]),
    ("American people of Irish descent", [("people-descent", "Irish American", E.WHITE)]),
    ("Jamaican emigrants to the United States", [("emigrant", "Jamaican American", E.BLACK)]),
    ("Indian novelists", [("nationality", "Indian American", E.ASIAN)]),
    ("American people who self-identify as being of Cherokee descent", [("self-identified", "Cherokee", E.NATIVE)]),
    ("Activists for African-American civil rights", []),
    ("African-American history of Maryland", []),
    ("Writers from Sioux City, Iowa", []),
    ("Burials at Rock Creek Cemetery", []),
    ("Writers of Native American crime fiction", []),
])
def test_category_evidence(cat, expected):
    assert E.category_evidence(cat) == expected


# ── scoring ───────────────────────────────────────────────────────────────────

def test_mlaib_strength_rises_with_tags_and_share():
    assert E.mlaib_strength(0, 50, E.BLACK) == 0
    assert E.mlaib_strength(1, 2, E.BLACK) > 0.6                         # one tag, half the records
    assert E.mlaib_strength(2, 48, E.NATIVE) < 0.3                       # Hillerman: a stray share
    assert E.mlaib_strength(4, 25, E.BLACK) > 0.7                        # David Bradley
    assert E.mlaib_strength(20, 7209, E.WHITE) > 0.7                     # Faulkner: white is rarely marked
    assert E.mlaib_strength(20, 7209, E.BLACK) < 0.01


def test_score_author_combines_sources_and_allows_several_groups():
    groups, heritages, total, evidence = E.score_author(
        p172=["African Americans"],
        cats=["African-American novelists", "American people of Irish descent"],
        mlaib=[(("African American novelists",), False, 30), (("Irish American writers",), False, 2),
               ((), False, 68)],
        unmapped=Counter())
    assert total == 100
    assert groups[E.BLACK] > 0.99                                        # three sources agree
    assert 0.5 < groups[E.WHITE] < groups[E.BLACK]                       # descent plus two MLAIB tags
    assert heritages["African American"] > 0.99 and "Irish American" in heritages
    assert {e["source"] for e in evidence} == {"wikidata", "wikipedia", "mlaib"}


def test_ancestry_alone_stays_below_the_threshold():
    groups, *_ = E.score_author(
        p172=[], cats=["American people of Puerto Rican descent", "Puerto Rican people of Basque descent",
                       "Cuban emigrants to the United States"], mlaib=[], unmapped=Counter())
    assert groups[E.LATINO] < E.THRESHOLD


def test_shared_records_count_half_and_tags_in_one_record_count_once():
    groups, *_ = E.score_author(
        p172=[], cats=[],
        mlaib=[(("African American novelists", "African American women novelists"), False, 1),
               (("African American writers",), True, 2), ((), False, 7)],
        unmapped=Counter())
    assert groups[E.BLACK] == pytest.approx(E.mlaib_strength(2, 10, E.BLACK))


def test_self_identified_categories_carry_no_weight():
    groups, _, _, evidence = E.score_author(
        p172=[], cats=["American people who self-identify as being of Cherokee descent"], mlaib=[],
        unmapped=Counter())
    assert groups.get(E.NATIVE, 0) == 0
    assert evidence[0]["kind"] == "self-identified"


def test_unmapped_wikidata_values_are_counted():
    unmapped = Counter()
    E.score_author(p172=["Atlanteans"], cats=[], mlaib=[], unmapped=unmapped)
    assert unmapped == {"Atlanteans": 1}


# ── MLAIB scan ────────────────────────────────────────────────────────────────

def _record(tmp_path, name, bcs):
    co = build.CO_NS
    body = "".join(
        f"<co:basicClassification><co:specificLiteratures><co:literature><co:literature>American literature"
        f"</co:literature></co:literature></co:specificLiteratures>"
        + "".join(f"<co:subjectAuthor>{a}</co:subjectAuthor>" for a in authors)
        + "".join(f"<co:workGroup><co:genres><co:genre><co:genre>novel</co:genre><co:roleIndicator>{role}"
                  f"</co:roleIndicator><co:group>{g}</co:group></co:genre></co:genres></co:workGroup>"
                  for role, g in groups)
        + "</co:basicClassification>"
        for authors, groups in bcs)
    (tmp_path / "2010").mkdir(exist_ok=True)
    path = tmp_path / "2010" / f"{name}.xml"
    path.write_text(f'<r xmlns:co="{co}"><co:descriptors><co:nationalLiteratures>{body}'
                    f'<co:furtherDescriptionOfTopic><co:literaryThemes><co:theme><co:roleIndicator>treatment of'
                    f'</co:roleIndicator><co:group>African Americans</co:group></co:theme></co:literaryThemes>'
                    f'</co:furtherDescriptionOfTopic></co:nationalLiteratures></co:descriptors></r>')
    return str(path)


def test_scan_chunk_reads_by_groups_of_the_subject_author_only(tmp_path):
    paths = [
        _record(tmp_path, "a", [(["Jones, Gayl(1949- )"], [("by", "African American women novelists"),
                                                          ("for (audience)", "children")])]),
        _record(tmp_path, "b", [(["Jones, Gayl(1949- )", "Morrison, Toni(1931-2019)"],
                                 [("by", "African American novelists")])]),
        _record(tmp_path, "c", [(["Faulkner, William(1897-1962)"], [])]),
    ]
    assert E.scan_chunk(paths) == Counter({
        ("Jones, Gayl(1949- )", "African American women novelists", False, "2010"): 1,
        ("Jones, Gayl(1949- )", "African American novelists", True, "2010"): 1,
        ("Morrison, Toni(1931-2019)", "African American novelists", True, "2010"): 1,
        ("Faulkner, William(1897-1962)", "", False, "2010"): 1,  # "treatment of" is a subject, not an author
    })
