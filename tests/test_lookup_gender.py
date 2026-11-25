"""Tests for scripts/lookup_gender.py (no network, no MLAIB data)."""

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import lookup_gender as G  # noqa: E402

F, M, NB, T = G.FEMALE, G.MALE, G.NONBINARY, G.TRANS


# ── Wikipedia ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cat, expected", [
    ("20th-century American women novelists", {F}),
    ("American male short story writers", {M}),
    ("American lesbian writers", {F}),
    ("20th-century American actresses", {F}),
    ("Male critics of feminism", {M}),
    ("American women writers of young adult literature", {F}),
    ("Transgender women writers", {F, T}),
    ("American transgender men", {M, T}),
    ("Transgender gay men", {M, T}),
    ("Transgender academics", {T}),
    ("American non-binary writers", {NB}),
    ("Violence against women in the United States", set()),
    ("Incidents of violence against men", set()),
    ("American women's rights activists", set()),
    ("Texas Longhorns women's basketball", set()),
    ("Lambda Literary Award for Lesbian Fiction winners", set()),
    ("Writers of lesbian crime fiction", set()),
    ("Mississippi University for Women alumni", set()),
    ("20th-century American novelists", set()),
])
def test_category_labels(cat, expected):
    assert G.category_labels(cat) == expected


def test_count_pronouns():
    assert G.count_pronouns("She married him in 1920; her first novel made His name.") == {"he": 2, "she": 2}


@pytest.mark.parametrize("he, she, label", [(6, 0, M), (0, 4, F), (1, 0, M), (3, 3, None), (3, 2, None),
                                            (0, 0, None)])
def test_pronoun_support(he, she, label):
    found = G.pronoun_support(he, she)
    assert (found[0] if found else None) == label


def test_pronoun_strength_rises_with_margin():
    strengths = [G.pronoun_support(m, 0)[1] for m in (1, 2, 4, 8)]
    assert strengths == sorted(strengths) and strengths[0] < G.THRESHOLD < strengths[-1] <= G.PRONOUN_MAX


# ── MLAIB ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("year, rate", [("1975", 0.0), ("1981", 0.043), ("2007", 0.043), ("2008", 0.164),
                                        ("2021", 0.222), ("0000", G.UNDATED_RATE), ("1000", G.UNDATED_RATE)])
def test_tag_rate(year, rate):
    assert G.tag_rate(year) == rate


def test_mlaib_counts_weigh_shared_records_half_and_sum_exposure():
    counts = G.mlaib_counts([
        (("African American women novelists", "women writers"), False, "2010", 2),   # one tag set per record
        (("lesbian poets",), True, "2010", 1),
        (("homosexual men writers",), False, "1995", 1),
        (("transgender writers",), False, "2021", 1),
        ((), False, "1960", 5),
    ])
    assert counts["records"] == 10
    assert counts[F] == 2.5 and counts[M] == 1 and counts[T] == 1
    assert counts["exposure"] == pytest.approx(3 * 0.164 + 0.043 + 0.222)


def test_missing_women_tags_point_to_male_as_exposure_grows():
    ratios = [G.tag_likelihood_ratio(0, e) for e in (0.0, 0.2, 2, 8, 50)]
    assert ratios[0] == pytest.approx(1, abs=1e-3)
    assert ratios == sorted(ratios, reverse=True) and ratios[-1] < 0.01
    assert G.mlaib_support(ratios[-1]) == (M, G.MLAIB_MAX)


def test_one_women_tag_is_strong_unless_exposure_is_large():
    assert G.mlaib_support(G.tag_likelihood_ratio(1, 0.2))[0] == F       # a record from 2010, tagged
    assert G.mlaib_support(G.tag_likelihood_ratio(1, 200))[0] == M       # one stray tag in hundreds of records


# ── scoring ───────────────────────────────────────────────────────────────────

def _mlaib(records=0, exposure=0.0, female=0.0, male=0.0, trans=0.0):
    return {"records": records, "exposure": exposure, F: female, M: male, T: trans}


def test_dempster_discounts_conflicting_support():
    confidence, conflict = G.dempster({F: 0.9})
    assert confidence[F] == pytest.approx(0.9) and conflict == pytest.approx(0)
    confidence, conflict = G.dempster({F: 0.9, M: 0.9})
    assert confidence[F] == confidence[M] < G.THRESHOLD and conflict == pytest.approx(0.81)
    confidence, _ = G.dempster({F: 0.99, M: 0.5})
    assert confidence[F] > 0.98


def test_score_author_combines_sources():
    confidence, conflict, absence, evidence = G.score_author(
        "female", ["female"], ["American women novelists", "African-American women writers"],
        {"he": 0, "she": 7}, _mlaib(records=40, exposure=5.0, female=9), Counter())
    assert confidence[F] > 0.999 and confidence[M] == 0 and conflict == 0 and absence == 0
    assert {e["source"] for e in evidence} == {"viaf", "wikidata", "wikipedia", "mlaib"}


def test_women_tags_alone_assign_female():
    confidence, *_ = G.score_author("", [], [], {}, _mlaib(records=1, exposure=0.164, female=1), Counter())
    assert confidence[F] >= G.THRESHOLD


def test_missing_women_tags_alone_stay_below_the_threshold():
    confidence, _, absence, evidence = G.score_author("", [], [], {}, _mlaib(records=500, exposure=60.0),
                                                      Counter())
    assert confidence[M] == pytest.approx(G.ABSENCE_CAP) and absence == G.MLAIB_MAX
    assert evidence[0]["kind"] == "no-women-tags" and evidence[0]["strength"] == G.MLAIB_MAX


def test_men_tags_and_missing_women_tags_assign_male():
    confidence, *_ = G.score_author("", [], [], {}, _mlaib(records=20, exposure=3.0, male=1), Counter())
    assert confidence[M] >= G.THRESHOLD


def test_transgender_tags_cancel_the_missing_women_tags():
    confidence, _, absence, evidence = G.score_author("", [], [], {}, _mlaib(records=9, exposure=2.0, trans=1),
                                                      Counter())
    assert confidence[M] == 0 and absence == 0 and confidence[T] > 0.6
    assert [e["kind"] for e in evidence] == ["transgender-tags"]


def test_a_trans_claim_counts_only_as_far_as_its_gender_holds_up():
    # Joe Sacco: Wikidata says trans woman, everything else says male
    confidence, *_ = G.score_author("male", ["trans woman"], ["20th-century American male writers"],
                                    {"he": 3, "she": 0}, _mlaib(), Counter())
    assert confidence[M] > 0.8 and confidence[T] < 0.2
    confidence, *_ = G.score_author("", ["trans man"], ["American transgender men"], {"he": 5, "she": 0},
                                    _mlaib(), Counter())
    assert confidence[M] > 0.99 and confidence[T] > 0.9


def test_unmapped_values_are_counted():
    unmapped = Counter()
    G.score_author("", ["two-spirit"], [], {}, _mlaib(), unmapped)
    assert unmapped == {"wikidata two-spirit": 1}
