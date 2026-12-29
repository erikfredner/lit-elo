"""Tiers: the cut (core.tiers), what refit stores, and the pages that show them."""

import re
import tempfile
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from django.core.management import call_command
from django.test import TestCase
from django.urls import reverse

from core import bt, judging, rankings, tiers
from core.models import Author, FittedRating, LLMMatchup, SystemPrompt, Work
from core.ratings import RatingBook


def _fit(theta, se=0.2, cov=None):
    theta = np.asarray(theta, dtype=float)
    cov = np.eye(len(theta)) * se**2 if cov is None else cov
    return bt.Fit(list(range(1, len(theta) + 1)), theta, np.sqrt(np.diag(cov)), cov)


# ── the cut ───────────────────────────────────────────────────────────────────

def test_cut_groups_items_by_whether_the_leader_clearly_beats_them():
    # A difference has sd 0.2 * sqrt(2) = 0.283, so 0.465 is the 95% line. Input order doesn't matter.
    assert tiers.cut(_fit([2.9, 5.0, 0.0, 4.6, 3.0])).tolist() == [2, 1, 3, 1, 2]
    # Compared with the leader, not with the neighbour above: small steps still add up to a new tier.
    assert tiers.cut(_fit([1.0, 0.7, 0.4, 0.1])).tolist() == [1, 1, 2, 2]


def test_cut_uses_covariance_and_extra_variance():
    theta = [1.0, 0.7]
    assert tiers.cut(_fit(theta)).tolist() == [1, 1]
    linked = np.array([[0.04, 0.036], [0.036, 0.04]])  # rated against each other: the gap is well known
    assert tiers.cut(_fit(theta, cov=linked)).tolist() == [1, 2]
    assert tiers.cut(_fit(theta, cov=linked), extra_var=0.5).tolist() == [1, 1]
    with pytest.raises(ValueError):
        tiers.cut(bt.Fit([1, 2], np.array(theta), None))


def test_cut_invariants_on_a_long_ladder():
    rng = np.random.default_rng(0)
    f = _fit(rng.normal(0, 3, 300), se=0.3)
    t = tiers.cut(f)
    order = np.argsort(-f.theta)
    assert (np.diff(t[order]) >= 0).all() and set(np.diff(t[order])) == {0, 1}  # contiguous on the leaderboard
    line = tiers.MIN_Z * 0.3 * np.sqrt(2)
    tops = [f.theta[t == k].max() for k in range(1, t.max() + 1)]
    for k, top in enumerate(tops, start=1):
        assert top - f.theta[t == k].min() <= line                 # nobody is clearly below their leader
        assert k == 1 or tops[k - 2] - top > line                  # each leader is clearly below the last one
        if k > 2:
            assert f.theta[t == k - 2].min() - top > line          # two tiers apart: always clearly different


def test_cut_at_most_only_gets_stricter():
    f = _fit(np.linspace(10, 0, 200), se=0.2)
    free = tiers.cut(f)
    assert free.max() > 8
    assert tiers.cut_at_most(f, 8).max() == 8
    assert (tiers.cut_at_most(f, 100) == free).all()  # never looser than CONFIDENCE to reach the number


def test_judge_variance_measures_disagreement_not_decisiveness_or_noise():
    rng = np.random.default_rng(0)
    truth = rng.normal(0, 3, 2000)
    pooled = _fit(truth, se=0.1)

    def judge(disagreement, stretch=1.0, se=0.5):
        view = truth + rng.normal(0, disagreement, len(truth)) + rng.normal(0, se, len(truth))
        return _fit(stretch * view, se=stretch * se)

    assert tiers.judge_variance(pooled, [judge(0.8, s) for s in (0.7, 1, 1, 1.6)]) == pytest.approx(0.64, rel=0.15)
    assert tiers.judge_variance(pooled, [judge(0, s) for s in (0.7, 1, 1, 1.6)]) < 0.03
    assert tiers.judge_variance(pooled, [judge(0.8)]) == 0  # one judge can't disagree


def test_judges_that_agree_get_the_pooled_number_of_tiers():
    ladder = np.linspace(8, 0, 100)
    f = {"all": _fit(ladder, se=0.4), "model:a/x": _fit(ladder, se=0.1), "model:b/y": _fit(ladder * 2, se=5)}
    t = tiers.tiers_by_scope(f)
    n = max(t["all"].values())
    assert max(t["model:a/x"].values()) == n     # sharper than the pool: cut at a stricter confidence
    assert max(t["model:b/y"].values()) < n      # too vague for that many: keeps what it supports
    assert tiers.tiers_by_scope({"model:a/x": f["model:a/x"]}) == {}


def test_sample_is_repeatable_and_complete_when_small():
    assert tiers.sample([3, 1, 2], 3, seed="x") == [3, 1, 2]
    drawn = tiers.sample(list(range(50)), 5, seed="x")
    assert drawn == tiers.sample(list(range(50)), 5, seed="x") and len(set(drawn)) == 5
    assert drawn != tiers.sample(list(range(50)), 5, seed="y")


# ── stored tiers and pages ────────────────────────────────────────────────────

MODELS = ["openai/gpt-6-luna", "anthropic/claude-haiku-5.5"]
PAGE = 10               # leaderboard page size here, to keep the ladder short
N_HIGH, N_LOW = 12, 9   # the first tier is longer than one leaderboard page


class TierPagesTests(TestCase):
    """Twelve authors who always beat nine others, each group splitting its own games; and two tied works."""

    @classmethod
    def setUpTestData(cls):
        cls.authors = [Author.objects.create(name=f"Author {i:02d}") for i in range(N_HIGH + N_LOW)]
        cls.works = [Work.objects.create(title=f"Work {i}", author=cls.authors[i]) for i in range(2)]
        high, low = cls.authors[:N_HIGH], cls.authors[N_HIGH:]
        games = [(a, b, 1.0) for a in high for b in low]
        games += [(g[i], g[(i + 1) % len(g)], 0.5) for g in (high, low) for i in range(len(g))]
        cls._play("author", cls.authors, games)
        cls._play("work", cls.works, [(cls.works[0], cls.works[1], 0.5)] * 3)
        # An experiment, which must get no tiers.
        plain = judging.resolve_system_prompt("plain")
        cls._row("author", high[0], low[0], 1.0, MODELS[0], plain).save()
        bt.refit_all()

    @staticmethod
    def _row(content_type, a, b, score, model, prompt=None):
        return LLMMatchup(
            content_type=content_type, item_a_id=a.pk, item_b_id=b.pk, winner="A", score_a=score, model_used=model,
            system_prompt=prompt, elo_a_before=1200, elo_b_before=1200, elo_a_after=1200, elo_b_after=1200)

    @classmethod
    def _play(cls, content_type, items, games):
        book = RatingBook(content_type, {x.pk: x for x in items})
        rows = []
        for model in MODELS:
            for a, b, score in games:
                book.apply(a.pk, b.pk, score, model)
                rows.append(cls._row(content_type, a, b, score, model))
        LLMMatchup.all_objects.bulk_create(rows)
        book.save()

    def setUp(self):
        for module in ("core.views", "core.management.commands.build_static"):
            p = patch(f"{module}.PAGE_SIZE", PAGE)
            p.start()
            self.addCleanup(p.stop)

    def _get(self, name, **kwargs):
        r = self.client.get(reverse(f"core:{name}", kwargs=kwargs))
        assert r.status_code == 200
        return r

    def test_refit_stores_tiers_for_published_scopes_only(self):
        for scope in ("all", *(f"model:{m}" for m in MODELS), "maker:openai", "maker:anthropic"):
            assert rankings.tier_sizes("author", scope) == {1: N_HIGH, 2: N_LOW}
        variants = FittedRating.objects.filter(scope__contains="@")
        assert variants.exists() and not variants.filter(tier__isnull=False).exists()
        assert SystemPrompt.objects.get(name="plain").matchups.count() == 1

    def test_full_leaderboards_are_plain_rankings(self):
        scoped = {"scope_key": "model-openai--gpt-6-luna"}
        for r in (self._get("authors_lb"), self._get("works_lb"), self._get("authors_lb_scoped", **scoped)):
            html = r.content.decode()
            assert "/tier/" not in html and "Tier:" not in html
        html = self._get("authors_lb_page", page=2).content.decode()
        assert f'<td class="rank">{PAGE + 1}</td>' in html and f'<td class="rank">{PAGE}</td>' not in html

    def test_filter_by_tier(self):
        r = self._get("authors_lb_tier", tier=2)
        assert [a.rank for a in r.context["page_obj"]] == list(range(N_HIGH + 1, N_HIGH + N_LOW + 1))
        assert {a.pk for a in r.context["page_obj"]} == {a.pk for a in self.authors[N_HIGH:]}
        self.assertContains(r, "Tier 2 Authors")
        # It belongs to the Tiers section, not the leaderboard.
        assert r.context["current_page"] == "tiers"
        self.assertContains(r, '<a href="/tiers/authors/">All</a>')
        # Switching judge keeps the tier.
        self.assertContains(r, 'href="/leaderboard/authors/by/model-openai--gpt-6-luna/tier/2/"')
        self.assertContains(self._get("authors_lb_tier", tier=1), 'href="/leaderboard/authors/tier/1/page/2/"')
        self._get("authors_lb_scoped_tier", scope_key="model-openai--gpt-6-luna", tier=2)
        for kwargs in ({"tier": 3}, {"tier": 0}):
            assert self.client.get(reverse("core:authors_lb_tier", kwargs=kwargs)).status_code == 404

    def test_tiers_page_samples_each_tier(self):
        r = self._get("authors_tiers")
        rows = r.context["rows"]
        assert [(row["tier"], row["count"], row["ranks"]) for row in rows] == [
            (1, N_HIGH, (1, N_HIGH)), (2, N_LOW, (N_HIGH + 1, N_HIGH + N_LOW))]
        for row in rows:
            assert len(row["sample"]) == 8 and {a.pk for a in row["sample"]} <= set(row["member_pks"])
        self.assertContains(r, "Draw others", count=2)
        works = self._get("works_tiers")
        self.assertContains(works, "Work 0")
        self.assertNotContains(works, "Draw others")  # the whole tier is on screen
        self.assertContains(self._get("authors_tiers_scoped", scope_key="model-openai--gpt-6-luna"), "According to")

    def test_detail_page_shows_tier_and_others_in_it(self):
        me = self.authors[0]
        r = self._get("author_detail", pk=me.pk)
        self.assertContains(r, "Tier&nbsp;1")
        assert len(r.context["tier_mates"]) == 6 and me not in r.context["tier_mates"]
        assert set(r.context["tier_mate_pks"]) == {a.pk for a in self.authors[1:N_HIGH]}
        assert [s["fit"].tier for s in r.context["scope_ratings"]] == [1, 1]
        self.assertContains(self._get("work_detail", pk=self.works[0].pk), "Also in tier 1")

    def test_static_build_has_every_tier_page_it_links_to(self):
        with tempfile.TemporaryDirectory() as tmp:
            call_command("build_static", "-o", tmp, "--no-fit", stdout=StringIO())
            out = Path(tmp).resolve()
            assert (out / "leaderboard/authors/tier/1/page/2/index.html").exists()
            assert (out / "leaderboard/authors/by/model-openai--gpt-6-luna/tier/2/index.html").exists()
            broken = set()
            for page in out.rglob("index.html"):
                html = re.sub(r"<script>.*?</script>", "", page.read_text(), flags=re.S)  # search.html builds links in JS
                for href in re.findall(r'(?:href|src)="([^"#]+)', html):
                    if re.match(r"https?:", href):
                        continue
                    target = (page.parent / href).resolve()
                    if not (target / "index.html" if href.endswith("/") else target).exists():
                        broken.add((str(page.relative_to(out)), href))
            assert not broken


class NoTiersYetTests(TestCase):
    """Before the first fit, pages work and simply have no tiers."""

    def test_pages_render_without_tiers(self):
        a = Author.objects.create(name="Author A")
        for url in (reverse("core:authors_lb"), reverse("core:author_detail", kwargs={"pk": a.pk})):
            r = self.client.get(url)
            assert r.status_code == 200
            self.assertNotContains(r, "Tier&nbsp;")
        self.assertContains(self.client.get(reverse("core:authors_tiers")), "No tiers yet")
        assert self.client.get(reverse("core:authors_lb_tier", kwargs={"tier": 1})).status_code == 404
