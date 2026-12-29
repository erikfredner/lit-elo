"""Test suite for the core application."""

import math
import statistics
import tempfile
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from django.core.management import call_command
from django.test import TestCase, Client
from django.urls import reverse

from core import bt, rankings
from core.management.commands.seed_mlaib_elo import ELO_PER_LN_COUNT
from core.models import Author, Work, LLMMatchup


# ── Search and model tests ────────────────────────────────────────────────────

class GoogleSearchURLTestCase(TestCase):
    def setUp(self):
        self.author = Author.objects.create(
            name="Gabriel García Márquez", birth_year=1927, death_year=2014
        )
        self.work = Work.objects.create(
            title="One Hundred Years of Solitude",
            author=self.author,
            publication_year=1967,
        )

    def test_author_google_search_url(self):
        url = self.author.get_google_search_url()
        self.assertIn("Gabriel%20Garc%C3%ADa%20M%C3%A1rquez", url)
        self.assertIn("1927", url)
        self.assertIn("google.com/search", url)
        self.assertIn("udm=14", url)

    def test_author_google_search_url_no_birth_year(self):
        author = Author.objects.create(name="Anonymous Author")
        url = author.get_google_search_url()
        self.assertIn("Anonymous%20Author", url)
        self.assertNotIn("None", url)
        self.assertIn("google.com/search", url)
        self.assertIn("udm=14", url)

    def test_work_google_search_url(self):
        url = self.work.get_google_search_url()
        self.assertIn("Gabriel%20Garc%C3%ADa%20M%C3%A1rquez", url)
        self.assertIn("One%20Hundred%20Years%20of%20Solitude", url)
        self.assertIn("google.com/search", url)
        self.assertIn("udm=14", url)


# ── View tests ────────────────────────────────────────────────────────────────

class HomeViewTestCase(TestCase):
    def test_home_renders(self):
        response = self.client.get(reverse('core:home'))
        self.assertEqual(response.status_code, 200)


class LeaderboardViewTestCase(TestCase):
    def setUp(self):
        Author.objects.create(name="Test Author 1")
        Author.objects.create(name="Test Author 2")

    def test_author_leaderboard(self):
        response = self.client.get(reverse('core:authors_lb'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Test Author 1')
        self.assertContains(response, 'Test Author 2')


class SearchViewTestCase(TestCase):
    def setUp(self):
        self.low = Author.objects.create(name="Gabriel García Márquez", elo_rating=1100)
        self.high = Author.objects.create(name="Test Author 1", elo_rating=1300)
        Work.objects.create(title="Cien años de soledad", author=self.low, elo_rating=1250)

    def test_search_page_fetches_index_relatively(self):
        response = self.client.get(reverse('core:search'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "fetch('../search-data.json')")

    def test_search_data_in_leaderboard_order(self):
        data = self.client.get(reverse('core:search_data')).json()
        self.assertEqual([a['name'] for a in data['authors']], ["Test Author 1", "Gabriel García Márquez"])
        self.assertEqual([a['rank'] for a in data['authors']], [1, 2])
        self.assertEqual(data['works'][0]['author_pk'], self.low.pk)
        self.assertEqual(data['works'][0]['title'], "Cien años de soledad")


class PathPaginationTestCase(TestCase):
    def setUp(self):
        Author.objects.bulk_create(
            [Author(name=f"Author {i:03d}", elo_rating=1200) for i in range(60)]
        )

    def test_second_page_by_path(self):
        response = self.client.get(reverse('core:authors_lb_page', kwargs={'page': 2}))
        self.assertEqual(response.status_code, 200)
        # Equal Elo, so name breaks the tie: page 2 starts at the 51st name.
        self.assertContains(response, "Author 050")
        self.assertNotContains(response, "Author 049")
        self.assertContains(response, 'href="/leaderboard/authors/page/1/"')

    def test_detail_rank_matches_leaderboard_position(self):
        author = Author.objects.get(name="Author 050")
        response = self.client.get(reverse('core:author_detail', kwargs={'pk': author.pk}))
        self.assertEqual(response.context['rank'], 51)


class JudgeReportTestCase(TestCase):
    def setUp(self):
        self.a, self.b, self.c = (Author.objects.create(name=f"Author {x}").pk for x in "ABC")

    def judge(self, model, a, b, p_ab, p_ba):
        """One matchup with a vote in each order; p_ab and p_ba are P(A wins) in each."""
        score = (p_ab + p_ba) / 2
        return LLMMatchup.objects.create(
            content_type="author", item_a_id=a, item_b_id=b, winner="A" if score >= 0.5 else "B",
            elo_a_before=1200, elo_b_before=1200, elo_a_after=1200, elo_b_after=1200,
            model_used=model, score_a=score, votes=[
                {"order": "AB", "verdict": 1 if p_ab >= 0.5 else 2, "p_a": p_ab},
                {"order": "BA", "verdict": 2 if p_ba >= 0.5 else 1, "p_a": p_ba},
            ])

    def test_no_judgments(self):
        self.assertEqual(rankings.judge_report(), ([], []))
        self.assertContains(self.client.get(reverse('core:judges')), "No batch judgments yet")

    def test_statistics(self):
        self.judge("x/one", self.a, self.b, 1.0, 1.0)
        self.judge("x/one", self.a, self.c, 1.0, 0.0)   # always the first shown: a split
        self.judge("x/one", self.b, self.c, 0.0, 0.0)
        self.judge("y/two", self.a, self.b, 1.0, 1.0)
        self.judge("y/two", self.a, self.c, 1.0, 1.0)
        self.judge("y/two", self.b, self.c, 1.0, 1.0)
        (one, two), matrix = rankings.judge_report()
        self.assertEqual((one["model"], one["matchups"]), ("x/one", 3))
        self.assertAlmostEqual(one["decisiveness"], 2 / 3)
        self.assertAlmostEqual(one["order_consistency"], 2 / 3)
        self.assertAlmostEqual(one["first_rate"], 4 / 6)
        self.assertEqual(two["order_consistency"], 1)
        # Splits don't count towards consensus, but do towards pairwise agreement.
        self.assertEqual(one["consensus_agreement"], 0.5)
        self.assertEqual(two["consensus_agreement"], 0.5)
        self.assertEqual(matrix, [[None, 1 / 3], [1 / 3, None]])

    def test_kept_until_matchups_change(self):
        self.judge("x/one", self.a, self.b, 1.0, 1.0)
        first = rankings.judge_report()
        with self.assertNumQueries(2):  # only what tells whether anything changed
            self.assertIs(rankings.judge_report(), first)
        extra = self.judge("x/one", self.a, self.c, 1.0, 1.0)
        self.assertEqual(rankings.judge_report()[0][0]["matchups"], 2)
        extra.delete()
        self.assertEqual(rankings.judge_report()[0][0]["matchups"], 1)


class FittedLeaderboardTestCase(TestCase):
    def test_comparison_counts(self):
        a, b, c = (Author.objects.create(name=f"Author {x}") for x in "ABC")
        for x, y in ((a, b), (a, b), (a, c)):
            LLMMatchup.objects.create(
                content_type="author", item_a_id=x.pk, item_b_id=y.pk, winner="A",
                elo_a_before=1200, elo_b_before=1200, elo_a_after=1210, elo_b_after=1190, model_used="x/one")
        key = {'scope_key': 'model-x--one'}

        def counts(response):
            return response.context["total_comparisons"], {o.pk: o.comp_count for o in response.context["page_obj"]}

        unfitted = counts(self.client.get(reverse('core:authors_lb')))
        self.assertEqual(unfitted, (3, {a.pk: 3, b.pk: 2, c.pk: 1}))
        bt.refit("author")
        self.assertEqual(counts(self.client.get(reverse('core:authors_lb'))), unfitted)
        scoped = self.client.get(reverse('core:authors_lb_scoped', kwargs=key))
        self.assertEqual(counts(scoped), unfitted)
        self.assertEqual([o.overall_rank for o in scoped.context["page_obj"]], [1, 2, 3])


class BuildStaticTestCase(TestCase):
    def setUp(self):
        a = Author.objects.create(name="Author A", elo_rating=1300)
        b = Author.objects.create(name="Author B", elo_rating=1100)
        LLMMatchup.objects.create(
            content_type="author", item_a_id=a.pk, item_b_id=b.pk, winner="A",
            elo_a_before=1200, elo_b_before=1200, elo_a_after=1300, elo_b_after=1100,
            model_used="test/model",
        )
        self.a = a

    def test_builds_relative_site(self):
        with tempfile.TemporaryDirectory() as tmp:
            call_command("build_static", "-o", tmp, stdout=StringIO())
            out = Path(tmp)
            self.assertTrue((out / "search-data.json").exists())
            self.assertTrue((out / f"author/{self.a.pk}/comparisons/page/1/index.html").exists())
            html = (out / f"author/{self.a.pk}/index.html").read_text()
            self.assertIn('href="../../', html)
            self.assertNotIn('href="/', html)


# ── import_csv_data management command tests ──────────────────────────────────

_PLACEHOLDER_WORK = {"author_id": 1, "title": "Placeholder", "year": 1900, "mlaib_record_count": 1}


def _write_csvs(tmpdir: Path, authors_rows: list, works_rows: list | None = None) -> None:
    """Write minimal authors.csv and works.csv to tmpdir."""
    authors_path = tmpdir / "authors.csv"
    with authors_path.open("w", encoding="utf-8") as f:
        f.write("author_id,first_name,last_name,birth,death,mlaib_record_count,viaf_id\n")
        for row in authors_rows:
            f.write(
                "{author_id},{first_name},{last_name},{birth},{death},{mlaib_record_count},{viaf_id}\n".format(
                    author_id=row.get("author_id", ""),
                    first_name=row.get("first_name", ""),
                    last_name=row.get("last_name", ""),
                    birth=row.get("birth", ""),
                    death=row.get("death", ""),
                    mlaib_record_count=row.get("mlaib_record_count", ""),
                    viaf_id=row.get("viaf_id", ""),
                )
            )
    works_path = tmpdir / "works.csv"
    with works_path.open("w", encoding="utf-8") as f:
        f.write("author_id,title,year,mlaib_record_count\n")
        # import_csv_data requires at least one work with a record count.
        for row in (works_rows or [_PLACEHOLDER_WORK]):
            f.write("{author_id},{title},{year},{mlaib_record_count}\n".format(**row))


def _run_import(tmpdir: Path, **kwargs):
    """Call import_csv_data with both data-dir paths patched to tmpdir."""
    out = StringIO()
    defaults = dict(top_pct=100, dry_run=False, stdout=out, stderr=StringIO())
    defaults.update(kwargs)
    with (
        patch("core.management.commands.import_csv_data._DATA_DIR", tmpdir),
        patch("core.management.commands.seed_mlaib_elo._DATA_DIR", tmpdir),
    ):
        call_command("import_csv_data", **defaults)
    return out.getvalue()


class ImportCsvDataMlaiEloTests(TestCase):
    def test_mlaib_elo_set_for_new_authors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": 10},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 50},
                {"author_id": 3, "first_name": "Carol", "last_name": "C", "mlaib_record_count": 200},
            ])
            _run_import(tmpdir)
        self.assertEqual(Author.objects.filter(mlaib_elo__isnull=False).count(), 3)

    def test_prior_is_log_scaled_and_centered(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": 10},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 100},
                {"author_id": 3, "first_name": "Carol", "last_name": "C", "mlaib_record_count": 1000},
            ])
            _run_import(tmpdir)
        step = ELO_PER_LN_COUNT * math.log(10)
        self.assertAlmostEqual(Author.objects.get(name="Alice A").mlaib_elo, 1200 - step)
        self.assertAlmostEqual(Author.objects.get(name="Bob B").mlaib_elo, 1200)
        self.assertAlmostEqual(Author.objects.get(name="Carol C").mlaib_elo, 1200 + step)
        # Nothing has played yet, so every ladder starts at the prior.
        self.assertAlmostEqual(Author.objects.get(name="Carol C").elo_rating, 1200 + step)

    def test_single_author_sits_at_the_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": 500},
            ])
            _run_import(tmpdir)
        self.assertAlmostEqual(Author.objects.get(name="Alice A").mlaib_elo, 1200.0)

    def test_all_same_count_gets_midpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": 100},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 100},
                {"author_id": 3, "first_name": "Carol", "last_name": "C", "mlaib_record_count": 100},
            ])
            _run_import(tmpdir)
        for author in Author.objects.all():
            self.assertAlmostEqual(author.mlaib_elo, 1200.0)

    def test_existing_author_mlaib_elo_recomputed(self):
        # mlaib_elo is always recomputed from the CSV distribution; only elo_rating
        # is protected (not overwritten if it has moved away from the default).
        Author.objects.create(name="Alice A", mlaib_elo=999.0, mlaib_record_count=10)
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": 10},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 50},
            ])
            _run_import(tmpdir)
        self.assertAlmostEqual(Author.objects.get(name="Alice A").mlaib_elo,
                               1200 - ELO_PER_LN_COUNT * math.log(5) / 2)

    def test_missing_count_author_not_imported(self):
        # --top-pct treats a missing count as 0, so the author falls below the threshold.
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": ""},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 50},
            ])
            _run_import(tmpdir)
        self.assertFalse(Author.objects.filter(name="Alice A").exists())
        self.assertTrue(Author.objects.filter(name="Bob B").exists())

    def test_dry_run_creates_no_authors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": 10},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 50},
            ])
            _run_import(tmpdir, dry_run=True)
        self.assertEqual(Author.objects.count(), 0)

    def test_namesake_rows_do_not_overwrite_the_imported_author(self):
        # A later, minor homonym in the CSV must not replace the count of the author imported.
        Author.objects.create(name="Arthur Miller")
        Author.objects.create(name="Bob B")
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Arthur", "last_name": "Miller", "mlaib_record_count": 982},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 50},
                {"author_id": 3, "first_name": "Arthur", "last_name": "Miller", "mlaib_record_count": 1},
            ])
            out = _seed(tmpdir)
        self.assertEqual(Author.objects.get(name="Arthur Miller").mlaib_record_count, 982)
        self.assertIn("2 matched in DB", out)

    def test_played_items_keep_their_elo_and_unplayed_start_at_the_prior(self):
        played = Author.objects.create(name="Alice A", elo_rating=1555.0)
        other = Author.objects.create(name="Bob B", elo_rating=1200.0)
        Author.objects.create(name="Carol C", elo_rating=999.0)  # stale: seeded earlier, never played
        _make_matchup(played, other)
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": 10},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 100},
                {"author_id": 3, "first_name": "Carol", "last_name": "C", "mlaib_record_count": 1000},
            ])
            out = _seed(tmpdir)
        self.assertEqual(Author.objects.get(name="Alice A").elo_rating, 1555.0)
        carol = Author.objects.get(name="Carol C")
        self.assertAlmostEqual(carol.elo_rating, carol.mlaib_elo)
        self.assertIn("rebuild_ratings", out)

    def test_calibrate_measures_the_slope_from_matchups(self):
        # Judges whose strengths rise 0.5 logit per e-fold of records: about 87 Elo per e-fold.
        rows, authors = [], []
        for i in range(24):
            count = round(math.exp(1 + i / 4))
            rows.append({"author_id": i + 1, "first_name": f"F{i}", "last_name": f"L{i}", "mlaib_record_count": count})
            authors.append((Author.objects.create(name=f"F{i} L{i}"), 0.5 * math.log(count)))
        for i, (a, ta) in enumerate(authors):
            for b, tb in authors[i + 1:]:
                LLMMatchup.objects.create(
                    content_type="author", item_a_id=a.pk, item_b_id=b.pk, winner="A",
                    score_a=1 / (1 + math.exp(tb - ta)), elo_a_before=0, elo_b_before=0, elo_a_after=0,
                    elo_b_after=0, model_used="anthropic/claude-haiku-5.5")
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, rows)
            out = _seed(tmpdir, "--calibrate")
        self.assertIn("(calibrated)", out)
        lo, hi = Author.objects.get(name="F0 L0"), Author.objects.get(name="F23 L23")
        slope = (hi.mlaib_elo - lo.mlaib_elo) / (math.log(hi.mlaib_record_count) - math.log(lo.mlaib_record_count))
        self.assertGreater(slope, 70)
        self.assertLess(slope, 95)

    def test_calibrate_falls_back_without_enough_played_items(self):
        Author.objects.create(name="Alice A")
        Author.objects.create(name="Bob B")
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            _write_csvs(tmpdir, [
                {"author_id": 1, "first_name": "Alice", "last_name": "A", "mlaib_record_count": 10},
                {"author_id": 2, "first_name": "Bob", "last_name": "B", "mlaib_record_count": 100},
            ])
            err = StringIO()
            _seed(tmpdir, "--calibrate", stderr=err)
        self.assertIn("--calibrate needs", err.getvalue())
        self.assertAlmostEqual(Author.objects.get(name="Bob B").mlaib_elo,
                               1200 + ELO_PER_LN_COUNT * math.log(10) / 2)


def _seed(tmpdir: Path, *args, stderr=None) -> str:
    out = StringIO()
    with patch("core.management.commands.seed_mlaib_elo._DATA_DIR", tmpdir):
        call_command("seed_mlaib_elo", *args, stdout=out, stderr=stderr or StringIO())
    return out.getvalue()


# ── run_llm_elo management command tests ─────────────────────────────────────

def _make_matchup(a, b):
    LLMMatchup.objects.create(
        content_type="author",
        item_a_id=a.pk,
        item_b_id=b.pk,
        winner="A",
        elo_a_before=1200.0,
        elo_b_before=1200.0,
        elo_a_after=1216.0,
        elo_b_after=1184.0,
        model_used="test",
    )


def _run_llm_elo(**kwargs):
    """Invoke run_llm_elo --dry-run and return captured stdout."""
    out = StringIO()
    defaults = dict(mode="authors", count=1, seed=42, dry_run=True, stdout=out, stderr=StringIO())
    defaults.update(kwargs)
    call_command("run_llm_elo", **defaults)
    return out.getvalue()


class ExcludeOverrepresentedFlagTests(TestCase):
    """
    Setup: 4 authors (A, B, C, D).
    Matchups: (A,B), (A,C), (A,D) → games_played: {A:3, B:1, C:1, D:1}
    mean=1.5, pstdev≈0.866, threshold≈2.366 → A excluded; B, C, D remain.
    """

    def setUp(self):
        self.a = Author.objects.create(name="Author A", elo_rating=1200)
        self.b = Author.objects.create(name="Author B", elo_rating=1200)
        self.c = Author.objects.create(name="Author C", elo_rating=1200)
        self.d = Author.objects.create(name="Author D", elo_rating=1200)
        _make_matchup(self.a, self.b)
        _make_matchup(self.a, self.c)
        _make_matchup(self.a, self.d)

    def test_overrepresented_item_excluded(self):
        self.assertIn("excluded 1 item(s)", _run_llm_elo(exclude_overrepresented=True))

    def test_threshold_info_in_output(self):
        output = _run_llm_elo(exclude_overrepresented=True)
        counts = [3, 1, 1, 1]
        mean = statistics.mean(counts)
        stdev = statistics.pstdev(counts)
        threshold = mean + stdev
        self.assertIn(f"threshold {threshold:.1f}", output)
        self.assertIn(f"mean={mean:.1f}", output)
        self.assertIn(f"stdev={stdev:.1f}", output)

    def test_flag_absent_no_exclusion(self):
        output = _run_llm_elo()
        self.assertNotIn("excluded", output)
        self.assertNotIn("exclude-overrepresented", output)

    def test_skips_filter_when_all_counts_equal(self):
        LLMMatchup.objects.all().delete()
        self.assertIn("skipping filter", _run_llm_elo(exclude_overrepresented=True))

    def test_excluded_item_absent_from_pairings(self):
        output = _run_llm_elo(exclude_overrepresented=True, count=3)
        self.assertNotIn("Author A", output)
        self.assertIn("Author B", output)


# ── update_viaf_ids management command tests ─────────────────────────────────

class UpdateViafIdsTests(TestCase):
    """Namesakes in authors.csv carry different VIAF IDs; each DB author gets its own."""

    CSV = (
        "author_id,first_name,last_name,birth,death,mlaib_record_count,viaf_id\n"
        "1,William,Bradford,1590,1657,300,111\n"
        "2,William,Bradford,1663,1752,2,222\n"
        "3,Mark,Twain,1835,1910,900,333\n"
        "4,Dorothy,Allison,1949,,104,\n"
    )

    def setUp(self):
        self.bradford = Author.objects.create(name="William Bradford", birth_year=1590)
        self.twain = Author.objects.create(name="Mark Twain", birth_year=1835, viaf_id="999")
        self.allison = Author.objects.create(name="Dorothy Allison", birth_year=1949, viaf_id="444")
        self.tmp = tempfile.TemporaryDirectory()
        Path(self.tmp.name, "authors.csv").write_text(self.CSV, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *args):
        out = StringIO()
        with patch("core.management.commands.update_viaf_ids._DATA_DIR", Path(self.tmp.name)):
            call_command("update_viaf_ids", *args, stdout=out)
        for a in (self.bradford, self.twain, self.allison):
            a.refresh_from_db()
        return out.getvalue()

    def test_fills_blank_ids_by_name_and_birth_year(self):
        self._run()
        self.assertEqual(self.bradford.viaf_id, "111")  # not his namesake's 222
        self.assertEqual(self.twain.viaf_id, "999")  # differing IDs need --overwrite

    def test_overwrite_replaces_differing_ids_but_never_clears(self):
        output = self._run("--overwrite")
        self.assertEqual(self.twain.viaf_id, "333")
        self.assertEqual(self.allison.viaf_id, "444")
        self.assertIn("Mark Twain: 999 → 333", output)

    def test_dry_run_writes_nothing(self):
        self._run("--overwrite", "--dry-run")
        self.assertEqual((self.bradford.viaf_id, self.twain.viaf_id), ("", "999"))


class LookupWikipediaTests(TestCase):
    """scripts/lookup_wikipedia.py copies URLs from authors.csv, one per namesake, never clearing one."""

    def test_copies_urls_by_name_and_birth_year(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import lookup_wikipedia

        bradford = Author.objects.create(name="William Bradford", birth_year=1590)
        kept = Author.objects.create(name="Mark Twain", birth_year=1835, wikipedia_url="https://en.wikipedia.org/wiki/Mark_Twain")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "authors.csv")
            path.write_text(
                "first_name,last_name,birth,mlaib_record_count,wikipedia_url\n"
                "William,Bradford,1590,300,https://en.wikipedia.org/wiki/William_Bradford_(governor)\n"
                "William,Bradford,1663,2,https://en.wikipedia.org/wiki/William_Bradford_(printer)\n"
                "Mark,Twain,1835,900,\n",
                encoding="utf-8",
            )
            with patch.object(lookup_wikipedia, "AUTHORS_CSV", path), patch("sys.stdout", StringIO()):
                self.assertEqual(lookup_wikipedia.main([]), 0)
        bradford.refresh_from_db()
        kept.refresh_from_db()
        self.assertEqual(bradford.wikipedia_url, "https://en.wikipedia.org/wiki/William_Bradford_(governor)")
        self.assertEqual(kept.wikipedia_url, "https://en.wikipedia.org/wiki/Mark_Twain")
