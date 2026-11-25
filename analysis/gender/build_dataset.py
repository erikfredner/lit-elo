"""Export per-item tables for the gender analysis: zero-prior Bradley–Terry fits plus identity metadata.

The published fit (FittedRating) has an MLAIB prior, which pulls ratings
toward MLAIB and would hide exactly the disagreements this analysis measures.
So every scope is refit here with ``prior=None`` (core.bt's zero-mean fit):
all judges pooled, each judge under the default prompt, and each prompt
experiment (``jev@plain`` etc.). Gender and other identity fields come from
data/authors.csv, joined on VIAF ID (every DB author has one).

Works also get their MLAIB genre tags (genres) and common.work_form's classification:
form_group (prose/poetry/drama/other), form_mode (fiction/nonfiction prose), form_short,
form_life, form_graphic, form_popular.

Writes data/analysis/gender/authors.csv and works.csv. Columns per scope:
r_<scope> (Elo-scale rating), se_<scope>, g_<scope> (games); r_published is the
site's prior-based rating. Reads the DB only.

Usage:
    uv run --group analysis python analysis/gender/build_dataset.py
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

import pandas as pd  # noqa: E402
from build_author_work_mapping import _normalize_title  # noqa: E402

from analysis.gender.common import JUDGES, OUT, work_form  # noqa: E402
from core.management.commands.import_csv_data import _author_name  # noqa: E402
from core.bt import ELO_SCALE, fit  # noqa: E402
from core.models import Author, FittedRating, LLMMatchup, SystemPrompt, Work  # noqa: E402


def scope_games(content_type: str) -> dict[str, list[tuple[int, int, float]]]:
    prompts = {p.pk: p for p in SystemPrompt.objects.all()}
    games = defaultdict(list)
    qs = LLMMatchup.all_objects.filter(content_type=content_type).only(
        "item_a_id", "item_b_id", "score_a", "winner", "model_used", "system_prompt_id")
    for m in qs.iterator():
        g = (m.item_a_id, m.item_b_id, m.result_a)
        judge = JUDGES.get(m.model_used, m.model_used.split("/")[-1])
        p = prompts.get(m.system_prompt_id)
        if p is None or p.is_default:
            games["all"].append(g)
            games[judge].append(g)
        else:
            games[f"{judge}@{p.name}"].append(g)
    return games


def fit_table(content_type: str, ids: list[int]) -> pd.DataFrame:
    cols = {}
    for scope, games in sorted(scope_games(content_type).items()):
        f = fit(ids, games, with_se=True, prior=None)
        played = defaultdict(int)
        for a, b, _ in games:
            played[a] += 1
            played[b] += 1
        cols[f"r_{scope}"] = 1200 + ELO_SCALE * f.theta
        cols[f"se_{scope}"] = ELO_SCALE * f.se
        cols[f"g_{scope}"] = [played[i] for i in ids]
        print(f"  {content_type:6s} {scope:30s} {len(games):6,} games")
    df = pd.DataFrame(cols, index=pd.Index(ids, name="id"))
    published = dict(FittedRating.objects.filter(content_type=content_type, scope="all")
                     .values_list("item_id", "rating"))
    df["r_published"] = [published.get(i) for i in ids]
    return df


def work_genres() -> dict[tuple[str, str], str]:
    """(author name, lowercased title) -> genres string from data/works.csv, keyed as import_csv_data imports."""
    names = {row["author_id"]: _author_name(row) for row in csv.DictReader(open(REPO_ROOT / "data" / "authors.csv"))}
    out = {}
    for row in csv.DictReader(open(REPO_ROOT / "data" / "works.csv")):
        out.setdefault((names.get(row["author_id"]), row["title"].strip().lower()), row["genres"])
    return out


def main() -> None:
    meta = {row["viaf_id"]: row for row in csv.DictReader(open(REPO_ROOT / "data" / "authors.csv")) if row["viaf_id"]}
    rows = []
    for a in Author.objects.all():
        m = meta.get(a.viaf_id, {})
        rows.append(dict(
            id=a.pk, name=a.name, birth=a.birth_year, death=a.death_year, count=a.mlaib_record_count,
            mlaib_elo=a.mlaib_elo, heading=m.get("heading", ""), gender=m.get("gender", ""),
            viaf_gender=m.get("viaf_gender", ""), wikidata_gender=m.get("wikidata_gender", ""),
            nationality=m.get("nationality", ""), language=m.get("language", ""),
            occupations=m.get("occupations", ""), fields=m.get("fields_of_activity", ""),
            n_works=a.works.count(),
        ))
    authors = pd.DataFrame(rows).set_index("id")
    missing = (authors.gender == "").sum()
    if missing:
        print(f"WARNING: {missing} authors have no gender in data/authors.csv")
    authors = authors.join(fit_table("author", list(authors.index)))

    genres = work_genres()
    rows = []
    for w in Work.objects.select_related("author"):
        g = genres.get((w.author.name, w.title.lower()), "")
        rows.append(dict(id=w.pk, title=w.title, title_norm=_normalize_title(w.title), author_id=w.author_id,
                         pub=w.publication_year, form=w.form, count=w.mlaib_record_count, mlaib_elo=w.mlaib_elo,
                         genres=g, **{f"form_{k}": v for k, v in work_form(g).items()}))
    works = pd.DataFrame(rows).set_index("id")
    if missing := (works.genres == "").sum():
        print(f"WARNING: {missing} works have no genre tags in data/works.csv")
    works = works.join(authors[["name", "heading", "birth", "death", "gender", "count"]].rename(
        columns={"count": "author_count", "name": "author"}), on="author_id")
    works = works.join(fit_table("work", list(works.index)))

    OUT.mkdir(parents=True, exist_ok=True)
    authors.to_csv(OUT / "authors.csv")
    works.to_csv(OUT / "works.csv")
    print(f"{len(authors)} authors ({(authors.gender == 'female').sum()} women), "
          f"{len(works)} works ({(works.gender == 'female').sum()} by women) → {OUT}")


if __name__ == "__main__":
    main()
