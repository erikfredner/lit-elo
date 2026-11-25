"""Shared paths, loaders and helpers for the gender and birth-year analysis."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "data" / "analysis" / "gender"

# Judge slug -> short scope name used in column names (r_<scope>, se_<scope>, g_<scope>).
JUDGES = {
    "anthropic/claude-haiku-5.5": "haiku",
    "openai/gpt-6-luna": "luna",
    "deepseek/deepseek-v4.1-flash-1017": "deepseek",
    "typesafe/jev-1.14": "jev",
}
SCOPES = ["all", "haiku", "luna", "deepseek", "jev"]       # pooled + each judge (default prompt)
PROMPTS = ["jev", "jev@professor-retest", "jev@plain", "jev@literary-canon", "jev@american-literary-canon"]
FORMS = ["novel", "short story", "prose", "poetry", "drama", "autobiography"]
FIRST_YEAR = 1926   # earliest MLAIB year directory; "0000" and "1000" hold undated records

GENRE_FIELDS = "science fiction|fantasy|detective|mystery|speculative|horror|romance|thriller|western|comic"
LITERARY_OCCUPATIONS = ("author|novelist|poet|dramatist|playwright|writer|essayist|screenwriter|short story|"
                        "critic|lyricist|journalist|editor|translator|biographer|humorist")


# Form classes for MLAIB genre tags ("science fiction novel", "philosophical prose", "prose poem"),
# assigned by the tag's last word. "prose" is MLAIB's term for nonfiction prose; "media" is screen,
# comics and song.
FORM_CLASSES = ["fiction", "poetry", "drama", "prose", "media"]
_HEAD_NOUNS = {
    "fiction": "novel novels story stories fiction novella novellas romance bildungsroman tale tales fable fables "
               "cyberpunk metanovel thriller western",
    "poetry": "poetry poem poems sonnet sonnets elegy haiku verse ode odes ballad hymn hymns lyric epic villanelle "
              "epigram epigrams sestina ghazal limerick",
    "drama": "drama dramas play plays theater theatre tragedy comedy melodrama monodrama masque pageant monologue "
             "farce vaudeville",
    "prose": "prose essay essays autobiography autobiographies memoir memoirs letters letter diary diaries notebooks "
             "notebook journal journals criticism review reviews biography biographies speeches speech sermons sermon "
             "lecture lectures oration narrative narratives literature historiography journalism periodicals "
             "newspapers magazines pamphlet pamphlets nonfiction reportage reporting treatise manifesto interview "
             "interviews history",
    "media": "film films screenplay screenplays television song songs lyrics music composition painting paintings "
             "illustration illustrations photography photographs cartoons cartoon strip comics opera libretto art "
             "sculpture video games",
}
_HEAD_NOUNS = {word: c for c, words in _HEAD_NOUNS.items() for word in words.split()}
_FALLBACK = [("poetry", r"poe|georgic"), ("drama", r"drama|comedy|theater|theatre"),
             ("fiction", r"novel|fiction|roman|thriller"),
             ("prose", r"sketch|editorial|book|article|eulogy|aphorism|jeremiad|tract|advice|guide|column")]
POPULAR_GENRES = re.compile(r"science fiction|fantasy|detective|mystery|horror|crime|thriller|spy|romance novel|"
                            r"popular|western|dime novel|pulp|hard-boiled|cyberpunk")
# Work.form -> class; "life" (autobiography) is kept apart from other nonfiction prose.
WORK_FORMS = {"novel": "fiction", "short story": "fiction", "fiction": "fiction", "poetry": "poetry",
              "drama": "drama", "prose": "prose", "criticism": "prose", "biography": "prose",
              "autobiography": "life", "film": "media"}
# Form-specific occupations (VIAF occupations and fields of activity, Wikidata P106), lowercased.
OCCUPATION_FORMS = {
    "fiction": r"novelist|short story|fiction writer|\bfiction\b|\bnovels\b",
    "poetry": r"poet",
    "drama": r"playwright|dramatist|\bdrama\b|playwriting",
    "nonfiction": r"essayist|autobiograph|memoirist|diarist|biographer|non-?fiction|\bessays\b",
    "screen": r"screenwriter|screenplays|motion picture plays|television authorship|lyricist|songwriter|comics|"
              r"cartoonist",
}


def genre_class(tag: str) -> str:
    """Form class of one MLAIB genre tag (see FORM_CLASSES), or "other" (e.g. "translation")."""
    if _is_graphic(tag):
        return "media"
    tag = re.sub(r"<[^>]+>", "", tag).strip().lower()
    words = tag.split()
    if not words:
        return "other"
    if words[-1] == "cycle" and len(words) > 1:
        return {"poetic": "poetry", "song": "media"}.get(words[0], "fiction")
    if words[-1] in _HEAD_NOUNS:
        return _HEAD_NOUNS[words[-1]]
    return next((c for c, pat in _FALLBACK if re.search(pat, tag)), "other")


WORK_GROUPS = ["prose", "poetry", "drama", "other"]
_GROUP = {"fiction": "prose", "prose": "prose", "poetry": "poetry", "drama": "drama", "media": "other"}
_SHORT = re.compile(r"\bstor(y|ies)\b|\btales?\b|\bfables?\b|\bsketch(es)?\b")
_LIFE = re.compile(r"autobiograph|memoir|slave narrative|captivity narrative|\bdiar(y|ies)\b|\bjournals?\b|"
                   r"\bletters\b|life writing")


def _is_graphic(tag: str) -> bool:
    tag = re.sub(r"<[^>]+>", "", tag).strip().lower()
    return tag.startswith("graphic ") or tag in ("comic strip", "comic book", "comic books", "comics", "manga")


def work_form(genres: str) -> dict:
    """Form of one work from its MLAIB genre tags (data/works.csv ``genres``: up to five, most cited first).

    The work takes the class of its most cited tag that names a form, skipping tags like
    "translation" (so Cathay is poetry); other tags are mostly records about adaptations or
    scholarship spanning forms (Of Mice and Men's "drama"). Keys: group (WORK_GROUPS: fiction and
    nonfiction prose are "prose", screen, libretto and song are "other"; "" if no tag names a form),
    mode ("fiction" or "nonfiction" for prose, else ""), short (prose fiction whose deciding tag
    is a story, tale, fable or sketch rather than a novel; NaN outside prose fiction), life (nonfiction
    with any autobiography, memoir, slave narrative, diary or letters tag: Fun Home is "prose; graphic
    memoir", Walden "prose; autobiographical prose; essay"; NaN outside nonfiction),
    graphic (any comics tag: Maus is prose fiction and Fun Home nonfiction, both graphic) and
    popular (any popular-genre tag, see POPULAR_GENRES).
    """
    tags = [t for t in genres.split(";") if t.strip()]
    deciding = next(((t, genre_class(t)) for t in tags if genre_class(t) != "other"), None)
    tag, cls = deciding or ("", "")
    clean = re.sub(r"<[^>]+>", "", tag).strip().lower()
    mode = {"fiction": "fiction", "prose": "nonfiction"}.get(cls, "")
    return {
        "group": _GROUP.get(cls, ""),
        "mode": mode,
        "short": float(bool(_SHORT.search(clean)) and "novel" not in clean) if mode == "fiction" else np.nan,
        "life": float(any(_LIFE.search(t.lower()) for t in tags if genre_class(t) == "prose"))
        if mode == "nonfiction" else np.nan,
        "graphic": int(any(_is_graphic(t) for t in tags)),
        "popular": int(bool(POPULAR_GENRES.search(genres.lower()))),
    }


def form_profile(a: pd.DataFrame) -> pd.DataFrame:
    """Each author's MLAIB scholarship by form, indexed like ``a``.

    A record is split equally among the form classes its genre tags name (a record tagged
    "poetry; prose" counts half to each), so an author who wrote in several forms, like Emerson,
    gets shares rather than one label. Columns: s_<class> (share of genre-tagged records),
    s_popular (share with a popular-genre tag such as science fiction or detective), tagged,
    tag_rate (tagged / all records), primary (the class with a share of at least 60%, else
    "mixed") and mix (1 minus the largest share).
    """
    g = pd.read_csv(OUT / "mlaib_author_genres.csv", keep_default_na=False)
    rows = []
    for heading, tags, n in g[g.heading.isin(a.heading)].itertuples(index=False):
        classes = {genre_class(t) for t in tags.split(";") if t} - {"other"}
        row = {"heading": heading, "records": n, "tagged": n if classes else 0,
               "popular": n if POPULAR_GENRES.search(tags) else 0}
        row.update({c: n / len(classes) for c in classes})
        rows.append(row)
    p = pd.DataFrame(rows).fillna(0).groupby("heading").sum()
    out = pd.DataFrame(index=p.index)
    for c in FORM_CLASSES + ["popular"]:
        out[f"s_{c}"] = p[c] / p.tagged.replace(0, np.nan)
    out["tagged"] = p.tagged
    out["tag_rate"] = p.tagged / p.records
    shares = out[[f"s_{c}" for c in FORM_CLASSES]]
    out["primary"] = np.where(shares.max(axis=1) >= 0.6, shares.idxmax(axis=1).str[2:], "mixed")
    out["mix"] = 1 - shares.max(axis=1)
    return out.reindex(a.heading).set_axis(a.index)


def occupations(a: pd.DataFrame) -> pd.DataFrame:
    """Form-specific occupation flags (viaf_<form>, wd_<form>, any_<form>) and the lowercased
    Wikidata occupations (``wd``), indexed like ``a``."""
    o = pd.read_csv(OUT / "wikidata_occupations.csv")
    out = pd.DataFrame(index=a.index)
    out["wd"] = a.heading.map(o.groupby("heading").occupation.agg(lambda s: "; ".join(s.str.lower()))).fillna("")
    viaf = (a.occupations.fillna("") + "; " + a.fields.fillna("")).str.lower()
    for form, pat in OCCUPATION_FORMS.items():
        out[f"viaf_{form}"] = viaf.str.contains(pat).astype(int)
        out[f"wd_{form}"] = out.wd.str.contains(pat).astype(int)
        out[f"any_{form}"] = out[f"viaf_{form}"] | out[f"wd_{form}"]
    return out


def R(scope: str) -> str:
    """Formula term for a scope's rating column (names like r_jev@plain need quoting)."""
    return f"Q('r_{scope}')"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Authors and works tables from build_dataset.py, with derived columns."""
    a = pd.read_csv(OUT / "authors.csv", index_col="id")
    w = pd.read_csv(OUT / "works.csv", index_col="id")
    for d in (a, w):
        d["ln"] = np.log(d["count"])                     # log MLAIB record count
        d["fem"] = (d.gender == "female").astype(int)
        d["bc"] = (d.birth - 1900) / 50                  # author birth, centered on 1900, per 50 years
    w["pc"] = (w.pub - 1950) / 50
    w["aln"] = np.log(w.author_count)
    w["form2"] = w.form.where(w.form.isin(FORMS), "other")
    occ = a.occupations.fillna("").str.lower()
    a["genre"] = a.fields.fillna("").str.lower().str.contains(GENRE_FIELDS).astype(int)
    a["nonlit"] = ((occ != "") & ~occ.str.contains(LITERARY_OCCUPATIONS)).astype(int)
    a["poet"] = occ.str.contains("poet").astype(int)
    a["alive"] = a.death.isna().astype(int)
    return a, w


def year_totals() -> pd.Series:
    """American-literature author-records per MLAIB year (all headings): the volume used for weighting."""
    y = pd.read_csv(OUT / "mlaib_author_years.csv")
    return y[y.year >= FIRST_YEAR].groupby("year").n.sum()


def author_year_matrix(a: pd.DataFrame) -> pd.DataFrame:
    """Records per (author, MLAIB year), indexed like ``a``."""
    y = pd.read_csv(OUT / "mlaib_author_years.csv")
    y = y[(y.year >= FIRST_YEAR) & y.heading.isin(a.heading)]
    M = y.pivot_table(index="heading", columns="year", values="n", aggfunc="sum", fill_value=0)
    M = M.reindex(a.heading).fillna(0)
    M.index = a.index
    return M


def work_year_matrix(w: pd.DataFrame) -> pd.DataFrame:
    """Records per (work, MLAIB year), indexed like ``w``; matched on (author heading, normalized title)."""
    y = pd.read_csv(OUT / "mlaib_work_years.csv")
    y = y[y.year >= FIRST_YEAR].merge(w.reset_index()[["id", "heading", "title_norm"]], on=["heading", "title_norm"])
    M = y.pivot_table(index="id", columns="year", values="n", aggfunc="sum", fill_value=0)
    return M.reindex(w.index).fillna(0)


def era_sum(M: pd.DataFrame, lo: int, hi: int) -> pd.Series:
    return M[[c for c in M.columns if lo <= c <= hi]].sum(axis=1)


def weighted_log(M: pd.DataFrame, totals: pd.Series, alpha: float) -> np.ndarray:
    """log sum_y n_y * total_y^-alpha: alpha 0 is the raw count, 1 weights each year's scholarship equally."""
    return np.log((M.values * totals.reindex(M.columns).values ** -alpha).sum(axis=1))


def best_alpha(M, totals, y, grid=np.linspace(0, 1.2, 13)) -> tuple[float, float, dict[float, float]]:
    """Weighting whose cubic fit to ``y`` has the highest R^2. Returns (alpha, R^2, {alpha: R^2})."""
    r2s = {}
    for al in grid:
        x = weighted_log(M, totals, al)
        X = np.c_[np.ones(len(x)), x, x**2, x**3]
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r2s[round(float(al), 2)] = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    al = max(r2s, key=r2s.get)
    return al, r2s[al], r2s


def ols(formula: str, d: pd.DataFrame, cluster: str | None = None):
    """OLS with HC3 standard errors, or clustered on ``cluster``."""
    m = smf.ols(formula, d)
    if cluster:
        return m.fit(cov_type="cluster", cov_kwds={"groups": d[cluster]})
    return m.fit(cov_type="HC3")


def resid(d: pd.DataFrame, scope: str, rhs: str = "bs(ln, df=5)") -> pd.Series:
    """A scope's rating minus what ``rhs`` (MLAIB by default) predicts."""
    return smf.ols(f"{R(scope)} ~ {rhs}", d).fit().resid


def fmt(r, term: str) -> str:
    lo, hi = r.conf_int().loc[term]
    return f"{r.params[term]:+6.0f} [{lo:+.0f}, {hi:+.0f}] p={r.pvalues[term]:.2g}"


def head(title: str) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
