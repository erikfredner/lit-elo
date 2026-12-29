"""Shared paths, loaders and helpers for the gender and birth-year analysis."""

from __future__ import annotations

import re
import sys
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
    "google/gemini-decision-1": "gemini",
}
SCOPES = ["all", *JUDGES.values()]       # pooled + each judge (default prompt)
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
    return "media" if _is_graphic(tag) else _head_class(tag)


def _head_class(tag: str) -> str:
    """genre_class by the tag's head noun alone, so comics tags get their form: "graphic memoir" is prose."""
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
    with any nonfiction autobiography, memoir, slave narrative, diary or letters tag, comics ones
    included: Are You My Mother? is "prose; graphic memoir", Walden "prose; autobiographical prose;
    essay", but an "autobiographical novel" tag doesn't count; NaN outside nonfiction),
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
        "life": float(any(_LIFE.search(t.lower()) for t in tags if _head_class(t) == "prose"))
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


ETHNICITY_CSV = REPO_ROOT / "data" / "author_ethnicity.csv"
ETHNICITY_EVIDENCE_CSV = REPO_ROOT / "data" / "author_ethnicity_evidence.csv"
NONWHITE = ["black", "native_american", "latino", "asian_american", "mena", "pacific_islander", "poc_unspecified"]
POC_GROUPS = ["black", "latino", "asian_american", "native_american", "mena"]   # with ranked authors
POC_HIGH = 0.9       # an author of color: some non-white group at this confidence
UNCERTAIN = 0.1      # max non-white confidence in [UNCERTAIN, POC_HIGH): left out of the main comparisons
GROUP_MIN = 0.5      # the threshold scripts/lookup_ethnicity.py reports groups at


def ethnicity(a: pd.DataFrame) -> pd.DataFrame:
    """Ethnic-group proxy from scripts/lookup_ethnicity.py, indexed like ``a`` (joined on MLAIB heading).

    Columns: conf_<group> and max_nonwhite (confidences); eth, one of "poc" (a non-white group at
    POC_HIGH or more), "uncertain" (max_nonwhite in [UNCERTAIN, POC_HIGH): Hillerman, Hearn, B. Traven,
    Saroyan, Nin...), "jewish" (Jewish at GROUP_MIN, not poc) or "white" (the rest: explicitly or
    presumably white); 0/1 flags poc, jew, wexp (white at GROUP_MIN: explicit evidence, not only
    presumed), one per POC_GROUPS group among poc authors (Silko is both native_american and latino),
    poc_web (poc with a Wikidata ethnic-group statement or a Wikipedia identity or descent category, so
    placed without the MLAIB) and poc_mlaib (poc with MLAIB evidence of strength GROUP_MIN or more);
    tag_share (share of the author's MLAIB records with a "by <non-white group>" tag).
    """
    e = pd.read_csv(ETHNICITY_CSV, keep_default_na=False).set_index("heading")
    conf = [c for c in e.columns if c.startswith("conf_")]
    e[conf + ["max_nonwhite"]] = e[conf + ["max_nonwhite"]].apply(pd.to_numeric)
    out = e.reindex(a.heading)[conf + ["max_nonwhite", "groups", "heritages", "mlaib_records"]].set_axis(a.index)
    mx = out.max_nonwhite
    out["eth"] = np.select([mx >= POC_HIGH, mx >= UNCERTAIN, out.conf_jewish >= GROUP_MIN],
                           ["poc", "uncertain", "jewish"], "white")
    out["poc"] = (out.eth == "poc").astype(int)
    out["jew"] = (out.eth == "jewish").astype(int)
    out["wexp"] = ((out.eth == "white") & (out.conf_white >= GROUP_MIN)).astype(int)
    for g in POC_GROUPS:
        out[g] = ((out[f"conf_{g}"] >= GROUP_MIN) & (out.poc == 1)).astype(int)

    ev = pd.read_csv(ETHNICITY_EVIDENCE_CSV, keep_default_na=False)
    ev = ev[ev.group.isin(NONWHITE)]
    web = ev[(ev.source == "wikidata") | ((ev.source == "wikipedia") & ev.kind.isin(["identity", "descent"]))]
    mlaib = ev[ev.source == "mlaib"].assign(strength=lambda x: x.strength.astype(float))
    mlaib = mlaib.groupby("heading").strength.agg(lambda s: 1 - np.prod(1 - s.values))
    out["poc_web"] = (a.heading.isin(web.heading).values & (out.poc == 1)).astype(int)
    out["poc_mlaib"] = ((a.heading.map(mlaib).fillna(0) >= GROUP_MIN).values & (out.poc == 1)).astype(int)

    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from lookup_ethnicity import NONWHITE as NW
    from lookup_ethnicity import load_scan, match_names
    scan = load_scan()
    share = {}
    for h in a.heading:
        rows = scan.get(h, [])
        total = sum(n for _, _, n in rows)
        tagged = sum(n for tags, _, n in rows
                     if any(g in NW for t in tags for _, g in (match_names(t, whole=False) or ())))
        share[h] = tagged / total if total else np.nan
    out["tag_share"] = a.heading.map(share).values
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


def counts_since(a: pd.DataFrame, w: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Copies of ``load()``'s tables whose MLAIB counts are the records dated ``year`` or later.

    For authors and works alike: ``count``/``ln``, and the works' ``author_count``/``aln``. The MLAIB indexes
    individual works almost only from 1981 on, so all-years author counts set authors against older
    scholarship than their works. Undated records drop out. The all-years values stay as ``count_all``,
    ``ln_all`` and (works) ``aln_all``.
    """
    a, w = a.copy(), w.copy()
    w["aln_all"] = w["aln"]
    for d, M in [(a, author_year_matrix(a)), (w, work_year_matrix(w))]:
        d["count_all"], d["ln_all"] = d["count"], d["ln"]
        d["count"] = era_sum(M, year, 9999).astype(int)
        d["ln"] = np.log(d["count"])
    if (a["count"] == 0).any() or (w["count"] == 0).any():
        raise ValueError(f"some items have no MLAIB records from {year} on")
    w["author_count"] = w.author_id.map(a["count"])
    w["aln"] = np.log(w.author_count)
    return a, w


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
