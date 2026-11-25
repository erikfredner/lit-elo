"""Shared paths, loaders and helpers for the gender and birth-year analysis."""

from __future__ import annotations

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
