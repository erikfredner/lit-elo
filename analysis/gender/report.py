"""How LLM rankings of authors and works differ from MLAIB by author gender and birth year.

Prints the tables behind each finding, in the order of the write-up:

  works        1. works by women against their MLAIB attention
  birth        2. birth year: do LLMs favor recently born authors?
  eras         3. women authors against each era of MLAIB scholarship
  judges       4. differences between judges, and between Jev's prompts
  interaction  5. birth year x gender
  adjacent     6. genre fiction, non-literary figures, poets, living authors, biggest movers

Ratings are the zero-prior Bradley–Terry fits from build_dataset.py, in Elo
points (the pooled ratings have an SD of about 520; +100 Elo is a 64%
head-to-head win rate). An effect "against MLAIB" is the coefficient in an OLS
of a judge's rating on log MLAIB count (a spline) plus covariates, with HC3
standard errors for authors and errors clustered by author for works.

Usage:
    uv run --group analysis python analysis/gender/report.py              # every section
    uv run --group analysis python analysis/gender/report.py works eras   # some
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.gender.common import (  # noqa: E402
    PROMPTS, SCOPES, R, author_year_matrix, best_alpha, era_sum, fmt, head, load, ols, resid,
    weighted_log, work_year_matrix, year_totals,
)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

COHORTS = [1500, 1800, 1850, 1880, 1910, 1930, 1945, 1960, 2010]
ERAS = [("to 1969", 1926, 1969), ("1970-89", 1970, 1989), ("1990-2009", 1990, 2009), ("2010-22", 2010, 2022)]
CUBIC = "ln + I(ln**2) + I(ln**3) + fem + bc + I(bc**2)"


def topk_share(df: pd.DataFrame, ks: list[int]) -> pd.DataFrame:
    rows = []
    for k in ks:
        row = {"k": k, "MLAIB": df.nlargest(k, "count").fem.mean()}
        row.update({s: df.nlargest(k, f"r_{s}").fem.mean() for s in SCOPES})
        rows.append(row)
    return pd.DataFrame(rows).set_index("k").round(3)


def with_weighted(a: pd.DataFrame) -> pd.DataFrame:
    """Authors with birth years, plus MLAIB counts weighted by year volume (alpha 0.6 and 1.0)."""
    d = a.dropna(subset=["birth"]).copy()
    M, tot = author_year_matrix(a).loc[d.index], year_totals()
    d["m06"], d["m10"] = weighted_log(M, tot, 0.6), weighted_log(M, tot, 1.0)
    return d


# ── 1 ──────────────────────────────────────────────────────────────────────────

def works(a, w):
    head("1. Works by women against their MLAIB attention")
    print("Same work-level MLAIB count (rating ~ ln + fem), all works:")
    for s in SCOPES:
        print(f"  {s:9s} {fmt(ols(f'{R(s)} ~ ln + fem', w, 'author_id'), 'fem')}")

    d = w.join(a[[f"r_{s}" for s in SCOPES]].add_prefix("au_"), on="author_id").dropna(subset=["birth", "pub"])
    print(f"\nAdding controls (pooled; {len(d)} works with an author birth year and a publication year):")
    ladder = [("work MLAIB", "ln + fem"), ("+ author MLAIB", "ln + aln + fem"),
              ("+ publication year", "ln + aln + fem + bs(pub, df=4)"),
              ("+ form", "ln + aln + fem + bs(pub, df=4) + C(form2)"),
              ("+ author's LLM rating", "ln + aln + fem + bs(pub, df=4) + C(form2) + au_r_all")]
    for label, rhs in ladder:
        r = ols(f"r_all ~ {rhs}", d, "author_id")
        print(f"  {label:22s} {fmt(r, 'fem')}  R2={r.rsquared:.2f}")
    print("\nPer judge, all controls | also holding the author's rating from that judge fixed:")
    rhs = "ln + aln + fem + bs(pub, df=4) + C(form2)"
    for s in SCOPES:
        r, r2 = ols(f"{R(s)} ~ {rhs}", d, "author_id"), ols(f"{R(s)} ~ {rhs} + Q('au_r_{s}')", d, "author_id")
        print(f"  {s:9s} {fmt(r, 'fem')} | {fmt(r2, 'fem')}")

    print("\nShare of works by women in each top k:")
    print(topk_share(w, [25, 50, 100, 200, len(w)]))

    print("\nRobustness (pooled; ln + aln + form + fem):")
    series = w.title.str.contains("series|trilogy|saga|novels|cycle|quartet", case=False)
    n_works = w.groupby("author_id").title.transform("size")
    for label, sub, rhs in [
        ("all works", w, None), ("without series/trilogy/cycle titles", w[~series], None),
        ("published by 1990", w[w.pub <= 1990], None), ("published by 1945", w[w.pub <= 1945], None),
        ("authors with 3+ works in the set", w[n_works >= 3], None),
        ("novels only", w[w.form == "novel"], "ln + aln + fem"),
        ("top half by author MLAIB", w[w.aln >= w.aln.median()], None),
        ("work rating minus author rating", w.assign(r_all=w.r_all - w.author_id.map(a.r_all)), None),
    ]:
        r = ols(f"r_all ~ {rhs or 'ln + aln + C(form2) + fem'}", sub, "author_id")
        print(f"  {label:38s} n={len(sub):5d} {fmt(r, 'fem')}")

    print("\nWhere works come from: share of each gender's works by author-MLAIB quartile")
    q = pd.qcut(w.aln, 4, labels=["bottom", "2nd", "3rd", "top"])
    print(pd.crosstab(q, w.gender, normalize="columns").round(3))

    M = work_year_matrix(w)
    print("\nWork-level MLAIB mentions by era (share of each gender's total):")
    by_era = pd.DataFrame({lab: era_sum(M, lo, hi) for lab, lo, hi in ERAS})
    by_gender = by_era.groupby(w.gender).sum()
    print(by_gender.div(by_gender.sum(axis=1), axis=0).round(3))
    print("Against each era's work-level count (bs(m) + aln + form + fem):")
    for lab, _, _ in ERAS:
        w["m"] = np.log1p(by_era[lab])
        rs = {s: ols(f"{R(s)} ~ bs(m, df=4) + aln + C(form2) + fem", w, "author_id") for s in SCOPES}
        print(f"  {lab:10s}", "  ".join(f"{s}={r.params.fem:+.0f}({r.pvalues.fem:.1g})" for s, r in rs.items()))
    tot = year_totals()
    print("Against volume-weighted work counts (alpha 1):")
    w["mn"] = weighted_log(M, tot, 1.0)
    for s in SCOPES:
        print(f"  {s:9s} {fmt(ols(f'{R(s)} ~ bs(mn, df=5) + aln + C(form2) + fem', w, 'author_id'), 'fem')}")

    print("\nJev's prompts (ln + aln + fem + bs(pub)):")
    for s in PROMPTS:
        print(f"  {s:30s} {fmt(ols(f'{R(s)} ~ ln + aln + fem + bs(pub, df=4)', d, 'author_id'), 'fem')}")


# ── 2 ──────────────────────────────────────────────────────────────────────────

def birth(a, w):
    head("2. Birth year: do LLMs favor recently born authors?")
    d = with_weighted(a)
    print("Linear birth effect per 50 years (rating ~ ln + fem + birth):")
    for s in SCOPES:
        print(f"  {s:9s} {fmt(ols(f'{R(s)} ~ ln + fem + bc', d), 'bc')}")

    print("\nMean gap to MLAIB (rating minus spline(ln) prediction) by birth cohort:")
    coh = pd.cut(d.birth, COHORTS)
    t = pd.DataFrame({s: resid(d, s).groupby(coh, observed=True).mean() for s in SCOPES}).round(0)
    t["n"] = coh.value_counts().sort_index()
    print(t)

    print("\nLiving authors, beyond birth year (bs(ln) + bs(birth) + alive + fem):")
    for s in SCOPES:
        print(f"  {s:9s} {fmt(ols(f'{R(s)} ~ bs(ln, df=5) + bs(birth, df=4) + alive + fem', d), 'alive')}")

    tot = year_totals()
    print("\nMLAIB volume: American-lit author-records per year, by decade (mean):")
    print("  " + "  ".join(f"{dec}s:{tot[(tot.index >= dec) & (tot.index < dec + 10)].mean():,.0f}"
                           for dec in range(1930, 2030, 10)))
    print("\nBirth effect per 50 years once each year's records are down-weighted by its volume:")
    M = author_year_matrix(a).loc[d.index]
    for s in SCOPES:
        al, r2, r2s = best_alpha(M, tot, d[f"r_{s}"].values)
        d["mb"] = weighted_log(M, tot, al)
        r1, rb = ols(f"{R(s)} ~ bs(m10, df=5) + bc + fem", d), ols(f"{R(s)} ~ bs(mb, df=5) + bc + fem", d)
        print(f"  {s:9s} alpha 1: {fmt(r1, 'bc')} | best alpha {al:.1f} (R2 {r2:.3f}; raw {r2s[0.0]:.3f}, "
              f"alpha 1 {r2s[1.0]:.3f}): {fmt(rb, 'bc')}")

    print("\nJev's prompts: birth effect per 50 years (bs(ln) + bc), and gap by cohort:")
    for s in PROMPTS:
        print(f"  {s:30s} {fmt(ols(f'{R(s)} ~ bs(ln, df=5) + bc', d), 'bc')}")
    coh = pd.cut(d.birth, [1500, 1800, 1850, 1910, 1945, 1960, 2010])
    print(pd.DataFrame({s.replace("jev@", "").replace("jev", "professor"): resid(d, s).groupby(coh, observed=True)
                        .mean() for s in PROMPTS}).round(0))


# ── 3 ──────────────────────────────────────────────────────────────────────────

def eras(a, w):
    head("3. Women authors against each era of MLAIB scholarship")
    d = with_weighted(a)
    print("Against raw MLAIB totals (cubic ln + quadratic birth + fem):")
    for s in SCOPES:
        print(f"  {s:9s} {fmt(ols(f'{R(s)} ~ {CUBIC}', d), 'fem')}")
    print("Reverse regression (ln ~ bs(rating) + bs(birth) + fem; women's MLAIB count given their LLM rating):")
    for s in SCOPES:
        r = ols(f"ln ~ bs({R(s)}, df=5) + fem + bs(birth, df=4)", d)
        print(f"  {s:9s} {r.params.fem:+.3f} log-records p={r.pvalues.fem:.2g}")
    print("\nShare of women in each top k (authors):")
    print(topk_share(a, [25, 50, 100, 200, len(a)]))

    M = author_year_matrix(a)
    by_era = pd.DataFrame({lab: era_sum(M, lo, hi) for lab, lo, hi in ERAS})
    by_gender = by_era.groupby(a.gender).sum()
    print("\nMLAIB records by era (share of each gender's total):")
    print(by_gender.div(by_gender.sum(axis=1), axis=0).round(3))

    print("\nAgainst each era's count (bs(m) + bs(birth) + fem):")
    for lab, _, _ in ERAS:
        d["m"] = np.log1p(by_era.loc[d.index, lab])
        rs = {s: ols(f"{R(s)} ~ bs(m, df=4) + bs(birth, df=4) + fem", d) for s in SCOPES}
        print(f"  {lab:10s}", "  ".join(f"{s}={r.params.fem:+.0f}({r.pvalues.fem:.1g})" for s, r in rs.items()))

    old = d[d.birth < 1900].copy()
    Mo = M.loc[old.index]
    print(f"\nDecade by decade, authors born before 1900 (n={len(old)}; studied in every decade):")
    rows = []
    for dec in range(1930, 2030, 10):
        n = era_sum(Mo, dec, dec + 9)
        old["m"] = np.log1p(n)
        row = {"decade": f"{dec}s", "women's share of records": (n * old.fem).sum() / n.sum()}
        for s in SCOPES:
            r = ols(f"{R(s)} ~ m + I(m**2) + bc + fem", old)
            row[f"rho {s}"] = old[f"r_{s}"].corr(old.m, method="spearman")
            row[s] = f"{r.params.fem:+.0f} ({r.pvalues.fem:.1g})"
        rows.append(row)
    t = pd.DataFrame(rows).set_index("decade")
    print(t[["women's share of records"] + [f"rho {s}" for s in SCOPES]].round(3))
    print("Women's gap (Elo, p) against that decade's scholarship:")
    print(t[SCOPES])

    print("\nAgainst volume-weighted MLAIB (bs(m) + bc + fem):")
    for s in SCOPES:
        print(f"  {s:9s} alpha 0.6: {fmt(ols(f'{R(s)} ~ bs(m06, df=5) + bc + fem', d), 'fem')}   "
              f"alpha 1: {fmt(ols(f'{R(s)} ~ bs(m10, df=5) + bc + fem', d), 'fem')}")


# ── 4 ──────────────────────────────────────────────────────────────────────────

def judges(a, w, draws: int = 2000):
    head("4. Differences between judges, and between Jev's prompts")
    d = a.dropna(subset=["birth"]).reset_index()
    X = np.c_[np.ones(len(d)), d.ln, d.ln ** 2, d.ln ** 3, d.fem, d.bc, d.bc ** 2]

    def coefs(idx):
        out = {}
        for s in SCOPES:
            y = d[f"r_{s}"].values[idx]
            b = np.linalg.lstsq(X[idx], y, rcond=None)[0][4]
            out[s] = (b, b / y.std())          # Elo, and SDs of that judge's ratings
        return out

    rng = np.random.default_rng(0)
    base = coefs(np.arange(len(d)))
    boot = [coefs(rng.integers(0, len(d), len(d))) for _ in range(draws)]
    print(f"Women's gap against raw MLAIB ({CUBIC}); 95% CI from {draws} bootstrap resamples of authors:")
    for s in SCOPES:
        raw, std = np.array([x[s][0] for x in boot]), np.array([x[s][1] for x in boot])
        print(f"  {s:9s} {base[s][0]:+6.1f} Elo [{np.percentile(raw, 2.5):+.0f}, {np.percentile(raw, 97.5):+.0f}]"
              f"   {base[s][1]:+.3f} SD [{np.percentile(std, 2.5):+.3f}, {np.percentile(std, 97.5):+.3f}]")
    judges_ = SCOPES[1:]
    print("Pairwise differences (SD units, 95% CI):")
    for i, j1 in enumerate(judges_):
        for j2 in judges_[i + 1:]:
            diff = np.array([x[j1][1] - x[j2][1] for x in boot])
            print(f"  {j1}-{j2}: {base[j1][1] - base[j2][1]:+.3f} "
                  f"[{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]")
    eff = np.array([base[j][1] for j in judges_])
    B = np.array([[x[j][1] for j in judges_] for x in boot])
    C = np.array([[1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1]])
    W = (C @ eff) @ np.linalg.solve(np.cov((B @ C.T).T), C @ eff)
    print(f"All four judges share one gap: chi2(3)={W:.1f}, p={chi2.sf(W, 3):.2g}")

    print("\nWith genre-fiction, non-literary, poet and living flags (bs(ln) + bs(birth) + flags + fem):")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ bs(ln, df=5) + bs(birth, df=4) + genre + nonlit + poet + alive + fem", d)
        print(f"  {s:9s} {fmt(r, 'fem')}")

    rhs = "bs(ln, df=5) + bs(birth, df=4)"
    d["diff"] = resid(d, "deepseek", rhs) - resid(d, "luna", rhs)
    x = d.sort_values("diff")
    print("\nDeepSeek minus Luna, each against MLAIB + birth:")
    print("  DeepSeek higher: " + "; ".join(f"{n} [{g[0]}] {v:+.0f}" for n, g, v in
                                            x.tail(15)[["name", "gender", "diff"]].values[::-1]))
    print("  DeepSeek lower:  " + "; ".join(f"{n} [{g[0]}] {v:+.0f}" for n, g, v in
                                            x.head(15)[["name", "gender", "diff"]].values))
    print(f"  women among the 50 DeepSeek rates most above Luna: {x.tail(50).fem.mean():.0%}; "
          f"most below: {x.head(50).fem.mean():.0%}")

    print("\nJev's prompts, women's gap: authors (cubic spec) | works (ln + aln + fem + bs(pub)):")
    wd = w.dropna(subset=["birth", "pub"])
    for s in PROMPTS:
        print(f"  {s:30s} {fmt(ols(f'{R(s)} ~ {CUBIC}', d), 'fem')} | "
              f"{fmt(ols(f'{R(s)} ~ ln + aln + fem + bs(pub, df=4)', wd, 'author_id'), 'fem')}")
    print(f"Retest of the professor prompt: r={a.r_jev.corr(a['r_jev@professor-retest']):.3f} (authors), "
          f"{w.r_jev.corr(w['r_jev@professor-retest']):.3f} (works)")


# ── 5 ──────────────────────────────────────────────────────────────────────────

def interaction(a, w):
    head("5. Birth year x gender")
    d = with_weighted(a)
    d["coh"] = pd.cut(d.birth, COHORTS)
    d["late"] = (d.birth >= 1930).astype(int)
    print("Joint test of cohort x gender terms, against raw MLAIB (bs(ln) + C(cohort)*fem):")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ bs(ln, df=5) + C(coh)*fem", d)
        terms = [k for k, n in enumerate(r.params.index) if n.endswith(":fem")]
        Rm = np.zeros((len(terms), len(r.params)))
        Rm[np.arange(len(terms)), terms] = 1
        print(f"  {s:9s} p={float(r.wald_test(Rm, scalar=True).pvalue):.2f}")
    for base, label in [("ln", "raw MLAIB"), ("m06", "weighted, alpha 0.6"), ("m10", "weighted, alpha 1")]:
        print(f"\nAgainst {label}: fem x birth per 50 years | women's gap born before / from 1930:")
        for s in SCOPES:
            r = ols(f"{R(s)} ~ bs({base}, df=5) + bs(birth, df=4) + fem*bc", d)
            r2 = ols(f"{R(s)} ~ bs({base}, df=5) + bs(birth, df=4) + fem*late", d)
            print(f"  {s:9s} {fmt(r, 'fem:bc')} | {r2.params.fem:+.0f} / "
                  f"{r2.params.fem + r2.params['fem:late']:+.0f} (difference p={r2.pvalues['fem:late']:.2f})")
    print("\nGap by cohort and gender, pooled, against weighted MLAIB (alpha 0.6):")
    res = resid(d, "all", "bs(m06, df=5)")
    coh = pd.cut(d.birth, [1500, 1850, 1880, 1910, 1930, 1945, 1960, 2010])
    print(res.groupby([coh, d.gender], observed=True).agg(["mean", "sem", "count"]).round(0).unstack())

    print("\nWorks: fem x publication year per 50 years (ln + aln + form + fem*pub):")
    wd = w.dropna(subset=["pub"])
    for s in SCOPES:
        r = ols(f"{R(s)} ~ ln + aln + C(form2) + fem*pc", wd, "author_id")
        print(f"  {s:9s} gap at 1950 {r.params.fem:+.0f}; interaction {fmt(r, 'fem:pc')}")


# ── 6 ──────────────────────────────────────────────────────────────────────────

def adjacent(a, w):
    head("6. Genre fiction, non-literary figures, poets, living authors, biggest movers")
    d = a.dropna(subset=["birth"]).copy()
    print(f"Flags: genre fiction n={d.genre.sum()}, non-literary n={d.nonlit.sum()}, poets n={d.poet.sum()}, "
          f"living n={d.alive.sum()}  (from VIAF fields and occupations; 102 authors have no occupations)")
    print("Coefficients (bs(ln) + bs(birth) + flags + fem):")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ bs(ln, df=5) + bs(birth, df=4) + genre + nonlit + poet + alive + fem", d)
        print(f"  {s:9s} " + "  ".join(f"{t}={r.params[t]:+.0f}({r.pvalues[t]:.1g})"
                                       for t in ["genre", "nonlit", "poet", "alive"]))

    d["res"] = resid(d, "all", "bs(ln, df=5) + bs(birth, df=4)")
    print("\nAuthors furthest from MLAIB + birth year (pooled):")
    for g in ["female", "male"]:
        x = d[d.gender == g].sort_values("res")
        print(f"  {g} up:   " + "; ".join(f"{n} ({b:.0f}) {v:+.0f}" for n, b, v in
                                          x.tail(12)[["name", "birth", "res"]].values[::-1]))
        print(f"  {g} down: " + "; ".join(f"{n} ({b:.0f}) {v:+.0f}" for n, b, v in
                                          x.head(12)[["name", "birth", "res"]].values))
    w = w.assign(res=resid(w, "all"))
    print("\nWorks furthest from their MLAIB count (pooled):")
    for g in ["female", "male"]:
        x = w[w.gender == g].sort_values("res")
        print(f"  {g} up:   " + "; ".join(f"{t} ({au}) {v:+.0f}" for t, au, v in
                                          x.tail(10)[["title", "author", "res"]].values[::-1]))
        print(f"  {g} down: " + "; ".join(f"{t} ({au}) {v:+.0f}" for t, au, v in
                                          x.head(10)[["title", "author", "res"]].values))


SECTIONS = {"works": works, "birth": birth, "eras": eras, "judges": judges,
            "interaction": interaction, "adjacent": adjacent}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sections", nargs="*", metavar="section", help=f"any of: {', '.join(SECTIONS)}")
    args = parser.parse_args()
    unknown = set(args.sections) - set(SECTIONS)
    if unknown:
        parser.error(f"unknown section(s): {', '.join(sorted(unknown))}")
    a, w = load()
    print(f"{len(a)} authors ({a.fem.sum()} women), {len(w)} works ({w.fem.sum()} by women)")
    for name in args.sections or SECTIONS:
        SECTIONS[name](a, w)


if __name__ == "__main__":
    main()
