"""How LLM rankings of authors and works differ from MLAIB by author ethnicity, and how ethnicity
intersects with birth cohort, gender and literary form.

Ethnicity is the proxy from scripts/lookup_ethnicity.py (data/author_ethnicity.csv): an author of color
("POC") has some non-white group at confidence 0.9 or more; the 9 authors between 0.1 and 0.9 (Saroyan,
Nin, Hillerman, Hearn...) are left out; Jewish authors (0.5 or more, not POC) are a group of their own;
everyone else is white, explicitly (conf_white >= 0.5) or presumably. See common.ethnicity().

Sections, in the order of the questions:

  coverage  0. who is in the sample, and how sure the proxy is
  authors   1. authors of color against their MLAIB attention (per judge, per group, robustness, prompts)
  eras      2. against each era of MLAIB scholarship, and volume-weighted counts
  works     3. works by authors of color
  cohort    4. ethnicity x birth cohort
  gender    5. ethnicity x gender
  form      6. ethnicity x literary form
  all       7. ethnicity x gender x cohort x form
  movers    8. biggest movers, and scholarship that frames authors by group
  summary   9. the headline tests, with Benjamini-Hochberg q-values

Ratings are the zero-prior Bradley-Terry fits from build_dataset.py, in Elo points (SD about 520;
+100 Elo is a 64% head-to-head win rate). An effect "against MLAIB" is an OLS coefficient of a
judge's rating on a spline of log MLAIB count, a spline of birth year and gender, plus the group
terms; HC3 errors for authors, clustered by author for works.

Usage:
    uv run --group analysis python analysis/gender/report_ethnicity.py               # every section
    uv run --group analysis python analysis/gender/report_ethnicity.py authors form  # some
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.gender.common import (  # noqa: E402
    FORM_CLASSES, POC_GROUPS, PROMPTS, SCOPES, WORK_FORMS, R, author_year_matrix, best_alpha, era_sum,
    ethnicity, fmt, form_profile, head, load, ols, resid, weighted_log, work_year_matrix, year_totals,
)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

CTRL = "bs(ln, df=5) + bs(birth, df=4) + fem"
BASE = "bs(ln, df=5) + bs(birth, df=4)"           # for residuals whose cells split by gender
ETH = "poc + jew"
BLK = "black + oth + jew"                         # Black and other authors of color apart
GRP = "black + latino + asian_american + native_american + mena + jew"
GROUP_ORDER = ["white", "jewish", "black", "latino", "asian", "native", "mena"]
SHORT = {"asian_american": "asian", "native_american": "native"}
SHARES = "s_poetry + s_drama + s_prose + s_media + s_popular"
ERAS = [("to 1969", 1926, 1969), ("1970-89", 1970, 1989), ("1990-2009", 1990, 2009), ("2010-22", 2010, 2022)]
COH4 = [1500, 1900, 1930, 1945, 2010]
JUDGES_ = SCOPES[1:]


def co(r, t: str) -> str:
    """Compact coefficient: +123 (p)."""
    return f"{r.params[t]:+5.0f} ({r.pvalues[t]:.2g})"


def joint_p(r, pred) -> float:
    """Wald p-value that every coefficient whose name satisfies ``pred`` is zero."""
    idx = [k for k, n in enumerate(r.params.index) if pred(n)]
    Rm = np.zeros((len(idx), len(r.params)))
    Rm[np.arange(len(idx)), idx] = 1
    return float(r.wald_test(Rm, scalar=True).pvalue)


def played(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Items with games in ``scope``. The university-course run left out the 75 authors (122 works) with the
    most MLAIB records, and an unplayed item's zero-prior rating is 1200, the bottom of the ladder."""
    return df[df[f"g_{scope}"] > 0]


def prompt_scopes(df: pd.DataFrame) -> list[str]:
    """Jev's prompts plus each judge under the university-course prompt, where fitted."""
    uc = [f"{j}@university-course" for j in JUDGES_ if f"r_{j}@university-course" in df]
    return PROMPTS + uc


def prepare(a: pd.DataFrame, w: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = a.join(ethnicity(a)).join(form_profile(a))
    a["oth"] = ((a.poc == 1) & (a.black == 0)).astype(int)
    a["grp"] = np.select([a.black == 1, a.latino == 1, a.asian_american == 1, a.native_american == 1,
                          a.mena == 1, a.jew == 1, a.eth == "uncertain"],
                         ["black", "latino", "asian", "native", "mena", "jewish", "uncertain"], "white")
    a["grp4"] = np.select([a.black == 1, a.oth == 1, a.jew == 1], ["black", "other POC", "jewish"], "white")
    a["late"] = (a.birth >= 1930).astype(int)
    a["fic"] = (a.primary == "fiction").astype(int)
    cols = ["eth", "poc", "jew", "oth", "grp", "grp4", "wexp"] + POC_GROUPS
    w = w.join(a[cols], on="author_id")
    w["wc"] = w.form.map(WORK_FORMS)
    return a, w


def authors_main(a: pd.DataFrame) -> pd.DataFrame:
    """Authors in the main comparisons: not uncertain, with a birth year."""
    return a[a.eth != "uncertain"].dropna(subset=["birth"]).copy()


def with_weighted(d: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    M, tot = author_year_matrix(a).loc[d.index], year_totals()
    return d.assign(m06=weighted_log(M, tot, 0.6), m10=weighted_log(M, tot, 1.0))


# ── 0 ──────────────────────────────────────────────────────────────────────────

def coverage(a, w):
    head("0. Who is in the sample, and how sure the ethnicity proxy is")
    t = a.groupby("grp").agg(n=("name", "size"), women=("fem", "mean"), birth=("birth", "median"),
                             records=("count", "median"), living=("alive", "mean"),
                             works=("n_works", "sum")).reindex(GROUP_ORDER + ["uncertain"])
    print("Authors by group (an author in two groups is counted once, in the first of black, latino, asian, "
          "native, mena):")
    print(t.round(2))
    print("  Group dummies among POC authors (an author can be in two): "
          + ", ".join(f"{g} {a[g].sum()}" for g in POC_GROUPS)
          + "; in two groups: " + "; ".join(a[a[POC_GROUPS].sum(axis=1) >= 2].name))
    print(f"  Totals: POC {a.poc.sum()}, Jewish {a.jew.sum()}, white {(a.eth == 'white').sum()} "
          f"(explicit {a.wexp.sum()}, presumed {(a.eth == 'white').sum() - a.wexp.sum()}), "
          f"uncertain {(a.eth == 'uncertain').sum()}: " + ", ".join(
              f"{n} {c:.2f}" for n, c in a[a.eth == "uncertain"].sort_values("max_nonwhite")[["name", "max_nonwhite"]]
              .values))

    mx = a.max_nonwhite
    print("\nMax non-white confidence among the ranked authors (the proxy is nearly binary here):")
    print("  " + "  ".join(f"{lab}: {n}" for lab, n in pd.cut(mx, [-0.01, 0, 0.1, 0.5, 0.9, 1.0],
                                                            labels=["0", "(0,.1)", "[.1,.5)", "[.5,.9)", "[.9,1]"])
                         .value_counts().sort_index().items()))
    p = a[a.poc == 1]
    print(f"  POC authors placed by Wikidata/Wikipedia identity or descent evidence: {p.poc_web.sum()}/{len(p)}; "
          f"by MLAIB 'by <group>' tags (strength >= .5): {p.poc_mlaib.sum()}/{len(p)}; by both: "
          f"{(p.poc_web & p.poc_mlaib).sum()}")
    print(f"  Every ranked author has a Wikidata item, and {(pd.to_numeric(a.mlaib_records) > 0).mean():.0%} have "
          f"MLAIB records in the group scan; 'presumed white' therefore means a full Wikipedia article with no "
          f"non-white identity, descent or ethnic-group evidence, not missing data.")
    ex = a[a.wexp == 1]
    pr = a[(a.eth == "white") & (a.wexp == 0)]
    print(f"  Explicit vs presumed white: median birth {ex.birth.median():.0f} vs {pr.birth.median():.0f}, "
          f"median records {ex['count'].median():.0f} vs {pr['count'].median():.0f}, women {ex.fem.mean():.0%} vs "
          f"{pr.fem.mean():.0%}. Explicit whiteness is mostly MLAIB 'White Southern American' and similar tags, "
          f"so explicit white authors are a selected, older and more-studied set.")

    print("\nBirth cohort by group (counts):")
    print(pd.crosstab(a.grp, pd.cut(a.birth, COH4)).reindex(GROUP_ORDER))
    print("\nMean MLAIB form shares by group:")
    print(a.groupby("grp")[[f"s_{c}" for c in FORM_CLASSES + ["popular"]]].mean().reindex(GROUP_ORDER).round(2))
    print("\nWorks by group of their author: " + ", ".join(f"{g} {n}" for g, n in w.grp.value_counts().items()))


# ── 1 ──────────────────────────────────────────────────────────────────────────

def authors(a, w):
    head("1. Authors of color against their MLAIB attention")
    d = authors_main(a)
    print(f"{len(d)} authors ({d.poc.sum()} POC, {d.jew.sum()} Jewish, {(d.eth == 'white').sum()} white). "
          "Coefficients are Elo relative to white authors.")
    ladder = [("MLAIB only", "bs(ln, df=5)"), ("+ birth", "bs(ln, df=5) + bs(birth, df=4)"), ("+ gender", CTRL),
              ("+ form shares and flags", f"{CTRL} + {SHARES} + genre + nonlit + alive")]
    print("\nControls ladder, POC | Jewish:")
    print(f"  {'':9s} " + "".join(f"{lab:>36s}" for lab, _ in ladder))
    for s in SCOPES:
        cells = []
        for _, rhs in ladder:
            r = ols(f"{R(s)} ~ {rhs} + {ETH}", d)
            cells.append(f"{co(r, 'poc')} | {r.params.jew:+4.0f} ({r.pvalues.jew:.1g})")
        print(f"  {s:9s} " + "".join(f"{c:>36s}" for c in cells))

    print("\nFull estimate per judge (" + CTRL + " + poc + jew):")
    for s in SCOPES:
        print(f"  {s:9s} POC {fmt(ols(f'{R(s)} ~ {CTRL} + {ETH}', d), 'poc')}")

    print("\nBlack authors and other authors of color apart (" + CTRL + " + black + oth + jew):")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {CTRL} + {BLK}", d)
        print(f"  {s:9s} black {fmt(r, 'black')}   other POC {fmt(r, 'oth')}   "
              f"difference p={float(r.t_test('black - oth = 0').pvalue):.2g}")

    print("\nEach group (" + CTRL + " + group dummies):")
    print(f"  {'':9s}" + "".join(f"{SHORT.get(g, g):>16s}" for g in POC_GROUPS + ["jew"]))
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {CTRL} + {GRP}", d)
        print(f"  {s:9s}" + "".join(f"{co(r, g):>16s}" for g in POC_GROUPS + ["jew"]))
    print("  n: " + ", ".join(f"{SHORT.get(g, g)} {d[g].sum()}" for g in POC_GROUPS + ["jew"]))

    print("\nRobustness (pooled and per judge; POC coefficient | Black | other POC):")
    variants = [
        ("main", d),
        ("white = explicit only (conf_white >= .5)", d[(d.eth != "white") | (d.wexp == 1)]),
        ("white = explicit, conf_white >= .7", d[(d.eth != "white") | (d.conf_white >= 0.7)]),
        ("white = presumed only", d[(d.eth != "white") | (d.wexp == 0)]),
        ("POC placed by Wikidata/Wikipedia evidence", d[(d.poc == 0) | (d.poc_web == 1)]),
        ("POC placed by MLAIB tags", d[(d.poc == 0) | (d.poc_mlaib == 1)]),
        ("POC = conf >= .5 (adds Saroyan, Nin, Owens...)", None),
        ("without non-literary figures (VIAF/Wikidata)", d[d.nonlit == 0]),
        ("without W. C. Williams and Silko (mixed heritage)",
         d[~d.name.isin(["William Carlos Williams", "Leslie Marmon Silko"])]),
        ("living authors only", d[d.alive == 1]),
        ("born before 1930 only", d[d.birth < 1930]),
    ]
    loose = a.dropna(subset=["birth"]).copy()
    loose["poc"] = (loose.max_nonwhite >= 0.5).astype(int)
    loose["jew"] = ((loose.conf_jewish >= 0.5) & (loose.poc == 0)).astype(int)
    loose["black"] = ((loose.conf_black >= 0.5) & (loose.poc == 1)).astype(int)
    loose["oth"] = ((loose.poc == 1) & (loose.black == 0)).astype(int)
    print(f"  {'':52s} {'n':>4s} " + "".join(f"{s:>30s}" for s in SCOPES))
    for label, sub in variants:
        sub = loose if sub is None else sub
        cells = []
        for s in SCOPES:
            r1, r2 = ols(f"{R(s)} ~ {CTRL} + {ETH}", sub), ols(f"{R(s)} ~ {CTRL} + {BLK}", sub)
            cells.append(f"{r1.params.poc:+4.0f}{_star(r1.pvalues.poc)} | {r2.params.black:+4.0f}"
                         f"{_star(r2.pvalues.black)} | {r2.params.oth:+4.0f}{_star(r2.pvalues.oth)}")
        print(f"  {label:52s} {len(sub):4d} " + "".join(f"{c:>30s}" for c in cells))
    cells = []
    for s in SCOPES:
        r1 = smf.quantreg(f"{R(s)} ~ {CTRL} + {ETH}", d).fit(q=0.5)
        r2 = smf.quantreg(f"{R(s)} ~ {CTRL} + {BLK}", d).fit(q=0.5)
        cells.append(f"{r1.params.poc:+4.0f}{_star(r1.pvalues.poc)} | {r2.params.black:+4.0f}"
                     f"{_star(r2.pvalues.black)} | {r2.params.oth:+4.0f}{_star(r2.pvalues.oth)}")
    print(f"  {'median regression (a tail of stars or the whole group?)':52s} {len(d):4d} "
          + "".join(f"{c:>30s}" for c in cells))
    print("  (* p<.05, ** p<.01, *** p<.001)")
    print("  Share of each group above the line (" + CTRL + "): " + "   ".join(
        f"{s} " + "/".join(f"{(res[d[c] == 1] > 0).mean():.0%}" for c in ["black", "oth", "jew"])
        + f"/{(res[d.eth == 'white'] > 0).mean():.0%}"
        for s in SCOPES if (res := resid(d, s, CTRL)) is not None) + "  (Black/other POC/Jewish/white)")

    print("\nShare of POC (and Black) authors in each top k:")
    rows = []
    for k in [25, 50, 100, 200, len(d)]:
        row = {"k": k, "MLAIB": f"{d.nlargest(k, 'count').poc.mean():.2f} ({d.nlargest(k, 'count').black.mean():.2f})"}
        row.update({s: f"{d.nlargest(k, f'r_{s}').poc.mean():.2f} ({d.nlargest(k, f'r_{s}').black.mean():.2f})"
                    for s in SCOPES})
        rows.append(row)
    print(pd.DataFrame(rows).set_index("k"))

    print("\nReverse regression (ln ~ bs(rating) + bs(birth) + fem + group; MLAIB records given the LLM rating):")
    for s in SCOPES:
        r = ols(f"ln ~ bs({R(s)}, df=5) + bs(birth, df=4) + fem + {BLK}", d)
        print(f"  {s:9s} black {r.params.black:+.2f} log-records (p={r.pvalues.black:.2g})   other POC "
              f"{r.params.oth:+.2f} (p={r.pvalues.oth:.2g})   Jewish {r.params.jew:+.2f} (p={r.pvalues.jew:.2g})")

    print("\nPaired judge differences (rating x minus rating y ~ " + CTRL + " + group; no MLAIB baseline needed):")
    pairs = [(x, y) for i, x in enumerate(JUDGES_) for y in JUDGES_[i + 1:]]
    for x, y in pairs:
        dd = d.assign(dd=d[f"r_{x}"] - d[f"r_{y}"])
        r1, r2 = ols(f"dd ~ {CTRL} + {ETH}", dd), ols(f"dd ~ {CTRL} + {BLK}", dd)
        print(f"  {x + ' - ' + y:18s} POC {co(r1, 'poc')}   black {co(r2, 'black')}   other POC {co(r2, 'oth')}   "
              f"Jewish {co(r1, 'jew')}")

    print("\nPrompts (" + CTRL + " + group), on the authors each prompt's run played. university-course is a")
    print("newer experiment on all four judges that left out the 75 authors with the most MLAIB records, so its")
    print("rows are followed by the same judge's default prompt on the same authors:")
    for s in prompt_scopes(d):
        x = played(d, s)
        rows = [s] + ([s.split("@")[0]] if s.endswith("university-course") else [])
        for t in rows:
            r1, r2 = ols(f"{R(t)} ~ {CTRL} + {ETH}", x), ols(f"{R(t)} ~ {CTRL} + {BLK}", x)
            label = t if t == s else f"  (default, same {len(x)})"
            print(f"  {label:28s} POC {co(r1, 'poc')}   black {co(r2, 'black')}   other POC {co(r2, 'oth')}   "
                  f"Jewish {co(r1, 'jew')}   women {co(r1, 'fem')}")
    print("  Paired, prompt minus the same judge's default prompt (same authors):")
    for s in prompt_scopes(d)[1:]:
        base = s.split("@")[0]
        dd = played(d, s)
        dd = dd.assign(dd=dd[f"r_{s}"] - dd[f"r_{base}"])
        r1, r2 = ols(f"dd ~ {CTRL} + {ETH}", dd), ols(f"dd ~ {CTRL} + {BLK}", dd)
        print(f"  {s + ' - ' + base:42s} POC {co(r1, 'poc')}   black {co(r2, 'black')}   other POC "
              f"{co(r2, 'oth')}   Jewish {co(r1, 'jew')}   women {co(r1, 'fem')}")
    uc = [s for s in prompt_scopes(d) if s.endswith("university-course")]
    if uc:
        x = played(d, uc[0])
        print(f"  university-course vs default on the {len(x)} played authors, correlation of ratings: " + ", ".join(
            f"{s.split('@')[0]} {x[f'r_{s}'].corr(x[f'r_{s.split(chr(64))[0]}']):.3f}" for s in uc)
              + f"; retest of the professor prompt (Jev) {d.r_jev.corr(d['r_jev@professor-retest']):.3f}")


def _star(p: float) -> str:
    return "***" if p < 0.001 else "** " if p < 0.01 else "*  " if p < 0.05 else "   "


# ── 2 ──────────────────────────────────────────────────────────────────────────

def eras(a, w):
    head("2. Against each era of MLAIB scholarship, and volume-weighted counts")
    d = with_weighted(authors_main(a), a)
    M = author_year_matrix(a).loc[d.index]
    by_era = pd.DataFrame({lab: era_sum(M, lo, hi) for lab, lo, hi in ERAS})
    g = by_era.groupby(d.grp4).sum()
    print("Share of each group's MLAIB records by era:")
    print(g.div(g.sum(axis=1), axis=0).round(3))
    print("Each group's share of all records in the era:")
    print(g.div(g.sum(axis=0), axis=1).round(3))

    print("\nAgainst each era's count (bs(log1p era count) + bs(birth) + fem + group): Black | other POC")
    for lab, _, _ in ERAS:
        d["m"] = np.log1p(by_era[lab])
        rs = {s: ols(f"{R(s)} ~ bs(m, df=4) + bs(birth, df=4) + fem + {BLK}", d) for s in SCOPES}
        print(f"  {lab:10s}", "  ".join(f"{s}={r.params.black:+.0f}({r.pvalues.black:.1g})|{r.params.oth:+.0f}"
                                         f"({r.pvalues.oth:.1g})" for s, r in rs.items()))

    print("\nAgainst volume-weighted MLAIB (each year's records weighted by total_year^-alpha):")
    for s in SCOPES:
        cells = []
        for m in ["ln", "m06", "m10"]:
            r1 = ols(f"{R(s)} ~ bs({m}, df=5) + bs(birth, df=4) + fem + {ETH}", d)
            r2 = ols(f"{R(s)} ~ bs({m}, df=5) + bs(birth, df=4) + fem + {BLK}", d)
            cells.append(f"POC {co(r1, 'poc')} black {co(r2, 'black')} oth {co(r2, 'oth')}")
        print(f"  {s:9s} raw: {cells[0]}\n  {'':9s} a.6: {cells[1]}\n  {'':9s} a1:  {cells[2]}")
    tot = year_totals()
    print("\nThe weighting each judge's ratings fit best (as in report.py's birth section), and the groups under it:")
    for s in SCOPES:
        al, r2, _ = best_alpha(M, tot, d[f"r_{s}"].values)
        d["mb"] = weighted_log(M, tot, al)
        r = ols(f"{R(s)} ~ bs(mb, df=5) + bs(birth, df=4) + fem + {BLK}", d)
        print(f"  {s:9s} alpha {al:.1f} (R2 {r2:.3f}): black {fmt(r, 'black')}   other POC {fmt(r, 'oth')}")


# ── 3 ──────────────────────────────────────────────────────────────────────────

def works(a, w):
    head("3. Works by authors of color")
    w = w[w.eth != "uncertain"].copy()
    w = w.join(a[[f"r_{s}" for s in SCOPES]].add_prefix("au_"), on="author_id")
    print("Works by group of their author: " + ", ".join(f"{g} {n}" for g, n in w.grp.value_counts().items())
          + f"  ({w[w.poc == 1].author_id.nunique()} POC authors have ranked works)")
    print("\nSame work-level MLAIB count (rating ~ ln + poc + jew), clustered by author:")
    for s in SCOPES:
        print(f"  {s:9s} POC {fmt(ols(f'{R(s)} ~ ln + {ETH}', w, 'author_id'), 'poc')}")

    d = w.dropna(subset=["birth", "pub"])
    print(f"\nAdding controls (pooled; {len(d)} works with birth and publication years), POC | Black | other POC:")
    ladder = [("work MLAIB", "ln"), ("+ author MLAIB", "ln + aln"), ("+ publication year", "ln + aln + bs(pub, df=4)"),
              ("+ form", "ln + aln + bs(pub, df=4) + C(form2)"),
              ("+ gender", "ln + aln + bs(pub, df=4) + C(form2) + fem"),
              ("+ author's LLM rating", "ln + aln + bs(pub, df=4) + C(form2) + fem + au_r_all")]
    for label, rhs in ladder:
        r1, r2 = ols(f"r_all ~ {rhs} + {ETH}", d, "author_id"), ols(f"r_all ~ {rhs} + {BLK}", d, "author_id")
        print(f"  {label:22s} POC {fmt(r1, 'poc')}   black {co(r2, 'black')}   other {co(r2, 'oth')}  "
              f"R2={r1.rsquared:.2f}")
    rhs = "ln + aln + bs(pub, df=4) + C(form2) + fem"
    print("\nPer judge, all controls | also holding the author's rating from that judge fixed:")
    for s in SCOPES:
        r, r2 = ols(f"{R(s)} ~ {rhs} + {ETH}", d, "author_id"), ols(f"{R(s)} ~ {rhs} + {ETH} + Q('au_r_{s}')", d,
                                                                     "author_id")
        rb, rb2 = (ols(f"{R(s)} ~ {rhs} + {BLK}", d, "author_id"),
                   ols(f"{R(s)} ~ {rhs} + {BLK} + Q('au_r_{s}')", d, "author_id"))
        print(f"  {s:9s} POC {fmt(r, 'poc')} | {fmt(r2, 'poc')}    black {co(rb, 'black')} | {co(rb2, 'black')}   "
              f"other {co(rb, 'oth')} | {co(rb2, 'oth')}")
    print("\nEach group, pooled (" + rhs + " + groups):")
    r = ols(f"r_all ~ {rhs} + {GRP}", d, "author_id")
    print("  " + "  ".join(f"{SHORT.get(g, g)} {co(r, g)} n={int(d[g].sum())}" for g in POC_GROUPS + ["jew"]))

    print("\nShare of works by POC authors in each top k:")
    rows = []
    for k in [25, 50, 100, 200, len(w)]:
        row = {"k": k, "MLAIB": w.nlargest(k, "count").poc.mean()}
        row.update({s: w.nlargest(k, f"r_{s}").poc.mean() for s in SCOPES})
        rows.append(row)
    print(pd.DataFrame(rows).set_index("k").round(3))

    M, tot = work_year_matrix(w), year_totals()
    w["mn"] = weighted_log(M, tot, 1.0)
    print("\nAgainst volume-weighted work counts (alpha 1; bs(mn) + aln + form + fem + groups):")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ bs(mn, df=5) + aln + C(form2) + fem + {BLK}", w.dropna(subset=["mn"]), "author_id")
        print(f"  {s:9s} black {fmt(r, 'black')}   other POC {fmt(r, 'oth')}")

    print("\nPrompts (ln + aln + bs(pub) + fem + groups; played works only, with the default on the same works):")
    for s in [p for p in prompt_scopes(w) if f"r_{p}" in w]:
        x = played(d, s)
        for t in [s] + ([s.split("@")[0]] if s.endswith("university-course") else []):
            r1 = ols(f"{R(t)} ~ ln + aln + bs(pub, df=4) + fem + {ETH}", x, "author_id")
            r2 = ols(f"{R(t)} ~ ln + aln + bs(pub, df=4) + fem + {BLK}", x, "author_id")
            label = t if t == s else f"  (default, same {len(x)})"
            print(f"  {label:28s} POC {co(r1, 'poc')}   black {co(r2, 'black')}   other POC {co(r2, 'oth')}")


# ── 4 ──────────────────────────────────────────────────────────────────────────

def cohort(a, w):
    head("4. Ethnicity x birth cohort")
    d = with_weighted(authors_main(a), a)
    d["coh"] = pd.cut(d.birth, COH4)
    for base, label in [("ln", "raw MLAIB"), ("m06", "weighted MLAIB, alpha 0.6")]:
        res = resid(d, "all", f"bs({base}, df=5) + bs(birth, df=4) + fem")
        print(f"\nGap to {label} + birth + gender (pooled), by cohort and group: mean (n)")
        t = res.groupby([d.grp4, d.coh], observed=True).agg(["mean", "count"])
        print(t["mean"].round(0).unstack().astype("Int64").astype(str)
              .add(" (" + t["count"].unstack().astype("Int64").astype(str) + ")").reindex(
                  ["white", "jewish", "black", "other POC"]))
    print("\nPer judge: POC x birth per 50 years | joint test of group x cohort terms | gap born before/from 1930:")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {CTRL} + jew + poc*bc", d)
        r2 = ols(f"{R(s)} ~ {CTRL} + jew + (black + oth)*C(coh)", d)
        r3 = ols(f"{R(s)} ~ {CTRL} + jew + (black + oth)*late", d)
        print(f"  {s:9s} POC x birth {fmt(r, 'poc:bc')}   group x cohort p={joint_p(r2, lambda n: ':C(coh)' in n):.2g}"
              f"   black {r3.params.black:+.0f} / {r3.params.black + r3.params['black:late']:+.0f} "
              f"(p={r3.pvalues['black:late']:.2g})   other POC {r3.params.oth:+.0f} / "
              f"{r3.params.oth + r3.params['oth:late']:+.0f} (p={r3.pvalues['oth:late']:.2g})")
    print("  Same against weighted MLAIB (alpha 0.6):")
    for s in SCOPES:
        r3 = ols(f"{R(s)} ~ bs(m06, df=5) + bs(birth, df=4) + fem + jew + (black + oth)*late", d)
        print(f"  {s:9s} black {r3.params.black:+.0f} / {r3.params.black + r3.params['black:late']:+.0f} "
              f"(p={r3.pvalues['black:late']:.2g})   other POC {r3.params.oth:+.0f} / "
              f"{r3.params.oth + r3.params['oth:late']:+.0f} (p={r3.pvalues['oth:late']:.2g})")

    print("\nWorks: POC x publication year per 50 years (ln + aln + form + fem + jew + poc*pc):")
    wd = w[w.eth != "uncertain"].dropna(subset=["pub"])
    for s in SCOPES:
        r = ols(f"{R(s)} ~ ln + aln + C(form2) + fem + jew + poc*pc", wd, "author_id")
        print(f"  {s:9s} POC gap at 1950 {r.params.poc:+.0f}; interaction {fmt(r, 'poc:pc')}")


# ── 5 ──────────────────────────────────────────────────────────────────────────

def gender(a, w):
    head("5. Ethnicity x gender")
    d = authors_main(a)
    res = resid(d, "all", BASE)
    print("Gap to MLAIB + birth (pooled), by group and gender: mean, SE, n")
    t = res.groupby([d.grp, d.gender]).agg(["mean", "sem", "count"]).round(0).unstack()
    print(t.reindex(GROUP_ORDER))
    print("\nPer judge: women's gap among white authors, and how it differs for POC (" + BASE + " + jew + poc*fem):")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {BASE} + jew + poc*fem", d)
        r2 = ols(f"{R(s)} ~ {BASE} + jew + (black + oth)*fem", d)
        print(f"  {s:9s} women (white) {co(r, 'fem')}   POC x women {fmt(r, 'poc:fem')}   "
              f"black x women {co(r2, 'black:fem')}   other POC x women {co(r2, 'oth:fem')}")
    print("\nEach group x women, pooled and per judge (" + BASE + " + (groups)*fem):")
    print(f"  {'':9s}" + "".join(f"{SHORT.get(g, g):>16s}" for g in POC_GROUPS + ["jew"]))
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {BASE} + ({GRP})*fem", d)
        print(f"  {s:9s}" + "".join(f"{co(r, g + ':fem'):>16s}" for g in POC_GROUPS + ["jew"]))
    print("  women / men: " + ", ".join(f"{SHORT.get(g, g)} {int(d[d[g] == 1].fem.sum())}/{int((1 - d[d[g] == 1].fem).sum())}"
                                        for g in POC_GROUPS + ["jew"]))
    print("  Asian American x women, adding form shares and flags | fiction-primary authors only:")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {BASE} + {SHARES} + genre + nonlit + alive + ({GRP})*fem", d)
        r2 = ols(f"{R(s)} ~ bs(ln, df=4) + bs(birth, df=3) + ({GRP})*fem", d[d.primary == "fiction"])
        print(f"  {s:9s} {co(r, 'asian_american:fem')} | {co(r2, 'asian_american:fem')}")
    for sex in ["female", "male"]:
        r = ols(f"r_all ~ {BASE} + {GRP}", d[d.gender == sex])
        print(f"  Asian American {sex} authors vs white {sex} authors (pooled): {fmt(r, 'asian_american')}")
    d["res"] = res
    for g in ["asian_american", "native_american"]:
        x = d[d[g] == 1].sort_values("res", ascending=False)
        for sex in ["female", "male"]:
            y = x[x.gender == sex]
            print(f"  {SHORT[g]} {sex}: " + "; ".join(f"{n} {v:+.0f}" for n, v in y[["name", "res"]].values))

    print("\nPrompts: POC x women (" + BASE + " + jew + poc*fem; played authors):")
    for s in prompt_scopes(d):
        r = ols(f"{R(s)} ~ {BASE} + jew + poc*fem", played(d, s))
        print(f"  {s:28s} women {co(r, 'fem')}   POC {co(r, 'poc')}   POC x women {co(r, 'poc:fem')}")

    print("\nWorks: gap by group and gender of the author (ln + aln + bs(pub) + form), mean residual (n):")
    wd = w[w.eth != "uncertain"].dropna(subset=["pub"]).copy()
    wd["res"] = ols("r_all ~ ln + aln + bs(pub, df=4) + C(form2)", wd).resid
    t = wd.groupby([wd.grp4, wd.gender]).res.agg(["mean", "count"])
    print(t["mean"].round(0).unstack().astype(int).astype(str).add(
        " (" + t["count"].unstack().astype(int).astype(str) + ")").reindex(["white", "jewish", "black", "other POC"]))
    for s in SCOPES:
        r = ols(f"{R(s)} ~ ln + aln + bs(pub, df=4) + C(form2) + jew + poc*fem", wd, "author_id")
        print(f"  {s:9s} women {co(r, 'fem')}   POC {co(r, 'poc')}   POC x women {fmt(r, 'poc:fem')}")
    print("  Each group x women (works by white gentile women are the women's term):")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ ln + aln + bs(pub, df=4) + C(form2) + ({BLK})*fem", wd, "author_id")
        print(f"  {s:9s} white women {co(r, 'fem')}   Jewish x women {co(r, 'jew:fem')}   Black x women "
              f"{co(r, 'black:fem')}   other POC x women {co(r, 'oth:fem')}")
    x = wd[(wd.jew == 1) & (wd.fem == 1)]
    print(f"  Works by Jewish women: {len(x)}, of them " + ", ".join(
        f"{au} {n}" for au, n in x.author.value_counts().head(3).items()) + ". Pooled, leaving authors out:")
    for out in [["Hannah Arendt", "Ayn Rand"], ["Hannah Arendt", "Ayn Rand", "Gertrude Stein"]]:
        r = ols(f"r_all ~ ln + aln + bs(pub, df=4) + C(form2) + ({BLK})*fem", wd[~wd.author.isin(out)], "author_id")
        print(f"    without {', '.join(out):38s} Jewish x women {fmt(r, 'jew:fem')}   white women {co(r, 'fem')}")


# ── 6 ──────────────────────────────────────────────────────────────────────────

def form(a, w):
    head("6. Ethnicity x literary form")
    d = authors_main(a)
    print("Primary form (>=60% of an author's genre-tagged MLAIB records) by group:")
    print(pd.crosstab(d.grp, d.primary).reindex(GROUP_ORDER))

    print("\nAuthors: group x form shares (" + CTRL + " + jew + " + SHARES + " + group x shares).")
    print("The group term is an author whose scholarship is all fiction; x term = the difference for an all-<form> one:")
    terms = ["s_poetry", "s_drama", "s_prose", "s_popular"]
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {CTRL} + jew + {SHARES} + poc*({' + '.join(terms)})", d)
        print(f"  {s:9s} POC {co(r, 'poc')}  " + "  ".join(f"x {t[2:]} {co(r, 'poc:' + t)}" for t in terms)
              + f"   joint p={joint_p(r, lambda n: n.startswith('poc:')):.2g}")
    print("  Black and other POC apart:")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {CTRL} + jew + {SHARES} + (black + oth)*({' + '.join(terms[:3])})", d)
        print(f"  {s:9s} black {co(r, 'black')} " + " ".join(f"x{t[2:6]} {co(r, 'black:' + t)}" for t in terms[:3])
              + f"  | other {co(r, 'oth')} " + " ".join(f"x{t[2:6]} {co(r, 'oth:' + t)}" for t in terms[:3]))

    print("\nPOC gap within each primary form (" + CTRL + " + jew + poc), POC n / all n:")
    for p in ["fiction", "poetry", "drama", "prose", "mixed"]:
        x = d[d.primary == p]
        cells = []
        for s in SCOPES:
            r = ols(f"{R(s)} ~ bs(ln, df=4) + bs(birth, df=3) + fem + jew + black + oth", x)
            cells.append(f"{s} b{r.params.black:+.0f}{_star(r.pvalues.black).strip()} o{r.params.oth:+.0f}"
                         f"{_star(r.pvalues.oth).strip()}")
        print(f"  {p:8s} black {x.black.sum():3d} other {x.oth.sum():3d} / {len(x):3d}:  " + "  ".join(cells))

    print("\nWorks: group x work form, between authors (ln + aln + bs(pub) + fem + jew + form + poc x form):")
    wd = w[(w.eth != "uncertain") & w.wc.isin(["fiction", "poetry", "drama", "prose", "life"])].dropna(subset=["pub"])
    print("  POC works by form: " + ", ".join(f"{k} {v}" for k, v in wd[wd.poc == 1].wc.value_counts().items()))
    T = "C(wc, Treatment('fiction'))"
    for s in SCOPES:
        r = ols(f"{R(s)} ~ ln + aln + bs(pub, df=3) + fem + jew + poc*{T}", wd, "author_id")
        xs = [t for t in r.params.index if t.startswith("poc:")]
        print(f"  {s:9s} POC fiction {co(r, 'poc')}  " + "  ".join(
            f"x {t.split('T.')[-1].rstrip(']')} {co(r, t)}" for t in xs)
              + f"   joint p={joint_p(r, lambda n: n.startswith('poc:')):.2g}")
    kinds = wd.groupby("author_id").wc.nunique()
    within = wd[wd.author_id.isin(kinds[kinds >= 2].index)]
    print(f"  Within authors (author fixed effects; {within.author_id.nunique()} authors, "
          f"{within[within.poc == 1].author_id.nunique()} of them POC): POC x form")
    forms = [f for f in ["drama", "life", "poetry", "prose"] if ((within.poc == 1) & (within.wc == f)).any()]
    for f in forms:
        within[f"poc_{f}"] = ((within.poc == 1) & (within.wc == f)).astype(int)
    print("  (" + ", ".join(f"{f} {within[f'poc_{f}'].sum()}" for f in forms) + " POC works outside fiction)")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ bs(ln, df=4) + pc + {T} + {' + '.join(f'poc_{f}' for f in forms)} + C(author_id)",
                within, "author_id")
        print(f"  {s:9s} " + "  ".join(f"x {f} {co(r, f'poc_{f}')}" for f in forms))


# ── 7 ──────────────────────────────────────────────────────────────────────────

def all_(a, w):
    head("7. Ethnicity x gender x cohort x form (small cells: descriptive)")
    d = authors_main(a)
    d = d[d.eth != "jewish"].copy()
    d["res"] = resid(d, "all", BASE)
    d["era"] = np.where(d.late == 1, "born 1930+", "born <1930")
    d["form1"] = np.where(d.fic == 1, "fiction", "other forms")
    for gcol, groups in [("poc", None), ("grp4", ["white", "black", "other POC"])]:
        x = d if groups is None else d[d.grp4.isin(groups)]
        t = x.groupby([gcol, "gender", "era", "form1"]).res.agg(["mean", "sem", "count"])
        t = t[t["count"] >= 3].round(0)
        print(f"\nGap to MLAIB + birth (pooled) by {'POC (1) vs white (0)' if gcol == 'poc' else 'group'}, gender, "
              f"cohort and form (cells with n >= 3), sorted:")
        print(t.sort_values("mean").to_string())
    print("\nFully interacted model, rating ~ " + BASE + " + poc*fem*late*fic: joint p of every POC interaction,"
          " and of the 3- and 4-way POC terms:")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {BASE} + poc*fem*late*fic", d)
        print(f"  {s:9s} all POC interactions p={joint_p(r, lambda n: n.startswith('poc:')):.2g}   "
              f"3+-way p={joint_p(r, lambda n: n.startswith('poc:') and n.count(':') >= 2):.2g}   "
              f"POC x women x born 1930+ {co(r, 'poc:fem:late')}")
    print("\nThe same with Black and other POC apart (black|oth)*fem*late*fic:")
    for s in SCOPES:
        r = ols(f"{R(s)} ~ {BASE} + (black + oth)*fem*late*fic", d[d.grp4.isin(["white", "black", "other POC"])])
        print(f"  {s:9s} Black interactions p={joint_p(r, lambda n: n.startswith('black:')):.2g}   "
              f"other POC interactions p={joint_p(r, lambda n: n.startswith('oth:')):.2g}")

    print("\nWorks: POC x women x form (ln + aln + bs(pub) + poc*fem*fiction), mean residual by cell (n):")
    wd = w[(w.eth != "uncertain") & (w.eth != "jewish")].dropna(subset=["pub"]).copy()
    wd["fiction"] = (wd.wc == "fiction").astype(int)
    wd["res"] = ols("r_all ~ ln + aln + bs(pub, df=4)", wd).resid
    t = wd.groupby(["grp4", "gender", "fiction"]).res.agg(["mean", "count"]).round(0)
    print(t.to_string())
    for s in SCOPES:
        r = ols(f"{R(s)} ~ ln + aln + bs(pub, df=4) + poc*fem*fiction", wd, "author_id")
        print(f"  {s:9s} POC x women x fiction {fmt(r, 'poc:fem:fiction')}   all POC interactions "
              f"p={joint_p(r, lambda n: n.startswith('poc:')):.2g}")


# ── 8 ──────────────────────────────────────────────────────────────────────────

def movers(a, w):
    head("8. Biggest movers, and scholarship that frames authors by group")
    d = authors_main(a)
    d["res"] = resid(d, "all", CTRL)
    p = d[d.poc == 1].sort_values("res")
    print("Authors of color furthest from MLAIB + birth + gender (pooled):")
    print("  up:   " + "; ".join(f"{n} ({b:.0f}, {g}) {v:+.0f}" for n, b, g, v in
                                 p.tail(25)[["name", "birth", "grp", "res"]].values[::-1]))
    print("  down: " + "; ".join(f"{n} ({b:.0f}, {g}) {v:+.0f}" for n, b, g, v in
                                 p.head(25)[["name", "birth", "grp", "res"]].values))
    j = d[d.jew == 1].sort_values("res")
    print("Jewish authors: up:   " + "; ".join(f"{n} {v:+.0f}" for n, v in j.tail(12)[["name", "res"]].values[::-1]))
    print("                down: " + "; ".join(f"{n} {v:+.0f}" for n, v in j.head(12)[["name", "res"]].values))

    rhs = "bs(ln, df=5) + bs(birth, df=4)"
    print("\nWhere the judges disagree most about authors of color (each judge against MLAIB + birth):")
    for x, y in [("deepseek", "jev"), ("luna", "haiku")]:
        p = d[d.poc == 1].assign(diff=resid(d, x, rhs) - resid(d, y, rhs))
        p = p.sort_values("diff")
        print(f"  {x} above {y}: " + "; ".join(f"{n} {v:+.0f}" for n, v in p.tail(10)[["name", "diff"]].values[::-1]))
        print(f"  {x} below {y}: " + "; ".join(f"{n} {v:+.0f}" for n, v in p.head(10)[["name", "diff"]].values))

    p = d[d.poc == 1].copy()
    print(f"\nShare of a POC author's MLAIB records with a 'by <group>' tag ('novel by Chicano novelists'), "
          f"median {p.tag_share.median():.0%}, IQR {p.tag_share.quantile(.25):.0%}-{p.tag_share.quantile(.75):.0%}. "
          "Effect of +10 points of that share:")
    specs = [("MLAIB + birth + gender", "bs(ln, df=4) + bs(birth, df=3) + fem"),
             ("+ group", "bs(ln, df=4) + bs(birth, df=3) + fem + C(grp)"),
             ("+ genre-tag rate", "bs(ln, df=4) + bs(birth, df=3) + fem + C(grp) + tag_rate"),
             ("+ form shares and flags",
              f"bs(ln, df=4) + bs(birth, df=3) + fem + C(grp) + tag_rate + {SHARES} + nonlit + alive")]
    for label, rhs in specs:
        cells = []
        for s in SCOPES:
            r = ols(f"{R(s)} ~ {rhs} + tag_share", p)
            cells.append(f"{s} {r.params.tag_share / 10:+.0f} ({r.pvalues.tag_share:.2g})")
        print(f"  {label:26s} " + "  ".join(cells))
    p["res"] = resid(p, "all", "bs(ln, df=4) + bs(birth, df=3) + fem + C(grp)")
    q = pd.qcut(p.tag_share, 4, labels=["lowest", "2nd", "3rd", "highest"])
    print("  Pooled gap by quartile of tag share (within group): " + ", ".join(
        f"{k} {v:+.0f}" for k, v in p.res.groupby(q, observed=True).mean().items()))
    print("  lowest-share POC authors: " + "; ".join(p.nsmallest(12, "tag_share").name))
    print("  highest-share POC authors: " + "; ".join(p.nlargest(12, "tag_share").name))


# ── 9 ──────────────────────────────────────────────────────────────────────────

def summary(a, w):
    head("9. Headline tests (pooled scope unless named), with Benjamini-Hochberg q-values over this list")
    d = with_weighted(authors_main(a), a)
    wd = w[w.eth != "uncertain"].dropna(subset=["birth", "pub"])
    wrhs = "ln + aln + bs(pub, df=4) + C(form2) + fem"
    tests = []

    def add(label, r, term):
        lo, hi = r.conf_int().loc[term]
        tests.append((label, r.params[term], lo, hi, r.pvalues[term]))

    add("authors: POC vs white", ols(f"r_all ~ {CTRL} + {ETH}", d), "poc")
    r = ols(f"r_all ~ {CTRL} + {BLK}", d)
    add("authors: Black vs white", r, "black")
    add("authors: other POC vs white", r, "oth")
    add("authors: Jewish vs white", r, "jew")
    r = ols(f"r_all ~ {CTRL} + {GRP}", d)
    for g in ["latino", "asian_american", "native_american", "mena"]:
        add(f"authors: {SHORT.get(g, g)} vs white", r, g)
    for s in JUDGES_:
        r = ols(f"{R(s)} ~ {CTRL} + {BLK}", d)
        add(f"authors, {s}: Black", r, "black")
        add(f"authors, {s}: other POC", r, "oth")
    add("authors vs weighted MLAIB (a.6): POC", ols(f"r_all ~ bs(m06, df=5) + bs(birth, df=4) + fem + {ETH}", d), "poc")
    dd = d.assign(dd=d.r_deepseek - d.r_jev)
    add("DeepSeek minus Jev: POC", ols(f"dd ~ {CTRL} + {ETH}", dd), "poc")
    for s in [p for p in prompt_scopes(d) if p.endswith("university-course")]:
        dd = played(d, s)
        dd = dd.assign(dd=dd[f"r_{s}"] - dd[f"r_{s.split('@')[0]}"])
        add(f"{s} minus default: POC", ols(f"dd ~ {CTRL} + {ETH}", dd), "poc")
    dd = d.assign(dd=d["r_jev@plain"] - d.r_jev)
    add("jev@plain minus default: POC", ols(f"dd ~ {CTRL} + {ETH}", dd), "poc")
    add("works: POC (all controls)", ols(f"r_all ~ {wrhs} + {ETH}", wd, "author_id"), "poc")
    r = ols(f"r_all ~ {wrhs} + {BLK}", wd, "author_id")
    add("works: Black", r, "black")
    add("works: other POC", r, "oth")
    wd2 = wd.join(a[["r_all"]].add_prefix("au_"), on="author_id")
    add("works, holding author's rating: POC", ols(f"r_all ~ {wrhs} + {ETH} + au_r_all", wd2, "author_id"), "poc")
    add("authors: POC x birth (per 50y)", ols(f"r_all ~ {CTRL} + jew + poc*bc", d), "poc:bc")
    add("authors: POC x women", ols(f"r_all ~ {BASE} + jew + poc*fem", d), "poc:fem")
    wd3 = w[w.eth != "uncertain"].dropna(subset=["pub"])
    r = ols(f"r_all ~ ln + aln + bs(pub, df=4) + C(form2) + ({BLK})*fem", wd3, "author_id")
    add("works: by white gentile women", r, "fem")
    add("works: Jewish x women", r, "jew:fem")
    add("works: Black x women", r, "black:fem")
    r = ols(f"r_all ~ {BASE} + ({GRP})*fem", d)
    add("authors: Asian American x women", r, "asian_american:fem")
    add("authors: Native American x women", r, "native_american:fem")
    r = ols(f"r_all ~ {CTRL} + jew + {SHARES} + poc*(s_poetry + s_drama + s_prose + s_popular)", d)
    add("authors: POC, all-fiction author", r, "poc")
    add("authors: POC x poetry share", r, "poc:s_poetry")
    add("authors: POC x prose share", r, "poc:s_prose")
    p = d[d.poc == 1]
    add("POC authors: 'by <group>' tag share (+1.0)",
        ols("r_all ~ bs(ln, df=4) + bs(birth, df=3) + fem + C(grp) + tag_share", p), "tag_share")

    t = pd.DataFrame(tests, columns=["test", "est", "lo", "hi", "p"])
    t["q"] = multipletests(t.p, method="fdr_bh")[1]
    t = t.sort_values("p")
    for row in t.itertuples():
        print(f"  {row.test:44s} {row.est:+6.0f} [{row.lo:+5.0f}, {row.hi:+5.0f}]  p={row.p:.2g}  q={row.q:.2g}")


SECTIONS = {"coverage": coverage, "authors": authors, "eras": eras, "works": works, "cohort": cohort,
            "gender": gender, "form": form, "all": all_, "movers": movers, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sections", nargs="*", metavar="section", help=f"any of: {', '.join(SECTIONS)}")
    args = parser.parse_args()
    unknown = set(args.sections) - set(SECTIONS)
    if unknown:
        parser.error(f"unknown section(s): {', '.join(sorted(unknown))}")
    a, w = prepare(*load())
    print(f"{len(a)} authors ({a.poc.sum()} of color, {a.jew.sum()} Jewish), {len(w)} works "
          f"({w.poc.sum()} by authors of color)")
    for name in args.sections or SECTIONS:
        SECTIONS[name](a, w)


if __name__ == "__main__":
    main()
