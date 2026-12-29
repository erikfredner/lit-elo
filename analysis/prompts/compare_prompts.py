"""How closely each prompt's ratings follow the MLAIB, judge by judge, on the same items (read-only).

One row per judge × prompt run with enough games to fit (the 500-pairing choose-one, professor-choose-one
and professor-random pilots are left out; see choose_one.py):
  n        items compared (those every run in the table played)
  games    median games per item
  rel      reliability of the ratings, 1 − mean(se²) / var(rating); noisier ratings lower rho
  rho      Spearman correlation of the zero-prior rating with MLAIB records dated --since or later (the
           paper's baseline, common.counts_since), with a 95% bootstrap interval
  d_prof   rho minus the same judge's professor rho on the same resample, with its interval
  rho_all  the same correlation against all-years MLAIB counts, for comparison
Authors are resampled one by one; works by author (an author's works go together). The pooled professor
fit, which the paper quotes, is listed last for reference; it pools every judge's games, so its rho
is not comparable with a single judge's. Jev's alternative prompts replay the professor pairings; the
university-course runs drew their own, fewer pairings. Every run sent the answer field "more_canonical".

Run from the repo root:
  uv run --group analysis python analysis/prompts/compare_prompts.py [--since 1981] [--boot 2000] [--seed 0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.gender.common import JUDGES as SLUGS  # noqa: E402
from analysis.gender.common import counts_since, load  # noqa: E402

JUDGES = list(SLUGS.values())
PROMPTS = ["professor", "professor-retest", "plain", "literary-canon", "american-literary-canon",
           "university-course"]


def scope(judge: str, prompt: str) -> str:
    return judge if prompt == "professor" else f"{judge}@{prompt}"


def wording(prompt: str) -> str:
    if prompt == "professor-retest":
        return "(professor, rerun on the same pairings)"
    return (ROOT / "prompts" / f"{prompt}.md").read_text().strip()


def spearman(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Spearman correlation of x with each column of Y."""
    rx, RY = rankdata(x), rankdata(Y, axis=0)
    rx = (rx - rx.mean()) / rx.std()
    RY = (RY - RY.mean(axis=0)) / RY.std(axis=0)
    return (rx[:, None] * RY).mean(axis=0)


def compare(d: pd.DataFrame, clusters: pd.Series, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    """The table for one content type; ``clusters`` labels the resampling unit of each row."""
    runs = [(j, p) for j in JUDGES for p in PROMPTS if f"r_{scope(j, p)}" in d] + [("pooled", "professor")]
    cols = [f"r_{scope('all' if j == 'pooled' else j, p)}" for j, p in runs]
    played = np.logical_and.reduce([d[c.replace("r_", "g_", 1)] > 0 for c in cols])
    d, clusters = d[played], clusters[played]
    x, Y, x_all = d["count"].to_numpy(), d[cols].to_numpy(), d["count_all"].to_numpy()

    groups = [np.flatnonzero(clusters.to_numpy() == c) for c in clusters.unique()]
    boot = np.empty((n_boot, len(cols)))
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        boot[b] = spearman(x[idx], Y[idx])
    prof = [cols.index(f"r_{'all' if j == 'pooled' else j}") for j, _ in runs]
    diff = boot - boot[:, prof]

    rows = []
    for k, ((j, p), c) in enumerate(zip(runs, cols)):
        s = c.replace("r_", "", 1)
        lo, hi = np.percentile(boot[:, k], [2.5, 97.5])
        dlo, dhi = np.percentile(diff[:, k], [2.5, 97.5])
        rows.append({
            "judge": j, "prompt": p, "n": len(d), "games": d[f"g_{s}"].median(),
            "rel": 1 - (d[f"se_{s}"] ** 2).mean() / d[c].var(),
            "rho": spearman(x, Y[:, [k]])[0], "rho_lo": lo, "rho_hi": hi,
            "d_prof": np.nan if k == prof[k] else spearman(x, Y[:, [k]])[0] - spearman(x, Y[:, [prof[k]]])[0],
            "d_lo": np.nan if k == prof[k] else dlo, "d_hi": np.nan if k == prof[k] else dhi,
            "rho_all": spearman(x_all, Y[:, [k]])[0],
        })
    return pd.DataFrame(rows)


def table(since: int = 1981, n_boot: int = 2000, seed: int = 0) -> dict[str, pd.DataFrame]:
    """{"authors": ..., "works": ...}, one row per judge × prompt run."""
    a, w = counts_since(*load(), since)
    rng = np.random.default_rng(seed)
    return {"authors": compare(a, pd.Series(a.index, index=a.index), n_boot, rng),
            "works": compare(w, w.author_id, n_boot, rng)}


def show(t: pd.DataFrame) -> str:
    def ci(e, lo, hi):
        return "" if np.isnan(e) else f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    out = pd.DataFrame({
        "judge": t.judge, "prompt": t.prompt, "games": t.games.map("{:.0f}".format),
        "rel": t.rel.map("{:.3f}".format),
        "rho": [f"{e:.3f} [{lo:.3f}, {hi:.3f}]" for e, lo, hi in zip(t.rho, t.rho_lo, t.rho_hi)],
        "d_prof": [ci(e, lo, hi) for e, lo, hi in zip(t.d_prof, t.d_lo, t.d_hi)],
        "rho_all": t.rho_all.map("{:.3f}".format)})
    return out.to_string(index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--since", type=int, default=1981, help="first MLAIB year of the baseline counts")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for p in PROMPTS:
        print(f"{p:24s} {wording(p)}")
    for kind, t in table(args.since, args.boot, args.seed).items():
        print(f"\n{kind} (n = {t.n.iloc[0]:,}; rho against MLAIB records from {args.since} on; "
              f"rho_all against all records)")
        print(show(t))
