"""Pilot report for the "Choose one" prompts (read-only).

For each prompt × judge × content type:
  p_first   share of votes for the first-listed item (0.5 = no position bias)
  split     share of pairings whose two order-swapped votes disagree on the item
            (random choice ≈ 0.5, pure position-following = 1, firm preference ≈ 0)
  fav_obs   mean score of the item the same judge's professor fit rates higher
  fav_exp   what the professor fit predicts that score would be under the professor prompt
  recov     (fav_obs − .5) / (fav_exp − .5): share of the canonicity signal reproduced
  mlaib     mean score of the item with more MLAIB records
  alpha     mean score of the alphabetically earlier label; short: of the shorter label
Professor ratings are the zero-prior Bradley–Terry fits in data/analysis/gender/{authors,works}.csv.

Run from the repo root:  uv run --group analysis python analysis/prompts/choose_one.py [PROMPT ...]
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
ELO_SCALE = 400 / np.log(10)
JUDGES = {"anthropic/claude-haiku-5.5": "haiku", "openai/gpt-6-luna": "luna",
          "deepseek/deepseek-v4.1-flash-1017": "deepseek", "typesafe/jev-1.14": "jev"}
PROMPTS = sys.argv[1:] or ["choose-one", "professor-choose-one"]

con = sqlite3.connect(f"file:{ROOT / 'db.sqlite3'}?mode=ro", uri=True)
m = pd.read_sql(f"""
    SELECT p.name AS prompt, m.model_used AS model, m.content_type AS ct, m.item_a_id AS a, m.item_b_id AS b,
           m.score_a, m.votes
    FROM core_llmmatchup m JOIN core_systemprompt p ON p.id = m.system_prompt_id
    WHERE p.name IN ({",".join("?" * len(PROMPTS))})""", con, params=PROMPTS)
if m.empty:
    sys.exit(f"No matchups under {PROMPTS}")
m["judge"] = m.model.map(JUDGES)
m["votes"] = m.votes.map(json.loads)

data = {"author": pd.read_csv(ROOT / "data/analysis/gender/authors.csv").set_index("id"),
        "work": pd.read_csv(ROOT / "data/analysis/gender/works.csv").set_index("id")}
data["author"]["label"] = data["author"].name
data["work"]["label"] = data["work"].title + " — " + data["work"].author


def side(row, col):
    d = data[row.ct]
    return d.at[row.a, col], d.at[row.b, col]


rows = []
for (prompt, judge, ct), g in m.groupby(["prompt", "judge", "ct"]):
    d = data[ct]
    ra, rb = d.loc[g.a, f"r_{judge}"].to_numpy(), d.loc[g.b, f"r_{judge}"].to_numpy()
    diff = ra - rb
    s = g.score_a.to_numpy()
    s_fav = np.where(diff > 0, s, 1 - s)
    p_fav = 1 / (1 + np.exp(-np.abs(diff) / ELO_SCALE))
    ca, cb = d.loc[g.a, "count"].to_numpy(), d.loc[g.b, "count"].to_numpy()
    ne = ca != cb
    la, lb = d.loc[g.a, "label"].to_numpy(), d.loc[g.b, "label"].to_numpy()
    votes = [v for vs in g.votes for v in vs]
    two = g.votes.map(len) == 2
    se = s_fav.std(ddof=1) / np.sqrt(len(s_fav))
    row = {
        "prompt": prompt, "judge": judge, "ct": ct, "pairings": len(g), "votes": len(votes),
        "p_first": np.mean([v["verdict"] == 1 for v in votes]),
        "split": (g.score_a[two] == 0.5).mean(),
        "fav_obs": s_fav.mean(), "fav_exp": p_fav.mean(),
        "recov": (s_fav.mean() - 0.5) / (p_fav.mean() - 0.5),
        "recov_se": se / (p_fav.mean() - 0.5),
        "mlaib": np.where(ca > cb, s, 1 - s)[ne].mean(),
        "alpha": np.where(la < lb, s, 1 - s).mean(),
        "short": np.where([len(x) < len(y) for x, y in zip(la, lb)], s, 1 - s)[
            np.array([len(x) != len(y) for x, y in zip(la, lb)])].mean(),
    }
    for name, lo, hi in [("close", 0, 100), ("mid", 100, 300), ("far", 300, 1e9)]:
        k = (np.abs(diff) >= lo) & (np.abs(diff) < hi)
        row[f"n_{name}"] = int(k.sum())
        row[f"split_{name}"] = (g.score_a.to_numpy()[k & two.to_numpy()] == 0.5).mean()
        row[f"obs_{name}"] = s_fav[k].mean()
        row[f"exp_{name}"] = p_fav[k].mean()
    rows.append(row)

r = pd.DataFrame(rows)
pd.set_option("display.width", 200, "display.max_columns", 40, "display.precision", 3)
print("Position, splits and agreement with the same judge's professor fit:")
print(r[["prompt", "judge", "ct", "pairings", "votes", "p_first", "split", "fav_obs", "fav_exp", "recov",
         "recov_se", "mlaib", "alpha", "short"]].to_string(index=False))
print("\nBy the professor fit's rating gap (close <100, mid 100–300, far ≥300 Elo):")
print(r[["prompt", "judge", "ct"] + [f"{k}_{b}" for b in ("close", "mid", "far") for k in ("n", "split", "obs", "exp")]]
      .to_string(index=False))

# Same pairings across prompts? (same seed → same random draw)
keys = m.groupby(["prompt", "ct"]).apply(lambda g: frozenset(zip(g.a, g.b)), include_groups=False)
for ct in m.ct.unique():
    sets = [keys[(p, ct)] for p in PROMPTS if (p, ct) in keys]
    if len(sets) > 1:
        print(f"\n{ct}: prompts share {len(set.intersection(*map(set, sets)))} of {max(map(len, sets))} pairings")

# Pairing-level agreement between the two prompts, per judge (decisive in both)
if len(PROMPTS) == 2 and set(PROMPTS) <= set(m.prompt):
    w = m.pivot_table(index=["judge", "ct", "a", "b"], columns="prompt", values="score_a").dropna()
    x, y = w[PROMPTS[0]], w[PROMPTS[1]]
    dec = (x != 0.5) & (y != 0.5)
    print(f"\n{PROMPTS[0]} vs {PROMPTS[1]}, same judge and pairing:")
    print(pd.DataFrame({"pairings": w.groupby(level=[0, 1]).size(),
                        "both_decisive": dec.groupby(level=[0, 1]).mean(),
                        "agree_if_decisive": ((x > 0.5) == (y > 0.5))[dec].groupby(level=[0, 1]).mean()}).to_string())

# When a judge picks the same item in both orders, is it the professor-fit favorite? the MLAIB favorite?
out = []
for (prompt, judge, ct), g in m.groupby(["prompt", "judge", "ct"]):
    d = data[ct]
    diff = d.loc[g.a, f"r_{judge}"].to_numpy() - d.loc[g.b, f"r_{judge}"].to_numpy()
    cdiff = d.loc[g.a, "count"].to_numpy() - d.loc[g.b, "count"].to_numpy()
    s = g.score_a.to_numpy()
    dec = s != 0.5
    far = np.abs(diff) >= 300
    out.append({"prompt": prompt, "judge": judge, "ct": ct, "decisive": dec.mean(),
                "dec_prof_fav": ((s > 0.5) == (diff > 0))[dec].mean(),
                "dec_prof_fav_far": ((s > 0.5) == (diff > 0))[dec & far].mean(), "n_dec_far": int((dec & far).sum()),
                "dec_mlaib_fav": ((s > 0.5) == (cdiff > 0))[dec & (cdiff != 0)].mean()})
print("\nDecisive pairings only (same item picked in both orders):")
print(pd.DataFrame(out).to_string(index=False))

# Against the professor prompt's actual verdicts on the same pairs (prompt "professor-random", if run):
# reproduced = 2·(mean score of the professor winner − .5), over pairings the professor prompt decided.
ref = pd.read_sql("""
    SELECT m.model_used AS model, m.content_type AS ct, m.item_a_id AS a, m.item_b_id AS b, m.score_a AS prof
    FROM core_llmmatchup m JOIN core_systemprompt p ON p.id = m.system_prompt_id
    WHERE p.name = 'professor-random'""", con)
if not ref.empty:
    ref["judge"] = ref.model.map(JUDGES)
    j = m.merge(ref.drop(columns="model"), on=["judge", "ct", "a", "b"])
    j = j[j.prof != 0.5]
    j["s_win"] = np.where(j.prof > 0.5, j.score_a, 1 - j.score_a)
    print("\nAgainst the professor prompt's own verdicts on the same pairs (its decisive pairings):")
    print(j.groupby(["prompt", "judge", "ct"]).agg(pairings=("s_win", "size"), s_win=("s_win", "mean"))
          .assign(reproduced=lambda d: 2 * (d.s_win - 0.5)).to_string())
