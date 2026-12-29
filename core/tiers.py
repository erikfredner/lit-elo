"""Tiers: a fitted leaderboard cut into groups whose members can't be clearly told apart.

A tier starts with its highest-rated item (its leader) and runs down the
leaderboard to the first item the leader beats with at least ``CONFIDENCE``
posterior probability; that item leads the next tier. So nobody in a tier is
clearly below its leader, and items two or more tiers apart are clearly
different, while neighbours on either side of a boundary may be close. Tier 1
is the most canonical.

Within a model, "clearly" refers to that model's own verdicts: the variance of
a difference in strength comes from its fit's posterior covariance.

Across models (scope ``all``), it means that a typical judge would agree. The
pooled fit treats its games as if one judge had played them, so its standard
errors shrink with every game however much the judges disagree. The pooled cut
therefore adds the variance of a single judge's view of each of the two items
(``judge_variance``). This also keeps the number of tiers from growing just
because more games were played.

The pooled cut decides how many tiers there are, and every model's ladder gets
the same number, so that tier numbers can be compared between judges. A model
that would support more (all do, so far) is cut at a stricter confidence; one
that supports fewer at ``CONFIDENCE`` keeps fewer.
"""

from __future__ import annotations

import random

import numpy as np
from scipy.stats import norm

CONFIDENCE = 0.95
MIN_Z = float(norm.ppf(CONFIDENCE))
_MAX_Z = 100.0


def cut(f, z: float = MIN_Z, extra_var: float = 0.0) -> np.ndarray:
    """1-based tier of each item in ``f`` (a ``bt.Fit`` with covariance), aligned with ``f.ids``.

    ``z`` is how many standard deviations below its leader an item must be to
    start a new tier; ``extra_var`` is added to the variance of every difference.
    """
    if f.cov is None:
        raise ValueError("fit(..., with_se=True) is required for tiers")
    order = np.argsort(-f.theta, kind="stable")  # the leaderboard order (bt.refit)
    theta, var = f.theta[order], np.diag(f.cov)[order]
    tiers = np.empty(len(order), dtype=int)
    leader, tier = 0, 1
    while leader < len(order):
        below = np.arange(leader + 1, len(order))
        diff_var = var[leader] + var[below] - 2 * f.cov[order[leader], order[below]] + extra_var
        clear = theta[leader] - theta[below] > z * np.sqrt(np.maximum(diff_var, 0))
        end = below[np.argmax(clear)] if clear.any() else len(order)
        tiers[order[leader:end]] = tier
        leader, tier = end, tier + 1
    return tiers


def cut_at_most(f, max_tiers: int) -> np.ndarray:
    """``cut`` at the lowest confidence, from ``CONFIDENCE`` up, that gives at most ``max_tiers``."""
    tiers = cut(f)
    if tiers.max() <= max_tiers:
        return tiers
    lo, hi = MIN_Z, _MAX_Z
    for _ in range(40):
        mid = (lo + hi) / 2
        if cut(f, mid).max() <= max_tiers:
            hi = mid
        else:
            lo = mid
    return cut(f, hi)


def judge_variance(pooled, judges: list) -> float:
    """How far one judge's rating of an item typically strays from the judges' mean, as a variance.

    On the pooled fit's scale, averaged over the items every judge has rated.
    Each judge's ratings are first centred and rescaled to the pooled spread,
    because a more decisive judge has a wider ladder without disagreeing about
    anything. Their sampling variance is subtracted. 0 with fewer than two judges.
    """
    shared = sorted(set(pooled.ids).intersection(*(j.ids for j in judges)))
    if len(judges) < 2 or len(shared) < 2:
        return 0.0

    def on_shared(f):
        at = {pk: k for k, pk in enumerate(f.ids)}
        rows = [at[pk] for pk in shared]
        return f.theta[rows], np.diag(f.cov)[rows]

    spread = on_shared(pooled)[0].std()
    views, noise = [], []
    for judge in judges:
        theta, var = on_shared(judge)
        if theta.std() == 0:
            continue
        scale = spread / theta.std()
        views.append((theta - theta.mean()) * scale)
        noise.append(var * scale**2)
    if len(views) < 2:
        return 0.0
    return max(float(np.var(views, axis=0, ddof=1).mean() - np.mean(noise)), 0.0)


def tiers_by_scope(fits: dict) -> dict[str, dict[int, int]]:
    """{scope: {item pk: tier}} for the published scopes in ``fits`` ({scope: bt.Fit}).

    Empty without a pooled fit (``all``), which sets the number of tiers.
    """
    pooled = fits.get("all")
    if pooled is None:
        return {}
    judges = [f for scope, f in fits.items() if scope.startswith("model:")]
    # Two items, each seen through one judge's eyes: twice the variance.
    cuts = {"all": cut(pooled, extra_var=2 * judge_variance(pooled, judges))}
    n_tiers = int(cuts["all"].max())
    for scope, f in fits.items():
        if scope != "all":
            cuts[scope] = cut_at_most(f, n_tiers)
    return {scope: dict(zip(fits[scope].ids, map(int, tiers))) for scope, tiers in cuts.items()}


def sample(members: list, size: int, seed) -> list:
    """``size`` members at random (all of them, in order, if there are no more than that).

    Seeded so that rebuilding the static site doesn't reshuffle every page;
    visitors draw again in the browser (static/js/tier-sample.js).
    """
    if len(members) <= size:
        return list(members)
    return random.Random(str(seed)).sample(list(members), size)
