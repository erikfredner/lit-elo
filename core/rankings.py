"""Ranking queries used by the views: fitted leaderboards and per-scope ratings.

Leaderboards are ordered by the Bradley–Terry fit (``FittedRating``, see
``core.bt``), which carries a 95% interval on each rating and on each rank.
Until a fit exists (fresh database, or a scope added since the last refit) they
fall back to Elo order, and ``obj.fit`` is None.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from django.db.models import Count, Max, Q, Sum, TextField
from django.db.models.functions import Cast

from . import tiers
from .models import Author, FittedRating, ItemRating, LLMMatchup, SystemPrompt, Work
from .ratings import is_variant_scope, maker_label, model_maker, scope_key, scope_label


def content_type_for(mode: str) -> str:
    return "author" if mode in ("authors", "author") else "work"


def available_scopes(content_type: str) -> list[dict]:
    """Scopes that have ratings for this content type, makers first then models."""
    scopes = (
        ItemRating.objects.filter(content_type=content_type)
        .values_list("scope", flat=True)
        .distinct()
    )
    out = []
    for scope in sorted(set(scopes)):
        if is_variant_scope(scope):  # prompt experiments aren't published
            continue
        kind, _, value = scope.partition(":")
        out.append({
            "scope": scope,
            "key": scope_key(scope),
            "kind": kind,
            "label": scope_label(scope),
            "maker": value if kind == "maker" else model_maker(value),
        })
    out.sort(key=lambda s: (s["kind"] != "maker", s["maker"], s["label"]))
    return out


def scope_nav(content_type: str, current_scope: str | None) -> dict:
    """Context for the judge picker shown above leaderboards."""
    scopes = available_scopes(content_type)
    makers = [s for s in scopes if s["kind"] == "maker"]
    models = [s for s in scopes if s["kind"] == "model"]
    for s in makers:
        own = [m["scope"] for m in models if m["maker"] == s["maker"]]
        # A maker's only model has the same leaderboard as the maker.
        s["only_model"] = own[0] if len(own) == 1 else None
    return {
        "scope_makers": makers,
        "scope_models": models,
        "current_scope": current_scope,
        "models_repeat_makers": all(s["only_model"] for s in makers),
    }


def scope_title(scope: str, nav: dict) -> str:
    """A scope's name with its maker, e.g. "d1.3 (Liquid AI)"; a maker with several models is just its name."""
    if scope.startswith("maker:"):
        scope = next((s["only_model"] for s in nav["scope_makers"] if s["scope"] == scope), None) or scope
    if scope.startswith("maker:"):
        return scope_label(scope)
    return f"{scope_label(scope)} ({maker_label(model_maker(scope.partition(':')[2]))})"


Z95 = 1.96


def _items(content_type: str, pks):
    if content_type == "author":
        return Author.objects.in_bulk(pks)
    return Work.objects.select_related("author").in_bulk(pks)


def _attach_fit(item, fit: FittedRating | None):
    item.fit = fit
    if fit is not None:
        item.fit_ci = Z95 * fit.se
    return item


def fitted_ranking(content_type: str, scope: str = "all") -> list:
    """Items in leaderboard order for ``scope`` ("all" or an ItemRating scope).

    Each item gets ``.fit`` (its FittedRating) and ``.fit_ci`` (95% half-width).
    Falls back to Elo order with ``.fit = None`` when the scope has no fit.
    """
    fits = list(FittedRating.objects.filter(content_type=content_type, scope=scope).order_by("rank", "item_id"))
    if not fits:
        if scope == "all":
            model_cls, tiebreak = (Author, "name") if content_type == "author" else (Work, "title")
            qs = model_cls.objects.order_by("-elo_rating", tiebreak)
            if content_type == "work":
                qs = qs.select_related("author")
            return [_attach_fit(i, None) for i in qs]
        return [_attach_fit(i, None) for i in scoped_ranking(content_type, scope)]
    lookup = _items(content_type, [f.item_id for f in fits])
    return [_attach_fit(lookup[f.item_id], f) for f in fits if f.item_id in lookup]


def fit_map(content_type: str, scope: str = "all", pks=None) -> dict[int, FittedRating]:
    """{pk: FittedRating} for one scope (optionally limited to ``pks``)."""
    qs = FittedRating.objects.filter(content_type=content_type, scope=scope)
    if pks is not None:
        qs = qs.filter(item_id__in=list(pks))
    return {f.item_id: f for f in qs}


def tier_sizes(content_type: str, scope: str = "all") -> dict[int, int]:
    """{tier: number of items} in one scope, tiers in order; empty if it hasn't been cut into tiers."""
    return dict(
        FittedRating.objects.filter(content_type=content_type, scope=scope, tier__isnull=False)
        .values_list("tier").annotate(n=Count("id")).order_by("tier")
    )


def tier_mates(content_type: str, fit: FittedRating, size: int) -> tuple[list, list[int]]:
    """(random sample, all pks) of the other items in ``fit``'s tier."""
    pks = list(
        FittedRating.objects.filter(content_type=content_type, scope=fit.scope, tier=fit.tier)
        .exclude(item_id=fit.item_id).order_by("rank").values_list("item_id", flat=True)
    )
    chosen = tiers.sample(pks, size, seed=f"{content_type}:{fit.item_id}")
    lookup = _items(content_type, chosen)
    return [lookup[pk] for pk in chosen if pk in lookup], pks


def mlaib_ranks(content_type: str) -> dict[int, int]:
    """{pk: starting rank} from the MLAIB prior (``mlaib_elo``), best = 1.

    Ties share the best position (competition ranking: 1, 2, 2, 4), since many
    items have identical MLAIB record counts. Items without a prior are omitted.
    """
    model_cls = Author if content_type == "author" else Work
    values = sorted(
        ((v, pk) for pk, v in model_cls.objects.filter(mlaib_elo__isnull=False).values_list("pk", "mlaib_elo")),
        reverse=True,
    )
    ranks, prev, prev_rank = {}, None, 0
    for position, (v, pk) in enumerate(values, start=1):
        if v != prev:
            prev, prev_rank = v, position
        ranks[pk] = prev_rank
    return ranks


def annotate_rank_change(obj, current_rank: int, starting: dict[int, int]) -> None:
    """Set ``obj.mlaib_rank`` and ``obj.rank_change`` (positive = moved up)."""
    obj.mlaib_rank = starting.get(obj.pk)
    obj.rank_change = None if obj.mlaib_rank is None else obj.mlaib_rank - current_rank


def scoped_ranking(content_type: str, scope: str) -> list:
    """Items rated in ``scope``, best first, each annotated with ``scope_elo``/``scope_games``."""
    rows = list(
        ItemRating.objects.filter(content_type=content_type, scope=scope, games__gt=0)
        .order_by("-elo_rating", "item_id")
        .values_list("item_id", "elo_rating", "games")
    )
    pks = [r[0] for r in rows]
    if content_type == "author":
        lookup = Author.objects.in_bulk(pks)
    else:
        lookup = Work.objects.select_related("author").in_bulk(pks)
    out = []
    for pk, elo, games in rows:
        item = lookup.get(pk)
        if item is None:
            continue
        item.scope_elo = elo
        item.scope_games = games
        out.append(item)
    return out


def item_scope_ratings(content_type: str, pk: int) -> list[dict]:
    """Per-scope ratings for one item: Elo rank/rating, plus the scope's fit as ``fit``/``fit_ci``."""
    rows = ItemRating.objects.filter(content_type=content_type, item_id=pk, games__gt=0)
    fits = {f.scope: f for f in FittedRating.objects.filter(content_type=content_type, item_id=pk)}
    out = []
    for r in rows:
        if is_variant_scope(r.scope):
            continue
        qs = ItemRating.objects.filter(content_type=content_type, scope=r.scope, games__gt=0)
        # Same tie-break as scoped_ranking (-elo_rating, item_id).
        rank = qs.filter(
            Q(elo_rating__gt=r.elo_rating) | Q(elo_rating=r.elo_rating, item_id__lt=pk)
        ).count() + 1
        total = qs.count()
        kind, _, value = r.scope.partition(":")
        fit = fits.get(r.scope)
        out.append({
            "fit": fit,
            "fit_ci": Z95 * fit.se if fit else None,
            "scope": r.scope,
            "key": scope_key(r.scope),
            "kind": kind,
            "label": scope_label(r.scope),
            "maker": maker_label(value if kind == "maker" else model_maker(value)),
            "elo": r.elo_rating,
            "games": r.games,
            "rank": rank,
            "total": total,
        })
    out.sort(key=lambda d: (d["kind"] != "model", d["label"]))
    return [d for d in out if d["kind"] == "model"]


def fitted_comparisons(content_type: str, scope: str = "all") -> int | None:
    """Number of comparisons behind a scope's fit, or None if it has no fit.

    Each comparison is one game for both of its items, so the fit's game counts
    give the total without counting the matchups themselves (much slower).
    """
    games = FittedRating.objects.filter(content_type=content_type, scope=scope).aggregate(n=Sum("games"))["n"]
    return None if games is None else games // 2


def judge_report() -> tuple[list[dict], list[list[float | None]]]:
    """Per-model diagnostics, and the matrix of pairwise agreement in the same order.

    Reading every judgment takes most of a second, so the result is kept until
    matchups are added or removed or the default prompt changes. A matchup's
    votes and score never change once saved.
    """
    return _judge_report((
        SystemPrompt.objects.filter(is_default=True).values_list("pk", flat=True).first(),
        *LLMMatchup.all_objects.aggregate(n=Count("id"), last=Max("id"), at=Max("created_at")).values(),
    ))


def _summarize_votes(votes: list[dict]) -> tuple[int, int, int, int]:
    """(votes, votes for the item shown first, 1 if both orders were asked, 1 if both picked the same item)."""
    first = sum(v["verdict"] == 1 for v in votes)
    ab = next((v["p_a"] for v in votes if v["order"] == "AB"), None)
    ba = next((v["p_a"] for v in votes if v["order"] == "BA"), None)
    both = ab is not None and ba is not None
    return len(votes), first, both, both and (ab >= 0.5) == (ba >= 0.5)


@lru_cache(maxsize=1)
def _judge_report(state: tuple) -> tuple[list[dict], list[list[float | None]]]:
    """``judge_report`` over matchups that carry vote records; ``state`` only keys the cache.

    * decisiveness: mean |score − 0.5| × 2 (0 = always 50/50, 1 = always certain)
    * first-position rate: share of votes picking whichever item was shown first
    * order consistency: share of pairings whose AB and BA votes pick the same item
    * consensus agreement: share of shared pairings where the model's winner
      matches the mean score of the *other* models on that pairing
    * pairwise agreement: share of shared pairings on which two models picked
      the same winner
    """
    rows = (
        LLMMatchup.objects.filter(votes__isnull=False)
        # As text: most vote records repeat, so each distinct one is parsed once.
        .annotate(votes_text=Cast("votes", TextField()))
        .values_list("content_type", "item_a_id", "item_b_id", "model_used", "score_a", "votes_text")
    )
    models: dict[str, int] = {}
    pairs: dict[tuple, int] = {}
    summaries: dict[str, tuple] = {}
    model_ix, pair_ix, score, votes = [], [], [], []
    for content_type, a, b, model, score_a, text in rows.iterator(chunk_size=10_000):
        if text not in summaries:
            summaries[text] = _summarize_votes(json.loads(text))
        model_ix.append(models.setdefault(model, len(models)))
        pair_ix.append(pairs.setdefault((content_type, a, b), len(pairs)))
        score.append(score_a)
        votes.append(summaries[text])
    if not models:
        return [], []
    model_ix, pair_ix = np.array(model_ix), np.array(pair_ix)
    score, votes = np.array(score, dtype=float), np.array(votes, dtype=int)

    # One row per pairing, one column per model; NaN where the model didn't judge it.
    # A model that judged a pairing more than once is represented by its last score.
    by_pair = np.full((len(pairs), len(models)), np.nan)
    by_pair[pair_ix, model_ix] = score
    judged = ~np.isnan(by_pair)

    def share(part, whole):
        return float(part / whole) if whole else None

    stats = []
    for model, j in models.items():
        mine = model_ix == j
        own, own_pairs = score[mine], pair_ix[mine]
        n_votes, first, both, consistent = votes[mine].sum(axis=0)
        others = np.delete(by_pair, j, axis=1)[own_pairs]
        n_others = (~np.isnan(others)).sum(axis=1)
        consensus = np.nansum(others, axis=1) / np.maximum(n_others, 1)
        shared = (n_others > 0) & (consensus != 0.5) & (own != 0.5)
        agree = shared & ((own > 0.5) == (consensus > 0.5))
        stats.append({
            "model": model,
            "label": scope_label(f"model:{model}"),
            "maker": maker_label(model_maker(model)),
            "key": scope_key(f"model:{model}"),
            "matchups": len(own),
            "decisiveness": float(np.abs(own - 0.5).mean() * 2),
            "first_rate": share(first, n_votes),
            "order_consistency": share(consistent, both),
            "consensus_agreement": share(agree.sum(), shared.sum()),
        })
    stats.sort(key=lambda s: (s["maker"], s["label"]))

    def agreement(i, j):
        both = judged[:, i] & judged[:, j]
        same = (by_pair[both, i] > 0.5) == (by_pair[both, j] > 0.5)
        return share(same.sum(), both.sum())

    order = [models[s["model"]] for s in stats]
    return stats, [[None if i == j else agreement(i, j) for j in order] for i in order]
