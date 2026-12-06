"""Calibrate the name_theme lift thresholds on a pool, without labels.

name_theme scores a cluster by lift: the share of its names that use a theme (or
a name template), divided by that theme's base rate in the pool. Lift starts
counting at `name_min_lift` and is full at `name_full_lift`. The synthetic values
(5 and 50) were set against synthetic base rates; real name vocabularies differ.

Groups: the graph candidates of the pool (companies linked by a shared person or
a shared low-volume address, sizes 3 to max_cluster_size), the groups name
evidence is mostly applied to.

Chance model, no labels: shuffle company names across the pool (base rates stay
the same, the link between a group and its names is broken) and measure the lift
the same groups reach. `name_min_lift` must sit above what chance gives (its 99th
percentile over all groups, several shuffles); `name_full_lift` stays at least
twice that. The share of the real, unshuffled groups that would fire at each lift
is reported next to it for inspection, but the proposal does not use it: those
groups include whatever rings the pool holds, so fitting to them would teach the
detector to ignore exactly what it is looking for.

The proposal only ever raises the synthetic values, and it goes to
`real_thresholds` in the config, which applies to real data only.
"""

from __future__ import annotations

import copy
import random
from collections import Counter

from ringdetect.config import Config
from ringdetect.detect.clusters import graph_candidates
from ringdetect.features.graph import PoolContext, build_graph
from ringdetect.features.signals import name_theme
from ringdetect.models import Dataset
from ringdetect.normalize.names import ThemeIndex

GRID = [2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100, 150, 200]
CHANCE_QUANTILE = 0.99
SHUFFLES = 5


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    i = min(len(v) - 1, max(0, round(q * (len(v) - 1))))
    return v[i]


def _group_lifts(groups: list[list[str]], ctx: PoolContext) -> tuple[list[float], Counter]:
    """Lift per group; 0 when fewer than 3 names share a theme or template."""
    lifts, kinds = [], Counter()
    for members in groups:
        ev = name_theme(members, ctx)
        lift = ev.details.get("lift") if ev.score > 0 else None
        if lift is None or lift == float("inf"):
            lifts.append(0.0)
        else:
            lifts.append(lift)
            kinds["template" if "template" in ev.details else "theme"] += 1
    return lifts, kinds


def _shuffled(ctx: PoolContext, rng: random.Random) -> PoolContext:
    """Same pool, company names permuted: themes and templates move with the names."""
    numbers = sorted(ctx.companies)
    perm = numbers[:]
    rng.shuffle(perm)
    clone = copy.copy(ctx)
    clone.themes_of = {a: ctx.themes_of[b] for a, b in zip(numbers, perm, strict=True)}
    clone.template_of = {a: ctx.template_of[b] for a, b in zip(numbers, perm, strict=True)}
    return clone


def name_lift_null(ds: Dataset, cfg: Config, index: ThemeIndex) -> dict:
    relaxed = cfg.thresholds.model_copy(update={"name_min_lift": 1.0,
                                                "name_full_lift": 1e9})
    ctx = PoolContext(ds, relaxed, index)
    groups = [c.members for c in graph_candidates(build_graph(ctx), ctx, cfg.seed)]
    n = len(groups)
    observed, kinds = _group_lifts(groups, ctx)
    rng = random.Random(cfg.seed)
    chance: list[float] = []
    for _ in range(SHUFFLES):
        chance += _group_lifts(groups, _shuffled(ctx, rng))[0]
    chance_q = _quantile(chance, CHANCE_QUANTILE) or 0.0
    cur_min, cur_full = cfg.thresholds.name_min_lift, cfg.thresholds.name_full_lift
    prop_min = round(max(cur_min, chance_q), 1)

    def share(values: list[float], L: float) -> float:
        return sum(x >= L for x in values) / len(values) if values else 0.0

    return {
        "companies": ctx.n,
        "linked_groups": n,
        "groups_with_name_pattern": sum(x > 0 for x in observed),
        "pattern_kind": dict(kinds),
        "shuffles": SHUFFLES,
        "chance_lift_p99": chance_q,
        "share_firing_at": {L: {"observed": share(observed, L), "chance": share(chance, L)}
                            for L in GRID},
        "current": {"name_min_lift": cur_min, "name_full_lift": cur_full,
                    "observed_share": share(observed, cur_min),
                    "chance_share": share(chance, cur_min)},
        "proposed": {"name_min_lift": prop_min,
                     "name_full_lift": round(max(cur_full, 2 * prop_min), 1)},
        "theme_base_rates": dict(sorted(ctx.theme_base.items())),
        "top_templates": [(t, round(b, 5)) for t, b in
                          sorted(ctx.template_base.items(), key=lambda kv: -kv[1])[:10]],
    }
