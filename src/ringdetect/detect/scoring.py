"""Weighted, explainable cluster score.

    score = sum(weight[signal] * signal_score)          weights: configs/default.yaml

One rule on top of the plain sum: an incorporation burst only counts fully when
another linking signal (shared officers, shared address or name theme) also
fired, because a same-day burst alone is what every busy day looks like. The
rule is written into the evidence so the analyst sees it.

How the weights could be learned later: fit a logistic regression (or a
monotonic gradient-boosted model) on labelled clusters, with the six signal
scores as features. Its coefficients replace the hand-set weights and the
evidence strings stay the same.
"""

from __future__ import annotations

from ringdetect.config import Config
from ringdetect.features.graph import PoolContext
from ringdetect.features.signals import SIGNAL_FUNCTIONS
from ringdetect.models import Cluster, Evidence

LINKING = ("shared_officers", "shared_address", "name_theme")
LINK_MIN = 0.3
BURST_ALONE_FACTOR = 0.3


def score_members(members: list[str], ctx: PoolContext, cfg: Config,
                  disabled: frozenset[str] = frozenset()) -> tuple[float, list[Evidence]]:
    evidence = []
    for name, fn in SIGNAL_FUNCTIONS.items():
        if name in disabled:
            continue
        ev = fn(members, ctx)
        ev.weight = cfg.weights[name]
        ev.contribution = round(ev.weight * ev.score, 3)
        evidence.append(ev)

    by_name = {e.signal: e for e in evidence}
    burst = by_name.get("incorporation_burst")
    if burst and burst.score > 0:
        linked = any(by_name[s].score >= LINK_MIN for s in LINKING if s in by_name)
        if not linked:
            burst.contribution = round(burst.contribution * BURST_ALONE_FACTOR, 3)
            burst.messages.append("no other link between these companies, so the burst "
                                  "alone counts for little")
    total = round(sum(e.contribution for e in evidence), 3)
    evidence.sort(key=lambda e: -e.contribution)
    return total, evidence


def score_cluster(cluster_id: str, members: list[str], sources: list[str], ctx: PoolContext,
                  cfg: Config, disabled: frozenset[str] = frozenset()) -> Cluster:
    total, evidence = score_members(members, ctx, cfg, disabled)
    return Cluster(
        cluster_id=cluster_id,
        company_numbers=sorted(members),
        score=total,
        flagged=(total >= cfg.thresholds.flag_score
                 and len(members) >= cfg.thresholds.min_cluster_size),
        sources=sources,
        evidence=evidence,
    )
