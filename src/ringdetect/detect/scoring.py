"""Weighted, explainable cluster score.

    score = sum(weight[signal] * signal_score)          weights: configs/default.yaml

Three rules on top of the plain sum, all written into the evidence so the analyst
sees them:

- Shared officers and shared address together count at most thresholds.link_cap
  (1.8, below the 2.5 flag score). Chosen on the 1 to 4 December 2026 design
  pools, where most groups linked by one person and one address were ordinary
  businesses: the cap leaves a margin of 0.7, more than the two weak signals give
  together (identical SIC codes at most 0.3, a generic name template at most
  0.375), so a group needs a burst, a name theme or a birth pattern of about half
  strength to reach review.

- An incorporation burst only counts fully when another linking signal (shared
  officers, shared address or name theme) also fired, because a same-day burst
  alone is what every busy day looks like.
- One individual on several companies, with no other signal of substance, counts
  half: serial directors and small business owners do this legitimately all the
  time. A planted or real ring usually adds an address, a name pattern or nominee
  birth data on top.

How the weights could be learned later: fit a logistic regression (or a
monotonic gradient-boosted model) on labelled clusters, with the six signal
scores as features. Its coefficients replace the hand-set weights and the
evidence strings stay the same.
"""

from __future__ import annotations

from ringdetect.config import Config
from ringdetect.features.graph import PoolContext
from ringdetect.features.signals import SIGNAL_FUNCTIONS, theme_concentration
from ringdetect.models import Cluster, Evidence, OfficerKind

LINKING = ("shared_officers", "shared_address", "name_theme")
LINK_SIGNALS = ("shared_officers", "shared_address")
LINK_MIN = 0.3
BURST_ALONE_FACTOR = 0.3
CORROBORATION_MIN = 0.5     # a positive signal this strong corroborates a shared person
LONE_PERSON_FACTOR = 0.5


def score_members(members: list[str], ctx: PoolContext, cfg: Config,
                  disabled: frozenset[str] = frozenset(), theme_block: bool = False
                  ) -> tuple[float, list[Evidence]]:
    """theme_block: the cluster was found only by a theme block, so name evidence is
    judged on concentration in time instead of the share of themed names."""
    evidence = []
    for name, fn in SIGNAL_FUNCTIONS.items():
        if name in disabled:
            continue
        if name == "name_theme" and theme_block:
            fn = theme_concentration
        ev = fn(members, ctx)
        ev.weight = cfg.weights[name]
        ev.contribution = round(ev.weight * ev.score, 3)
        evidence.append(ev)

    by_name = {e.signal: e for e in evidence}
    burst = by_name.get("incorporation_burst")
    if burst and burst.score > 0 and theme_block:
        # The block was cut from one date window, so "incorporated together" is true by
        # construction; the name concentration evidence already measures it.
        burst.contribution = 0.0
        burst.messages.append("not counted: this group was found by its theme within a date "
                              "window, so the timing is already in the name evidence")
    elif burst and burst.score > 0:
        linked = any(by_name[s].score >= LINK_MIN for s in LINKING if s in by_name)
        if not linked:
            burst.contribution = round(burst.contribution * BURST_ALONE_FACTOR, 3)
            burst.messages.append("no other link between these companies, so the burst "
                                  "alone counts for little")
    officers = by_name.get("shared_officers")
    if officers and officers.score > 0 and _single_individual(officers, ctx):
        others = [e for e in evidence if e.signal != "shared_officers" and e.weight > 0
                  and e.contribution > 0]
        if not any(e.score >= CORROBORATION_MIN for e in others):
            officers.contribution = round(officers.contribution * LONE_PERSON_FACTOR, 3)
            officers.messages.append("only one person links these companies and no other "
                                     "signal is strong, which serial directors do legitimately; "
                                     "counted at half weight")
    _cap_links(by_name, cfg.thresholds.link_cap)
    total = round(sum(e.contribution for e in evidence), 3)
    evidence.sort(key=lambda e: -e.contribution)
    return total, evidence


def _cap_links(by_name: dict[str, Evidence], cap: float) -> None:
    """Shared officers and shared address show that companies are connected, which is
    true of every ordinary group with more than one company. Together they count at
    most `cap` (below the flag threshold), so a group needs another signal to reach
    review."""
    links = [by_name[s] for s in LINK_SIGNALS if s in by_name and by_name[s].contribution > 0]
    total = sum(e.contribution for e in links)
    if total <= cap:
        return
    for e in links:
        e.contribution = round(e.contribution * cap / total, 3)
    links[0].messages.append(f"shared officers and shared address together count at most "
                             f"{cap:g} (here {total:.2f}): they show the companies are "
                             f"connected, which ordinary groups are too, so another signal "
                             f"is needed to reach review")


def _single_individual(ev: Evidence, ctx: PoolContext) -> bool:
    ids = ev.details.get("entities", [])
    return len(ids) == 1 and ctx.entities[ids[0]].kind == OfficerKind.INDIVIDUAL


def score_cluster(cluster_id: str, members: list[str], sources: list[str], ctx: PoolContext,
                  cfg: Config, disabled: frozenset[str] = frozenset()) -> Cluster:
    theme_block = bool(sources) and set(sources) == {"theme-block"}
    total, evidence = score_members(members, ctx, cfg, disabled, theme_block=theme_block)
    return Cluster(
        cluster_id=cluster_id,
        company_numbers=sorted(members),
        score=total,
        flagged=(total >= cfg.thresholds.flag_score
                 and len(members) >= cfg.thresholds.min_cluster_size),
        sources=sources,
        evidence=evidence,
    )
