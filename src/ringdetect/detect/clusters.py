"""Candidate cluster generation.

Two generators, both deterministic:

* graph:  connected components of the company graph (shared resolved officers,
          shared low-volume addresses). Components larger than
          thresholds.max_cluster_size are split with Louvain community detection,
          so one hub (a busy accountant, a group parent) cannot swallow the pool.
* names:  companies incorporated within burst_window_days of each other whose
          names share a theme AND a template ("<landmark> HOLDINGS"). Rings that
          share no officer or address can only be found this way.

Candidates overlap; scoring ranks them and pipeline.select keeps the best
non-overlapping set.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import networkx as nx

from ringdetect.features.graph import PoolContext


@dataclass
class Candidate:
    members: list[str]
    source: str


def graph_candidates(g: nx.Graph, ctx: PoolContext, seed: int) -> list[Candidate]:
    th = ctx.th
    out: list[Candidate] = []
    for comp in sorted(nx.connected_components(g), key=lambda c: min(c)):
        if len(comp) < th.min_cluster_size:
            continue
        if len(comp) <= th.max_cluster_size:
            out.append(Candidate(sorted(comp), "graph"))
            continue
        sub = g.subgraph(comp)
        for community in nx.community.louvain_communities(sub, weight="weight", seed=seed):
            if len(community) >= th.min_cluster_size:
                out.append(Candidate(sorted(community), "graph-split"))
    return out


def name_candidates(ctx: PoolContext) -> list[Candidate]:
    th = ctx.th
    by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for cn, hits in ctx.themes_of.items():
        tpl = ctx.template_of[cn]
        if not tpl:
            continue
        for theme in sorted({t for t, _ in hits}):
            by_key[(theme, tpl)].append(cn)

    seen: set[tuple[str, ...]] = set()
    out: list[Candidate] = []
    for key in sorted(by_key):
        cos = sorted(by_key[key], key=lambda c: (ctx.companies[c].incorporation_date, c))
        if len(cos) < th.min_cluster_size:
            continue
        # every maximal window of burst_window_days
        for i, first in enumerate(cos):
            start = ctx.companies[first].incorporation_date
            window = [c for c in cos[i:]
                      if (ctx.companies[c].incorporation_date - start).days < th.burst_window_days]
            members = tuple(sorted(window))
            if len(members) >= th.min_cluster_size and members not in seen:
                if any(set(members) < set(s) for s in seen):
                    continue
                seen.add(members)
                out.append(Candidate(list(members), "names"))
    return out
