"""Detection end to end: context -> graph -> candidates -> score -> select."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ringdetect.config import Config
from ringdetect.detect.clusters import (
    graph_candidates,
    name_candidates,
    theme_block_candidates,
)
from ringdetect.detect.scoring import score_cluster
from ringdetect.explain.evidence import cluster_markdown, cluster_record
from ringdetect.features.graph import PoolContext, build_graph
from ringdetect.models import Cluster, Dataset
from ringdetect.normalize.names import ThemeIndex
from ringdetect.normalize.people import Resolution


@dataclass
class DetectionResult:
    clusters: list[Cluster]   # selected, non-overlapping, ranked by score
    context: PoolContext
    n_candidates: int

    @property
    def flagged(self) -> list[Cluster]:
        return [c for c in self.clusters if c.flagged]


def select(scored: list[Cluster], ctx: PoolContext, cfg: Config,
           disabled: frozenset[str], fallbacks: list[Cluster] | None = None) -> list[Cluster]:
    """Greedy: best score first. A candidate mostly claimed by a better one is dropped;
    a partly claimed one keeps its unclaimed members and is scored again.

    fallbacks are candidates absorb_subsets folded into a larger one. They get a
    second pass, so that if the larger candidate is dropped, the tighter group
    inside it is not lost with it.
    """
    claimed: set[str] = set()
    chosen: list[Cluster] = []

    def run(queue: list[Cluster]) -> None:
        queue = sorted(queue, key=lambda c: (-c.score, -c.size, c.company_numbers[0]))
        while queue:
            c = queue.pop(0)
            free = [m for m in c.company_numbers if m not in claimed]
            if len(free) == c.size:
                chosen.append(c)
                claimed.update(free)
            elif len(free) >= max(cfg.thresholds.min_cluster_size, c.size / 2):
                again = score_cluster(c.cluster_id, free, c.sources, ctx, cfg, disabled)
                queue.append(again)
                queue.sort(key=lambda x: (-x.score, -x.size, x.company_numbers[0]))

    run(scored)
    run(fallbacks or [])
    chosen = merge_linked(chosen, ctx, cfg, disabled)
    chosen = [trim_boundary(c, ctx, cfg, disabled) for c in chosen]
    chosen.sort(key=lambda x: (-x.score, -x.size, x.company_numbers[0]))
    for i, c in enumerate(chosen, 1):
        c.cluster_id = f"C{i:04d}"
    return chosen


# Signals that tie specific members together. Burst and SIC describe the population
# (on a busy day a quarter of the pool shares the date), so they do not hold a member
# in a cluster on their own.
LINKING_SIGNALS = ("shared_officers", "shared_address", "birth_pattern", "name_theme")


def supporters(c: Cluster) -> set[str]:
    """Members that take part in at least one linking signal adding to the score.

    In a cluster found by a theme block every member carries the theme by
    construction, so there the name evidence does not count as a tie either.
    """
    out: set[str] = set()
    for e in c.evidence:
        if e.signal not in LINKING_SIGNALS or e.contribution <= 0:
            continue
        if e.signal == "name_theme" and e.details.get("mode") == "theme_block":
            continue
        out.update(e.details.get("members", []))
    return out


def trim_boundary(c: Cluster, ctx: PoolContext, cfg: Config,
                  disabled: frozenset[str], rounds: int = 3) -> Cluster:
    """Drop members that no linking signal involves, then rescore.

    Candidate generation can pull in neighbours (companies on the same busy day, or
    with a theme word, next to a real group). If the cluster clears the flag
    threshold without them, it is reported without them and they are listed as
    trimmed. Applied to every selected cluster: an unflagged one can clear the
    threshold once its unrelated members are gone. Otherwise the cluster is
    returned unchanged.
    """
    th = cfg.thresholds.flag_score
    cur = c
    for _ in range(rounds):
        support = supporters(cur)
        keep = [m for m in cur.company_numbers if m in support]
        drop = [m for m in cur.company_numbers if m not in support]
        if not drop or len(keep) < cfg.thresholds.min_cluster_size:
            break
        new = score_cluster(cur.cluster_id, keep, cur.sources, ctx, cfg, disabled)
        if new.score < th:
            break
        new.flagged = len(keep) >= cfg.thresholds.min_cluster_size
        new.trimmed = sorted(cur.trimmed + drop)
        cur = new
    return cur


def _anchors(c: Cluster, ctx: PoolContext) -> set[str]:
    """People/owners and low-volume registered addresses on at least half the cluster."""
    counts: Counter[str] = Counter()
    for cn in c.company_numbers:
        counts.update(f"e:{e}" for e in ctx.company_entities(cn))
        gid = ctx.group_of[cn]
        if not ctx.address_groups[gid].high_volume:
            counts[f"a:{gid}"] += 1
    need = max(2, c.size / 2)
    return {a for a, k in counts.items() if k >= need}


def merge_linked(chosen: list[Cluster], ctx: PoolContext, cfg: Config,
                 disabled: frozenset[str]) -> list[Cluster]:
    """Join flagged clusters that share a person, corporate owner or low-volume address.

    Selection prefers the best-looking slice of a network, so a long ring run by
    one controller can come out as several themed pieces. Two flagged pieces are
    joined when the same anchor is on at least half of each (one incidental shared
    company is not enough) and the union still scores above the flag threshold.
    """
    th = cfg.thresholds.flag_score
    out = list(chosen)
    changed = True
    while changed:
        changed = False
        flagged = [c for c in out if c.score >= th]
        anchors = {id(c): _anchors(c, ctx) for c in flagged}
        for i, a in enumerate(flagged):
            for b in flagged[i + 1:]:
                if not anchors[id(a)] & anchors[id(b)]:
                    continue
                members = sorted(set(a.company_numbers) | set(b.company_numbers))
                if len(members) > cfg.thresholds.max_cluster_size:
                    continue
                sources = sorted(set(a.sources) | set(b.sources))
                union = score_cluster(a.cluster_id, members, sources, ctx, cfg, disabled)
                if union.score >= th:
                    out = [c for c in out if c is not a and c is not b] + [union]
                    changed = True
                    break
            if changed:
                break
    return out


def candidate_groups(ctx: PoolContext, cfg: Config) -> dict[tuple[str, ...], list[str]]:
    """Every candidate group (sorted members) with the generators that proposed it."""
    candidates = graph_candidates(build_graph(ctx), ctx, cfg.seed) + name_candidates(ctx)
    if cfg.thresholds.theme_blocks:
        candidates += theme_block_candidates(ctx)
    merged: dict[tuple[str, ...], list[str]] = {}
    for cand in candidates:
        merged.setdefault(tuple(cand.members), [])
        if cand.source not in merged[tuple(cand.members)]:
            merged[tuple(cand.members)].append(cand.source)
    return merged


def run_detection(ds: Dataset, cfg: Config, theme_index: ThemeIndex,
                  disabled: frozenset[str] = frozenset(),
                  context: PoolContext | None = None,
                  resolution: Resolution | None = None) -> DetectionResult:
    ctx = context or PoolContext(ds, cfg.thresholds, theme_index, resolution)
    merged = candidate_groups(ctx, cfg)
    scored = [score_cluster("tmp", list(m), src, ctx, cfg, disabled)
              for m, src in sorted(merged.items())]
    kept = absorb_subsets(scored)
    kept_ids = {id(c) for c in kept}
    absorbed = [c for c in scored if id(c) not in kept_ids]
    return DetectionResult(clusters=select(kept, ctx, cfg, disabled, absorbed), context=ctx,
                           n_candidates=len(merged))


def absorb_subsets(scored: list[Cluster], tolerance: float = 0.8) -> list[Cluster]:
    """Drop a candidate that a larger candidate contains and nearly matches in score,
    so a 20-company ring is not reported as its best-looking 8-company slice plus
    leftovers. The survivor records both sources."""
    by_size = sorted(scored, key=lambda c: -c.size)
    keep: list[Cluster] = []
    for c in by_size:
        members = set(c.company_numbers)
        # A theme block is a loose net: it never absorbs a tighter cluster inside it.
        parent = next((k for k in keep if members < set(k.company_numbers)
                       and set(k.sources) != {"theme-block"}
                       and k.score >= tolerance * c.score), None)
        if parent is None:
            keep.append(c)
        else:
            parent.sources = sorted(set(parent.sources) | set(c.sources))
    return keep


def write_outputs(result: DetectionResult, out_dir: Path, *, real: bool, title: str
                  ) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = result.context
    json_path = out_dir / "clusters.json"
    payload = {
        "title": title,
        "companies_in_pool": ctx.n,
        "candidates": result.n_candidates,
        "clusters": [cluster_record(c, ctx, real=real) for c in result.clusters],
    }
    json_path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")

    md_path = out_dir / "clusters.md"
    noun = "clusters for review" if real else "flagged clusters"
    lines = [f"# {title}", "",
             f"{ctx.n:,} companies, {result.n_candidates:,} candidate groups, "
             f"{len(result.flagged)} {noun}.", ""]
    for c in result.flagged:
        lines += [cluster_markdown(c, ctx, real=real), ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
