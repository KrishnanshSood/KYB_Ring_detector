"""Detection end to end: context -> graph -> candidates -> score -> select."""

from __future__ import annotations

import json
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
           disabled: frozenset[str]) -> list[Cluster]:
    """Greedy: best score first. A candidate mostly claimed by a better one is dropped;
    a partly claimed one keeps its unclaimed members and is scored again."""
    claimed: set[str] = set()
    chosen: list[Cluster] = []
    queue = sorted(scored, key=lambda c: (-c.score, -c.size, c.company_numbers[0]))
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
    for i, c in enumerate(chosen, 1):
        c.cluster_id = f"C{i:04d}"
    return chosen


def run_detection(ds: Dataset, cfg: Config, theme_index: ThemeIndex,
                  disabled: frozenset[str] = frozenset(),
                  context: PoolContext | None = None,
                  resolution: Resolution | None = None) -> DetectionResult:
    ctx = context or PoolContext(ds, cfg.thresholds, theme_index, resolution)
    g = build_graph(ctx)
    candidates = graph_candidates(g, ctx, cfg.seed) + name_candidates(ctx)
    if cfg.thresholds.theme_blocks:
        candidates += theme_block_candidates(ctx)

    merged: dict[tuple[str, ...], list[str]] = {}
    for cand in candidates:
        merged.setdefault(tuple(cand.members), [])
        if cand.source not in merged[tuple(cand.members)]:
            merged[tuple(cand.members)].append(cand.source)
    scored = [score_cluster("tmp", list(m), src, ctx, cfg, disabled)
              for m, src in sorted(merged.items())]
    scored = absorb_subsets(scored)
    return DetectionResult(clusters=select(scored, ctx, cfg, disabled), context=ctx,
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
