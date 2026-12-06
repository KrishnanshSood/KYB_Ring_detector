"""Run the synthetic evaluation for one preset and return plain JSON-able results."""

from __future__ import annotations

import time

from ringdetect.config import Config
from ringdetect.detect.pipeline import run_detection
from ringdetect.evaluate.ablation import ablate
from ringdetect.evaluate.metrics import Metrics, classify, combine, evaluate, pr_curve
from ringdetect.features.graph import PoolContext
from ringdetect.normalize.names import build_theme_index, load_lexicon
from ringdetect.synth.generator import generate


def run_preset(cfg: Config, preset: str, seeds: list[int] | None = None,
               ablation: bool = True, log=print) -> dict:
    seeds = seeds or cfg.evaluation.seeds
    lexicon = load_lexicon(cfg.paths.theme_lexicon)
    index = build_theme_index(lexicon)
    synth_cfg = cfg.synth_preset(preset)
    threshold = cfg.thresholds.flag_score

    per_seed: list[Metrics] = []
    curves: list[list[dict]] = []
    ablations: list[dict[str, Metrics]] = []
    examples: list[dict] = []
    misses: list[dict] = []
    fp_detail: list[dict] = []
    trimmed = {"clusters": 0, "companies": 0}
    timings = []
    for seed in seeds:
        start = time.perf_counter()
        ds, labels = generate(synth_cfg, seed, lexicon)
        ctx = PoolContext(ds, cfg.thresholds, index)
        result = run_detection(ds, cfg, index, context=ctx)
        timings.append(time.perf_counter() - start)
        m = evaluate(result.clusters, labels, threshold)
        per_seed.append(m)
        curves.append(pr_curve(result.clusters, labels, cfg.evaluation.curve_thresholds))
        log(f"  seed {seed}: {m.true_positives}/{m.rings} rings, {m.flagged} flagged, "
            f"P={m.precision:.2f} R={m.recall:.2f} F1={m.f1:.2f} ({timings[-1]:.1f}s)")
        if not examples:
            examples = _examples(result, labels, threshold)
        for c in result.clusters:
            if c.trimmed and c.score >= threshold:
                trimmed["clusters"] += 1
                trimmed["companies"] += len(c.trimmed)
        m_miss, m_fp = _misses_and_fps(result, labels, threshold)
        misses += [{"seed": seed, **x} for x in m_miss]
        fp_detail += [{"seed": seed, **x} for x in m_fp]
        if ablation:
            ablations.append(ablate(ds, labels, cfg, index, ctx))

    benign_cfg = synth_cfg.model_copy(update={"n_rings": 0})
    ds, labels = generate(benign_cfg, cfg.evaluation.benign_only_seed, lexicon)
    benign = run_detection(ds, cfg, index)
    benign_flagged = [c for c in benign.clusters if c.score >= threshold]
    fp_kinds = [o.kind for o in classify(benign.clusters, labels, threshold)]
    log(f"  benign-only pool: {len(benign_flagged)} flagged clusters")

    total = combine(per_seed)
    out = {
        "preset": preset,
        "seeds": seeds,
        "companies_per_pool": len(ds.companies),
        "pool_days": synth_cfg.days,
        "threshold": threshold,
        "overall": total.to_dict(),
        "per_seed": [m.to_dict() for m in per_seed],
        "pr_curve": _average_curves(curves),
        "benign_only": {
            "seed": cfg.evaluation.benign_only_seed,
            "companies": len(ds.companies),
            "flagged_clusters": len(benign_flagged),
            "flagged_companies": sum(c.size for c in benign_flagged),
            "by_type": {k: fp_kinds.count(k) for k in sorted(set(fp_kinds))},
        },
        "examples": examples,
        "missed_rings": misses,
        "trimmed": trimmed,
        "false_positive_detail": fp_detail,
    }
    if ablation:
        variants = ablations[0].keys()
        out["ablation"] = {
            v: combine([a[v] for a in ablations]).to_dict() for v in variants}
    return out


def _average_curves(curves: list[list[dict]]) -> list[dict]:
    """Micro-average over seeds at each threshold: pool the counts, then divide."""
    out = []
    for i, point in enumerate(curves[0]):
        pts = [c[i] for c in curves]
        flagged = sum(p["flagged"] for p in pts)
        tp = sum(p["true_positives"] for p in pts)
        rings = sum(p["rings"] for p in pts)
        precision = tp / flagged if flagged else 1.0
        recall = tp / rings if rings else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.append({"threshold": point["threshold"], "precision": precision,
                    "recall": recall, "f1": f1, "flagged": flagged, "true_positives": tp,
                    "rings": rings})
    return out


def _misses_and_fps(result, labels, threshold: float) -> tuple[list[dict], list[dict]]:
    """Why each ring was missed (its best cluster) and what each false positive fired."""
    outcomes = classify(result.clusters, labels, threshold)
    found = {o.ring_id for o in outcomes if o.ring_id}
    misses = []
    for r in labels.rings:
        if r.ring_id in found:
            continue
        ring = set(r.company_numbers)
        best = max(result.clusters, key=lambda c: (len(ring & set(c.company_numbers)), c.score),
                   default=None)
        overlap = len(ring & set(best.company_numbers)) if best else 0
        misses.append({"difficulty": r.difficulty, "size": len(ring),
                       "features": r.features,
                       "best_cluster_overlap": overlap,
                       "best_cluster_size": best.size if best and overlap else 0,
                       "best_cluster_score": best.score if best and overlap else None})
    by_id = {c.cluster_id: c for c in result.clusters}
    fps = []
    for o in outcomes:
        if o.kind == "ring":
            continue
        c = by_id[o.cluster_id]
        fps.append({"kind": o.kind, "size": c.size, "score": c.score,
                    "signals": {e.signal: e.contribution for e in c.evidence
                                if e.contribution}})
    return misses, fps


def _examples(result, labels, threshold: float) -> list[dict]:
    """One flagged ring per difficulty, plus the top false positive, for the report."""
    outcomes = {o.cluster_id: o for o in classify(result.clusters, labels, threshold)}
    difficulty = {r.ring_id: r.difficulty for r in labels.rings}
    picked: dict[str, dict] = {}
    for c in result.clusters:
        o = outcomes.get(c.cluster_id)
        if o is None:
            continue
        key = difficulty[o.ring_id] if o.kind == "ring" else f"false positive ({o.kind})"
        if key not in picked:
            picked[key] = {
                "kind": key, "score": c.score, "size": c.size,
                "names": [result.context.companies[cn].name for cn in c.company_numbers[:5]],
                "evidence": [{"signal": e.signal, "score": e.score, "weight": e.weight,
                              "contribution": e.contribution, "messages": e.messages}
                             for e in c.evidence if e.score > 0],
            }
    order = ["easy", "medium", "hard"]
    return sorted(picked.values(), key=lambda x: (order.index(x["kind"])
                                                  if x["kind"] in order else 9, x["kind"]))
