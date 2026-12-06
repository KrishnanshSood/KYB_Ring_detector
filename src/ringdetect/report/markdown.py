"""Writes reports/synthetic_eval.md from the saved per-preset evaluation results."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ringdetect.config import Config
from ringdetect.explain.evidence import SIGNAL_LABELS
from ringdetect.report.figures import DIFFICULTIES

FP_LABELS = {
    "benign_group": "legitimate corporate group",
    "ring_fragment": "piece of a ring that was found as several clusters",
    "duplicate": "second cluster for a ring already found",
    "other": "other (unrelated companies)",
}


def load_previous(eval_dir: Path) -> dict[str, dict]:
    """Results of the previous detector on the same seeds, kept for a before/after table."""
    return load_results(eval_dir / "previous")


def _comparison(results: dict[str, dict], previous: dict[str, dict]) -> list[str]:
    if not previous:
        return []
    label = next(iter(previous.values())).get("label", "previous detector")
    rows = []
    for preset, r in results.items():
        old = previous.get(preset)
        if not old:
            continue
        for name, key in (("rings found", None), ("precision", "precision"),
                          ("recall", "recall"), ("F1", "f1")):
            o, n = old["overall"], r["overall"]
            if key is None:
                rows.append([preset, name, f"{o['true_positives']}/{o['rings']}",
                             f"{n['true_positives']}/{n['rings']}"])
            else:
                rows.append([preset, name, _f(o[key]), _f(n[key])])
        for d in DIFFICULTIES:
            fo, to = old["overall"]["recall_by_difficulty"].get(d, [0, 0])
            fn, tn = r["overall"]["recall_by_difficulty"].get(d, [0, 0])
            rows.append([preset, f"{d} rings", f"{fo}/{to}", f"{fn}/{tn}"])
        fo = old["overall"]["flagged"] - old["overall"]["true_positives"]
        fn = r["overall"]["flagged"] - r["overall"]["true_positives"]
        rows.append([preset, "false positives", str(fo), str(fn)])
        rows.append([preset, "flagged in the clean pool",
                     str(old["benign_only"]["flagged_clusters"]),
                     str(r["benign_only"]["flagged_clusters"])])
    trims = "; ".join(f"{p}: {r['trimmed']['clusters']} flagged "
                      f"cluster{'s' if r['trimmed']['clusters'] != 1 else ''} trimmed "
                      f"({r['trimmed']['companies']} companies removed)"
                      for p, r in results.items() if "trimmed" in r)
    return ["## Before and after the last detector change", "",
            f"Same held-out pools, scored by the {label} and by the current detector.", "",
            *_table(["preset", "measure", "before", "after"], rows), "",
            *([f"Boundary trimming on these pools: {trims}."] if trims else []), ""]


def load_results(eval_dir: Path) -> dict[str, dict]:
    if not eval_dir.exists():
        return {}
    out = {}
    for path in sorted(eval_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        out[data["preset"]] = data
    order = ["default", "realistic"]
    return dict(sorted(out.items(), key=lambda kv: (order.index(kv[0])
                                                    if kv[0] in order else 9, kv[0])))


def _f(x: float) -> str:
    return f"{x:.2f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return (["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
            + ["| " + " | ".join(r) + " |" for r in rows])


def _headline(results: dict[str, dict]) -> list[str]:
    rows = []
    for preset, r in results.items():
        m, b = r["overall"], r["benign_only"]
        rows.append([preset, f"{r['companies_per_pool']:,} over {r['pool_days']} days",
                     f"{m['true_positives']}/{m['rings']}", str(m["flagged"]),
                     _f(m["precision"]), _f(m["recall"]), _f(m["f1"]),
                     _f(m["company_precision"]), _f(m["company_recall"]),
                     f"{b['flagged_clusters']} ({b['flagged_companies']} companies)"])
    return _table(["preset", "pool", "rings found", "clusters flagged", "precision", "recall",
                   "F1", "company precision", "company recall", "flagged in a pool with no rings"],
                  rows)


def _difficulty(results: dict[str, dict]) -> list[str]:
    rows = []
    for d in DIFFICULTIES:
        row = [d]
        for r in results.values():
            found, total = r["overall"]["recall_by_difficulty"].get(d, [0, 0])
            row.append(f"{found}/{total} ({found / total:.2f})" if total else "n/a")
        rows.append(row)
    return _table(["difficulty", *results], rows)


def _false_positives(results: dict[str, dict]) -> list[str]:
    kinds = list(FP_LABELS)
    rows = []
    for k in kinds:
        rows.append([FP_LABELS[k], *(str(r["overall"]["false_positives"].get(k, 0))
                                     for r in results.values())])
    rows.append(["**total false positives**",
                 *(f"**{r['overall']['flagged'] - r['overall']['true_positives']}**"
                   for r in results.values())])
    return _table(["false positive type", *results], rows)


def _clean_pool(preset: str, b: dict) -> str:
    n = b["flagged_clusters"]
    kinds = ", ".join(f"{FP_LABELS.get(k, k)} {v}" for k, v in b["by_type"].items())
    return (f"{preset}: {n} flagged cluster{'s' if n != 1 else ''} of "
            f"{b['companies']:,} companies" + (f" ({kinds})" if kinds else ""))


def _fp_detail(results: dict[str, dict]) -> list[str]:
    rows = []
    for preset, r in results.items():
        for fp in r.get("false_positive_detail", []):
            if fp["kind"] != "other":
                continue
            sig = ", ".join(f"{SIGNAL_LABELS.get(s, s).lower()} {v:+.2f}"
                            for s, v in sorted(fp["signals"].items(), key=lambda kv: -kv[1]))
            rows.append([preset, str(fp["seed"]), str(fp["size"]), f"{fp['score']:.2f}", sig])
    if not rows:
        return []
    return ["The \"other\" false positives, with what pushed each over the threshold:", "",
            *_table(["preset", "seed", "size", "score", "contributions"], rows), ""]


def _misses(results: dict[str, dict]) -> list[str]:
    rows = []
    for preset, r in results.items():
        for m in r.get("missed_rings", []):
            best = (f"{m['best_cluster_overlap']} of {m['size']} in a cluster of "
                    f"{m['best_cluster_size']} scoring {m['best_cluster_score']:.2f}"
                    if m["best_cluster_score"] is not None else "no candidate group")
            rows.append([preset, m["difficulty"], str(m["size"]),
                         ", ".join(f for f in m["features"]), best])
    if not rows:
        return ["Every ring was found."]
    lines = ["Planted features of each missed ring, and the best candidate group that "
             "contained part of it.", "",
             *_table(["preset", "difficulty", "size", "planted features", "best candidate"],
                     rows), ""]
    all_misses = [m for r in results.values() for m in r.get("missed_rings", [])]
    near = sum(1 for m in all_misses if m["best_cluster_score"] is not None
               and m["best_cluster_overlap"] >= m["size"] / 2 and m["best_cluster_score"] >= 1.5)
    lost = sum(1 for m in all_misses if m["best_cluster_score"] is None
               or m["best_cluster_overlap"] < m["size"] / 2 or m["best_cluster_score"] < 1.0)
    lines.append(f"Of {len(all_misses)} misses, {near} were assembled as a group (at least "
                 f"half the ring in one cluster) but scored between 1.5 and the threshold, and "
                 f"{lost} were never assembled or scored under 1.0, typically rings linked "
                 "only by a name theme or a burst on a busy day. Hard rings carry two or "
                 "three planted features, each on about three quarters of the members.")
    return lines


def _curve(r: dict) -> list[str]:
    rows = []
    for p in r["pr_curve"]:
        mark = " (used)" if abs(p["threshold"] - r["threshold"]) < 1e-9 else ""
        rows.append([f"{p['threshold']:.1f}{mark}", str(p["flagged"]), _f(p["precision"]),
                     _f(p["recall"]), _f(p["f1"])])
    return _table(["threshold", "flagged", "precision", "recall", "F1"], rows)


def _ablation(results: dict[str, dict]) -> list[str]:
    with_ab = {p: r for p, r in results.items() if "ablation" in r}
    if not with_ab:
        return ["Ablation was not run."]
    names = list(next(iter(with_ab.values()))["ablation"])
    header = ["dropped component"]
    for p in with_ab:
        header += [f"{p} F1", f"{p} change", f"{p} P / R"]
    rows = [["none (full detector)", *sum(([_f(r["overall"]["f1"]), "", f"{_f(r['overall']['precision'])} / {_f(r['overall']['recall'])}"] for r in with_ab.values()), [])]]  # noqa: E501
    for n in names:
        row = [n]
        for r in with_ab.values():
            a, full = r["ablation"][n], r["overall"]["f1"]
            row += [_f(a["f1"]), f"{round(a['f1'] - full, 2) + 0.0:+.2f}",
                    f"{_f(a['precision'])} / {_f(a['recall'])}"]
        rows.append(row)
    return _table(header, rows)


def _theme_blocks(results: dict[str, dict]) -> list[str]:
    key = "theme_blocks (candidates)"
    lines = []
    for preset, r in results.items():
        a = r.get("ablation", {}).get(key)
        if not a:
            continue
        m = r["overall"]
        if (a["true_positives"], a["flagged"]) == (m["true_positives"], m["flagged"]):
            lines.append(f"- **{preset}**: no difference on these pools. With or without "
                         f"theme blocks, {m['true_positives']}/{m['rings']} rings are found "
                         f"and {m['flagged'] - m['true_positives']} clusters are false "
                         "positives: the blocks neither found an extra ring nor let a "
                         "decoy through.")
            continue
        d_rings = m["true_positives"] - a["true_positives"]
        d_fp = (m["flagged"] - m["true_positives"]) - (a["flagged"] - a["true_positives"])
        effect = (f"{'gained' if d_rings > 0 else 'cost'} {abs(d_rings)} "
                  f"ring{'s' if abs(d_rings) != 1 else ''}" if d_rings else "found no extra ring")
        fp = (f"{'added' if d_fp > 0 else 'removed'} {abs(d_fp)} false "
              f"positive{'s' if abs(d_fp) != 1 else ''}" if d_fp else "left false "
              "positives unchanged")
        lines.append(f"- **{preset}**: with theme blocks {m['true_positives']}/{m['rings']} "
                     f"rings at precision {_f(m['precision'])}; without them "
                     f"{a['true_positives']}/{a['rings']} at precision {_f(a['precision'])}. "
                     f"The blocks {effect} and {fp}: a block can claim companies that a "
                     "tighter candidate would have reported.")
    return lines


def _example(results: dict[str, dict]) -> list[str]:
    r = results.get("default") or next(iter(results.values()))
    ex = next((e for e in r.get("examples", []) if e["kind"] == "medium"), None) \
        or next((e for e in r.get("examples", []) if e["kind"] in DIFFICULTIES), None)
    if not ex:
        return ["No ring was flagged in the first pool."]
    lines = [f"A **{ex['kind']}** ring from the first held-out pool of the "
             f"`{r['preset']}` preset: {ex['size']} companies, score {ex['score']:.2f} "
             f"(flag threshold {r['threshold']}). First names: "
             + "; ".join(ex["names"]) + ".", "",
             "| signal | score | weight | contribution | evidence |",
             "|---|---:|---:|---:|---|"]
    for e in ex["evidence"]:
        msg = "<br>".join(e["messages"][:3]).replace("|", "/")
        lines.append(f"| {SIGNAL_LABELS.get(e['signal'], e['signal'])} | {e['score']:.2f} | "
                     f"{e['weight']:+.1f} | {e['contribution']:+.2f} | {msg} |")
    fp = next((e for e in r.get("examples", []) if e["kind"].startswith("false positive")),
              None)
    if fp:
        lines += ["", f"The highest-ranked false positive in that pool, for contrast "
                      f"({fp['kind']}, {fp['size']} companies, score {fp['score']:.2f}):", ""]
        for e in fp["evidence"]:
            lines.append(f"- {SIGNAL_LABELS.get(e['signal'], e['signal'])} "
                         f"({e['contribution']:+.2f}): {e['messages'][0]}")
    return lines


def write_synthetic_eval(results: dict[str, dict], cfg: Config, path: Path,
                         figures: dict[str, Path]) -> Path:
    first = next(iter(results.values()))
    seeds = ", ".join(str(s) for s in first["seeds"])

    def fig(name: str, alt: str) -> list[str]:
        if name not in figures:
            return []
        rel = Path(os.path.relpath(figures[name], path.parent)).as_posix()
        return [f"![{alt}]({rel})", ""]

    synth = cfg.synth
    lines = [
        "# Synthetic evaluation",
        "",
        "Generated by `ringdetect eval --preset <name>`; rebuild with `ringdetect report`. "
        "Every number below comes from pools generated fresh from held-out seeds, "
        "with ground truth read only from `labels.json`.",
        "",
        *_comparison(results, load_previous(path.parent / "eval")),
        "## Setup",
        "",
        f"- Held-out seeds: {seeds} (one pool per seed, per preset), plus one pool with no "
        f"rings (seed {first['benign_only']['seed']}) to measure false positives on clean data.",
        f"- Each pool has {synth.n_rings} planted rings (mix easy "
        f"{synth.difficulty_mix['easy']:.0%}, medium {synth.difficulty_mix['medium']:.0%}, "
        f"hard {synth.difficulty_mix['hard']:.0%}; {synth.long_tail_rings} long rings of "
        f"{synth.long_tail_size.min} to {synth.long_tail_size.max} companies), "
        f"{synth.benign_groups} legitimate corporate groups and about "
        f"{synth.multi_director_share:.0%} serial directors as decoys.",
        "- `default` spreads the pool over 30 days. `realistic` packs the same number of "
        "companies into 4 days, close to real UK daily volume, so same-day bursts and "
        "themed names occur by chance far more often.",
        f"- A cluster is flagged at score {first['threshold']} or more. It counts as finding "
        "a ring when at least half of the cluster is in the ring and it covers at least "
        "half of the ring; each ring is found at most once.",
        "- Precision and recall are micro-averaged: counts are pooled over seeds, then divided.",
        "",
        "## Results",
        "",
        *_headline(results),
        "",
        "Company precision and recall count companies in flagged clusters against "
        "companies in rings, averaged over pools.",
        "",
        "### Recall by difficulty",
        "",
        *_difficulty(results),
        "",
        *fig("recall_by_difficulty", "Recall by difficulty"),
        "### False positives by type",
        "",
        *_false_positives(results),
        "",
        "Clean pool (no rings planted): "
        + "; ".join(_clean_pool(p, r["benign_only"]) for p, r in results.items()) + ".",
        "",
        *_fp_detail(results),
        "### Precision and recall over the flag threshold",
        "",
        *fig("pr_curve", "Precision and recall over the flag threshold"),
    ]
    for preset, r in results.items():
        lines += [f"**{preset}**", "", *_curve(r), ""]
    lines += [
        "### Ablation: drop one component at a time",
        "",
        "Each row reruns detection on the same pools with one signal switched off (or, "
        "last row, without theme-block candidates), at the same threshold. A negative "
        "change means the component helps.",
        "",
        *_ablation(results),
        "",
        *fig("ablation", "Change in F1 when each component is dropped"),
        "### Theme-block candidates: the trade-off",
        "",
        "Theme blocks propose groups of same-theme names incorporated within a few days, "
        "for rings that share no person or address. They add many candidate groups; the "
        "question is whether they add flagged false positives.",
        "",
        *_theme_blocks(results),
        "",
        "### Missed rings",
        "",
        *_misses(results),
        "",
        "## Worked example",
        "",
        *_example(results),
        "",
        "## How the evaluation was kept honest",
        "",
        "- The detector was developed on seed 42 and dev seeds 11 to 13. Seeds 101 to 103 "
        "(and clean-pool seed 201) were run once during development and retired. Seeds 301 "
        "to 303 (clean pool 401) were the first held-out run: default precision 0.91, "
        "recall 0.82, F1 0.86; realistic 0.90, 0.78, 0.84. Inspecting the missed rings in "
        "that run found a selection bug (below), so those seeds were retired too and the "
        "numbers in this report come from seeds that were not run before it was written.",
        "- Bug found on the 301 to 303 run: when a tight candidate (for example 5 companies "
        "on one address, score 7.35) was folded into a larger overlapping candidate, and "
        "the larger one was later dropped because other clusters had claimed half of it, "
        "the tight group was lost. Absorbed candidates are now a fallback pass in "
        "selection. This fixes a defect; it does not tune a weight or threshold.",
        "- Seeds 501 to 503 (clean pool 601) produced the milestone 5 report. Its misses "
        "included rings found inside larger clusters, which led to boundary trimming (a "
        "member must take part in a shared officer, shared address, birth pattern or name "
        "theme) and a stricter rule for joining flagged pieces (the shared person or "
        "address must be on half of each). Those seeds were retired as well; the before "
        "and after table of the milestone 5 review scored fresh seeds 701 to 706 with "
        "both detectors; trimming did not fire on any of them.",
        "- Milestone 6 changed the detector after looking at real Companies House data "
        "(1 December 2026): brand stems fold plurals, UK registry spellings are "
        "normalised, and generic name templates count a quarter of a semantic theme. "
        "Seeds 701 to 706 were retired; the before and after table above scores fresh "
        "seeds with the detector before and after those changes.",
        "- Milestone 7 changed the detector again, designed on real Companies House data "
        "(1 to 4 December 2026), not on these seeds: shared officers and shared address "
        "together count at most 1.8, the burst is counted from each linking officer's full "
        "appointment history, and an older brand company with filed accounts counts "
        "towards a legitimate group. The synthetic generator gained appointment histories "
        "for the same reason (its pools are otherwise unchanged). The before and after "
        "table above scores seeds 901 to 906 again, so these seeds have now been seen "
        "twice; no setting was chosen on them.",
        "- Fixes made on dev seeds before the held-out run, each general rather than "
        "seed-specific: one shared individual with no other strong signal counts at half "
        "weight (serial directors); flagged pieces of one network are merged when they "
        "share a person or a low-volume address and the union still scores above the "
        "threshold (long rings came out in pieces); officers whose companies share a "
        "corporate owner corroborate a person match (a group director at a busy agent "
        "address was split into several people, which faked a birth-date pattern).",
        "- The generator and the detector were written by the same author, so the planted "
        "rings test the signals they were designed around. These numbers say the pipeline "
        "works as intended on that data; they are not an estimate of real-world precision.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
