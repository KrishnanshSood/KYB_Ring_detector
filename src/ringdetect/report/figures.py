"""Static charts for the evaluation report and README (PNG, matplotlib).

Colours come from a validated categorical palette (slots 1-3 pass colour-blind
separation checks as a set). Every series is also labelled directly, so colour is
never the only cue. One y-axis per chart; presets are drawn as small multiples.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
PRESET_COLORS = {"default": BLUE, "realistic": ORANGE}
DIFFICULTIES = ("easy", "medium", "hard")


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _presets(results: dict[str, dict]) -> list[str]:
    order = ["default", "realistic"]
    return [p for p in order if p in results] + sorted(p for p in results if p not in order)


def pr_curve(results: dict[str, dict], path: Path) -> Path:
    presets = _presets(results)
    fig, axes = plt.subplots(1, len(presets), figsize=(4.6 * len(presets), 3.4), sharey=True,
                             squeeze=False)
    for ax, preset in zip(axes[0], presets, strict=True):
        r = results[preset]
        pts = r["pr_curve"]
        xs = [p["threshold"] for p in pts]
        for key, color in (("precision", BLUE), ("recall", ORANGE)):
            ys = [p[key] for p in pts]
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4)
            ax.annotate(key, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        ax.axvline(r["threshold"], color=TEXT_2, linewidth=1, linestyle="--")
        ax.annotate(f"flag threshold {r['threshold']}", (r["threshold"], 0.04),
                    xytext=(4, 0), textcoords="offset points", fontsize=8, color=TEXT_2)
        _style(ax)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(min(xs) - 0.2, max(xs) + 1.3)
        ax.set_title(f"{preset} preset", fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("cluster score threshold", fontsize=9, color=TEXT_2)
    axes[0][0].set_ylabel("cluster-level precision / recall", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def recall_by_difficulty(results: dict[str, dict], path: Path) -> Path:
    presets = _presets(results)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    width = 0.8 / len(presets)
    for i, preset in enumerate(presets):
        cells = results[preset]["overall"]["recall_by_difficulty"]
        xs, ys, labels = [], [], []
        for j, d in enumerate(DIFFICULTIES):
            found, total = cells.get(d, [0, 0])
            xs.append(j + (i - (len(presets) - 1) / 2) * width)
            ys.append(found / total if total else 0.0)
            labels.append(f"{found}/{total}")
        color = PRESET_COLORS.get(preset, AQUA)
        bars = ax.bar(xs, ys, width=width * 0.92, color=color, label=preset)
        for bar, lab in zip(bars, labels, strict=True):
            ax.annotate(lab, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8, color=TEXT)
    _style(ax)
    ax.set_xticks(range(len(DIFFICULTIES)), DIFFICULTIES)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("rings found (recall)", fontsize=9, color=TEXT_2)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncols=len(presets),
              bbox_to_anchor=(1, 1.12))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def ablation(results: dict[str, dict], path: Path) -> Path:
    presets = [p for p in _presets(results) if "ablation" in results[p]]
    fig, axes = plt.subplots(1, len(presets), figsize=(4.8 * len(presets), 3.6), sharey=True,
                             squeeze=False)
    for ax, preset in zip(axes[0], presets, strict=True):
        r = results[preset]
        full = r["overall"]["f1"]
        names = list(r["ablation"])
        deltas = [round(r["ablation"][n]["f1"] - full, 2) + 0.0 for n in names]  # no -0.00
        ys = range(len(names))
        ax.barh(list(ys), deltas, height=0.6, color=PRESET_COLORS.get(preset, AQUA))
        for y, d in zip(ys, deltas, strict=True):
            ax.annotate(f"{d:+.2f}", (d, y), xytext=(4 if d >= 0 else -4, 0),
                        textcoords="offset points", va="center",
                        ha="left" if d >= 0 else "right", fontsize=8, color=TEXT)
        ax.axvline(0, color=TEXT_2, linewidth=1)
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_yticks(list(ys), [f"without {n}" for n in names])
        lo, hi = min(deltas + [0]), max(deltas + [0])
        pad = max(0.04, (hi - lo) * 0.25)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(f"{preset} preset (full F1 {full:.2f})", fontsize=10, color=TEXT,
                     loc="left")
        ax.set_xlabel("change in cluster F1", fontsize=9, color=TEXT_2)
    axes[0][0].invert_yaxis()  # shared y-axis: invert once, first component on top
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_figures(results: dict[str, dict], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "pr_curve": pr_curve(results, out_dir / "pr_curve.png"),
        "recall_by_difficulty": recall_by_difficulty(results,
                                                     out_dir / "recall_by_difficulty.png"),
    }
    if any("ablation" in r for r in results.values()):
        figures["ablation"] = ablation(results, out_dir / "ablation.png")
    return figures
