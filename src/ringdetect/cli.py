"""Command-line interface: ringdetect synth | fetch | detect | eval | report."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import typer
from rich.console import Console

from ringdetect.config import DEFAULT_CONFIG, load_config

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Find suspicious clusters of new companies that look clean one by one.",
)
console = Console()

ConfigOpt = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Path to the YAML config.")


def _not_yet(command: str, milestone: int) -> None:
    console.print(f"[yellow]`{command}` is not implemented yet (milestone {milestone}).[/yellow]")
    raise typer.Exit(code=1)


@app.command()
def synth(
    config: Path = ConfigOpt,
    preset: str = typer.Option("default", help="Synth preset: default or realistic."),
    n_companies: int | None = typer.Option(None, help="Override synth.n_companies."),
    n_rings: int | None = typer.Option(None, help="Override synth.n_rings."),
    seed: int | None = typer.Option(None, help="Override the random seed."),
    benign_only: bool = typer.Option(False, help="Generate a pool with no planted rings."),
    out_dir: Path | None = typer.Option(None, "--out", help="Output dir (default from config)."),
) -> None:
    """Generate a synthetic pool with planted fraud rings."""
    from ringdetect.io import save_dataset
    from ringdetect.normalize.names import load_lexicon
    from ringdetect.synth.generator import generate
    from ringdetect.synth.labels import save_labels
    from ringdetect.synth.stats import summarize

    cfg = load_config(config)
    updates = {k: v for k, v in {"n_companies": n_companies, "n_rings": n_rings}.items()
               if v is not None}
    if benign_only:
        updates["n_rings"] = 0
    synth_cfg = cfg.synth_preset(preset).model_copy(update=updates)
    seed = cfg.seed if seed is None else seed

    with console.status(f"Generating synthetic pool (preset {preset})..."):
        dataset, labels = generate(synth_cfg, seed, load_lexicon(cfg.paths.theme_lexicon))
    out = out_dir or cfg.paths.synthetic_dir / preset
    ds_path = save_dataset(dataset, out)
    lb_path = save_labels(labels, out)
    _print_summary(summarize(dataset, labels))
    console.print()
    console.print(f"Wrote {ds_path} and {lb_path} (labels are read by `eval` only).")


def _print_summary(s: dict) -> None:
    from rich.table import Table

    t = Table(title="Synthetic pool", show_header=False)
    t.add_column(style="bold")
    t.add_column()
    rows = [
        ("Companies", f"{s['companies']:,} ({s['benign_companies']:,} benign, "
                      f"{s['ring_companies']:,} in rings)"),
        ("Incorporation dates", f"{s['date_range'][0]} to {s['date_range'][1]}, "
                                f"mean {s['per_day_mean']:.0f}/day, max {s['per_day_max']}/day"),
        ("Officer records", f"{s['officer_records']:,}  roles {s['by_role']}"),
        ("Officer kinds", str(s["by_kind"])),
        ("Resigned appointments", f"{s['resigned']:,}"),
        ("True people and entities", f"{s['distinct_entities']:,}"),
        ("Directors on 2+ companies", f"{s['multi_company_directors']:,} of "
                                      f"{s['individual_directors']:,} "
                                      f"({s['multi_company_directors_benign']:,} benign)"),
        ("Distinct raw addresses", f"{s['distinct_addresses_raw']:,}; top 15 hold "
                                   f"{s['top15_address_share']:.0%} of companies"),
        ("Benign look-alike groups", f"{s['benign_groups']} groups, "
                                     f"{s['benign_group_companies']} companies"),
        ("Rings", f"{s['rings']}  {s['rings_by_difficulty']}"),
    ]
    if s["ring_size"]:
        lo, mean, hi = s["ring_size"]
        rows.append(("Ring size", f"min {lo}, mean {mean:.1f}, max {hi}"))
        rows.append(("Planted features", str(s["feature_counts"])))
    for r in rows:
        t.add_row(*r)
    console.print(t)
    for diff, (rid, feats, names) in s["ring_examples"].items():
        console.print(f"[bold]{diff}[/bold] {rid} {feats}: {', '.join(names)}")


@app.command()
def fetch(
    date_from: date = typer.Option(..., "--from", formats=["%Y-%m-%d"], help="First day."),
    date_to: date = typer.Option(..., "--to", formats=["%Y-%m-%d"], help="Last day."),
    config: Path = ConfigOpt,
    dry_run: bool = typer.Option(False, help="Only estimate the request count."),
) -> None:
    """Pull UK incorporations, officers and PSCs from Companies House (cached)."""
    load_config(config)
    _not_yet("fetch", 6)


@app.command()
def detect(
    config: Path = ConfigOpt,
    source: str = typer.Option("synthetic", help="synthetic or real."),
    preset: str = typer.Option("default", help="Synthetic preset to run on."),
    top: int = typer.Option(5, help="Print the top N clusters with evidence."),
) -> None:
    """Score candidate clusters; write data/processed/<preset>/clusters.json and .md."""
    import time

    from ringdetect.detect.pipeline import run_detection, write_outputs
    from ringdetect.io import load_dataset
    from ringdetect.normalize.names import build_theme_index, load_lexicon

    cfg = load_config(config)
    if source != "synthetic":
        _not_yet("detect --source real", 6)
    ds = load_dataset(cfg.paths.synthetic_dir / preset)
    index = build_theme_index(load_lexicon(cfg.paths.theme_lexicon))
    start = time.perf_counter()
    with console.status(f"Detecting on preset {preset}..."):
        result = run_detection(ds, cfg, index)
    elapsed = time.perf_counter() - start
    paths = write_outputs(result, cfg.paths.processed_dir / preset, real=False,
                          title=f"Synthetic pool, preset {preset}")
    console.print(f"{len(ds.companies):,} companies, {result.n_candidates:,} candidates, "
                  f"{len(result.flagged)} flagged (score >= {cfg.thresholds.flag_score}) "
                  f"in {elapsed:.1f}s")
    for c in result.clusters[:top]:
        _print_cluster(c, result.context)
    console.print(f"Wrote {paths[0]} and {paths[1]}")


def _print_cluster(c, ctx) -> None:
    from ringdetect.explain.evidence import SIGNAL_LABELS

    status = "FLAGGED" if c.flagged else "not flagged"
    console.print(f"\n[bold]{c.cluster_id}[/bold]  score {c.score:.2f}  {status}  "
                  f"{c.size} companies  (found by {', '.join(c.sources)})")
    for e in c.evidence:
        if e.score <= 0:
            continue
        console.print(f"  [cyan]{SIGNAL_LABELS[e.signal]}[/cyan] "
                      f"{e.score:.2f} x {e.weight:g} = {e.contribution:.2f}")
        for m in e.messages:
            console.print(f"    - {m}")
    names = [ctx.companies[cn].name for cn in c.company_numbers[:6]]
    more = f" ... +{c.size - 6}" if c.size > 6 else ""
    console.print(f"  [dim]{'; '.join(names)}{more}[/dim]")


@app.command("eval")
def evaluate(
    config: Path = ConfigOpt,
    preset: str = typer.Option("default", help="Synthetic preset to evaluate."),
    ablation: bool = typer.Option(True, help="Also run the drop-one-signal ablation."),
    seeds: str = typer.Option("", help="Comma-separated seeds (default: evaluation.seeds)."),
) -> None:
    """Precision, recall and F1 against planted rings on fresh held-out pools.

    Writes reports/eval/<preset>.json, then rebuilds reports/synthetic_eval.md and
    the figures from every preset evaluated so far.
    """
    import json

    from rich.table import Table

    from ringdetect.evaluate.runner import run_preset

    cfg = load_config(config)
    try:
        cfg.synth_preset(preset)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    seed_list = [int(s) for s in seeds.split(",") if s.strip()] or None
    console.print(f"Evaluating preset [bold]{preset}[/bold] on seeds "
                  f"{seed_list or cfg.evaluation.seeds}")
    result = run_preset(cfg, preset, seeds=seed_list, ablation=ablation,
                        log=lambda m: console.print(m))

    out_dir = cfg.paths.reports_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{preset}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")

    m = result["overall"]
    t = Table(title=f"Preset {preset}: {len(result['seeds'])} held-out pools, "
                    f"threshold {result['threshold']}")
    for col in ("", "found", "precision", "recall", "F1"):
        t.add_column(col, justify="left" if not col else "right")
    t.add_row("all rings", f"{m['true_positives']}/{m['rings']}", f"{m['precision']:.2f}",
              f"{m['recall']:.2f}", f"{m['f1']:.2f}")
    for d, (found, total) in m["recall_by_difficulty"].items():
        t.add_row(f"  {d}", f"{found}/{total}", "", f"{found / total:.2f}", "")
    console.print(t)
    console.print(f"False positives by type: {m['false_positives']}")
    b = result["benign_only"]
    console.print(f"Pool with no rings: {b['flagged_clusters']} flagged clusters "
                  f"({b['flagged_companies']} of {b['companies']:,} companies)")
    console.print(f"Wrote {path}")
    _rebuild_reports(cfg)


def _rebuild_reports(cfg) -> None:
    from ringdetect.report.figures import write_figures
    from ringdetect.report.markdown import load_results, write_synthetic_eval

    results = load_results(cfg.paths.reports_dir / "eval")
    if not results:
        console.print("[yellow]No evaluation results yet: run `ringdetect eval` first.[/yellow]")
        raise typer.Exit(code=1)
    figures = write_figures(results, cfg.paths.reports_dir / "figures")
    md = write_synthetic_eval(results, cfg, cfg.paths.reports_dir / "synthetic_eval.md",
                              figures)
    console.print(f"Wrote {md} and {len(figures)} figures")


@app.command("eval-er")
def eval_er(
    config: Path = ConfigOpt,
    preset: str = typer.Option("default", help="Synthetic preset to evaluate."),
) -> None:
    """Pairwise precision and recall of officer entity resolution against labels.json.

    A regression check, not a headline: the generator and the resolver share assumptions.
    """
    import time

    from rich.table import Table

    from ringdetect.evaluate.er import evaluate_resolution
    from ringdetect.evaluate.labels import load_labels
    from ringdetect.io import load_dataset
    from ringdetect.normalize.people import resolve_officers

    cfg = load_config(config)
    directory = cfg.paths.synthetic_dir / preset
    ds, labels = load_dataset(directory), load_labels(directory)
    start = time.perf_counter()
    res = resolve_officers(ds.officers, cfg.thresholds.person_match_min_confidence)
    elapsed = time.perf_counter() - start
    rep = evaluate_resolution(ds, labels, res)

    t = Table(title=f"Entity resolution, preset {preset} ({len(ds.officers):,} records, "
                    f"{elapsed:.1f}s)")
    for col in ("records", "true pairs", "predicted pairs", "precision", "recall"):
        t.add_column(col, justify="left" if col == "records" else "right")
    for name, s in rep.scores.items():
        t.add_row(name, f"{s.true_pairs:,}", f"{s.predicted_pairs:,}", f"{s.precision:.4f}",
                  f"{s.recall:.4f}")
    console.print(t)
    console.print(f"Namesake pairs wrongly merged: {rep.namesakes_merged} of "
                  f"{rep.namesake_pairs}")
    console.print(f"Entities: {rep.true_entities:,} true, {rep.predicted_entities:,} predicted")


@app.command()
def report(
    config: Path = ConfigOpt,
    source: str = typer.Option("synthetic", help="synthetic or real (real is redacted)."),
    memo: bool = typer.Option(False, help="Add an LLM analyst memo (needs ANTHROPIC_API_KEY)."),
) -> None:
    """Rebuild reports/synthetic_eval.md and figures from saved evaluation results."""
    cfg = load_config(config)
    if source != "synthetic":
        _not_yet("report --source real", 7)
    if memo:
        _not_yet("report --memo", 8)
    _rebuild_reports(cfg)


if __name__ == "__main__":
    app()
