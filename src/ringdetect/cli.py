"""Command-line interface: ringdetect synth | fetch | detect | eval | report."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import typer
from rich.console import Console

from ringdetect.config import DEFAULT_CONFIG, load_config
from ringdetect.models import Dataset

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
    yes: bool = typer.Option(False, "--yes", help="Fetch officers and PSCs after the plan. "
                             "Without it, only the search runs and the plan is printed."),
) -> None:
    """Pull UK incorporations, officers and PSCs from Companies House (cached).

    Always prints the request plan first. The search costs one request per day;
    the full fetch costs about two per company (officers and PSCs).
    """
    from ringdetect.fetch.cache import JsonCache
    from ringdetect.fetch.companies_house import (
        ApiKeyMissing,
        CompaniesHouseClient,
        RateLimiter,
        fetch_pool,
        plan_fetch,
        read_api_key,
    )
    from ringdetect.io import save_dataset

    cfg = load_config(config)
    if date_to < date_from:
        raise typer.BadParameter("--to is before --from")
    ch = cfg.companies_house
    try:
        key = read_api_key()
    except ApiKeyMissing as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    client = CompaniesHouseClient(key, JsonCache(ch.cache_dir),
                                  RateLimiter(ch.max_requests, ch.window_seconds))
    try:
        with console.status("Searching incorporations..."):
            plan, items = plan_fetch(client, date_from, date_to, ch.company_types)
        console.print(f"Window {date_from} to {date_to}, company types {ch.company_types}: "
                      f"[bold]{plan.companies:,}[/bold] companies "
                      f"({plan.search_requests} search requests made, "
                      f"{client.stats.cache_hits} served from cache).")
        console.print(f"Full fetch needs about [bold]{plan.detail_requests:,}[/bold] more "
                      f"requests (officers + PSCs; {plan.cached_details:,} already cached), "
                      f"about {plan.minutes:.0f} minutes at {ch.max_requests} requests per "
                      f"{ch.window_seconds / 60:.0f} minutes.")
        if not yes:
            console.print("Nothing else fetched. Rerun with --yes to fetch officers and PSCs.")
            return
        with console.status("Fetching officers and PSCs...") as status:
            ds, skipped = fetch_pool(client, items, progress=lambda n, t: status.update(
                f"Fetching officers and PSCs: {n:,}/{t:,} companies, "
                f"{client.stats.requests:,} requests"))
    finally:
        client.close()
    out = cfg.paths.raw_dir / "companies_house" / f"{date_from}_{date_to}"
    save_dataset(ds, out)
    console.print(f"{len(ds.companies):,} companies, {len(ds.officers):,} officer and PSC "
                  f"records ({skipped['super_secure_or_unnamed_psc']} super-secure or unnamed "
                  f"PSCs skipped). Requests made: {client.stats.requests:,}, cache hits: "
                  f"{client.stats.cache_hits:,}, status codes {client.stats.status}.")
    console.print(f"Wrote {out / 'dataset.json'} (gitignored)")


@app.command("fetch-history")
def fetch_history(
    pool: str = typer.Option(..., help="Real pool folder under data/raw/companies_house."),
    config: Path = ConfigOpt,
    yes: bool = typer.Option(False, "--yes", help="Fetch after printing the plan."),
) -> None:
    """Appointment histories of officers who link companies in candidate groups (cached).

    The incorporation-burst and legitimate-group signals read them. Prints the
    request plan first; fetches only with --yes.
    """
    from ringdetect.detect.pipeline import candidate_groups
    from ringdetect.features.graph import PoolContext
    from ringdetect.fetch.cache import JsonCache
    from ringdetect.fetch.companies_house import (
        ApiKeyMissing,
        CompaniesHouseClient,
        RateLimiter,
        read_api_key,
    )
    from ringdetect.fetch.history import fetch_histories, history_targets, plan_histories
    from ringdetect.io import load_dataset, save_histories
    from ringdetect.normalize.names import build_theme_index, load_lexicon

    cfg = load_config(config).for_real_data()
    folder = cfg.paths.raw_dir / "companies_house" / pool
    ds = load_dataset(folder)
    index = build_theme_index(load_lexicon(cfg.paths.theme_lexicon))
    with console.status("Building candidate groups..."):
        ctx = PoolContext(ds, cfg.thresholds, index)
        groups = [list(m) for m in candidate_groups(ctx, cfg)]
    ch = cfg.companies_house
    try:
        key = read_api_key()
    except ApiKeyMissing as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    client = CompaniesHouseClient(key, JsonCache(ch.cache_dir),
                                  RateLimiter(ch.max_requests, ch.window_seconds))
    try:
        plan = plan_histories(client, history_targets(ctx, groups))
        console.print(f"Pool {pool}: {len(groups):,} candidate groups; [bold]{plan.officers:,}"
                      f"[/bold] linking officers with an appointments link "
                      f"({plan.officers_cached:,} cached). About {plan.requests:,} requests "
                      f"plus one profile per older brand-sharing company, about "
                      f"{plan.minutes:.0f} minutes.")
        if not yes:
            console.print("Nothing fetched. Rerun with --yes.")
            return
        with console.status("Fetching histories...") as status:
            counts = fetch_histories(client, ctx, groups, progress=lambda what, n, total:
                                     status.update(f"{what}: {n:,}/{total:,}, "
                                                   f"{client.stats.requests:,} requests"))
    finally:
        client.close()
    path = save_histories(ds, folder)
    console.print(f"{counts['officers']:,} officers, {counts['appointments']:,} appointments, "
                  f"{counts['profiles']:,} company profiles. Requests made: "
                  f"{client.stats.requests:,}, cache hits: {client.stats.cache_hits:,}, status "
                  f"codes {client.stats.status}. Wrote {path} (gitignored)")


@app.command()
def detect(
    config: Path = ConfigOpt,
    source: str = typer.Option("synthetic", help="synthetic or real."),
    preset: str = typer.Option("default", help="Synthetic preset to run on."),
    pool: str = typer.Option("", help="Real pool folder under data/raw/companies_house "
                             "(default: the most recent)."),
    top: int = typer.Option(5, help="Print the top N clusters with evidence."),
) -> None:
    """Score candidate clusters; write data/processed/<preset>/clusters.json and .md."""
    import time

    from ringdetect.detect.pipeline import run_detection, write_outputs
    from ringdetect.io import load_dataset
    from ringdetect.normalize.names import build_theme_index, load_lexicon

    cfg = load_config(config)
    if source == "real":
        root = cfg.paths.raw_dir / "companies_house"
        pools = sorted(p.name for p in root.glob("*") if (p / "dataset.json").exists())
        if not pools:
            console.print("[red]No real pool yet: run `ringdetect fetch --yes` first.[/red]")
            raise typer.Exit(code=1)
        name = pool or pools[-1]
        directory, out_dir = root / name, cfg.paths.processed_dir / "real" / name
        title, real = f"Companies House incorporations {name.replace('_', ' to ')}", True
        cfg = cfg.for_real_data()
    elif source == "synthetic":
        directory, out_dir = cfg.paths.synthetic_dir / preset, cfg.paths.processed_dir / preset
        title, real = f"Synthetic pool, preset {preset}", False
    else:
        raise typer.BadParameter("--source must be synthetic or real")
    ds = load_dataset(directory)
    index = build_theme_index(load_lexicon(cfg.paths.theme_lexicon))
    start = time.perf_counter()
    with console.status(f"Detecting on {title}..."):
        result = run_detection(ds, cfg, index)
    elapsed = time.perf_counter() - start
    paths = write_outputs(result, out_dir, real=real, title=title)
    noun = "clusters for review" if real else "flagged"
    console.print(f"{len(ds.companies):,} companies, {result.n_candidates:,} candidates, "
                  f"{len(result.flagged)} {noun} (score >= {cfg.thresholds.flag_score}) "
                  f"in {elapsed:.1f}s")
    for c in result.clusters[:top]:
        _print_cluster(c, result.context, real=real)
    console.print(f"Wrote {paths[0]} and {paths[1]}")


def _print_cluster(c, ctx, real: bool = False) -> None:
    from ringdetect.explain.evidence import SIGNAL_LABELS

    status = ("FOR REVIEW" if real else "FLAGGED") if c.flagged else "below threshold"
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


@app.command()
def calibrate(
    config: Path = ConfigOpt,
    source: str = typer.Option("real", help="real or synthetic."),
    preset: str = typer.Option("realistic", help="Synthetic preset (with --source synthetic)."),
    pool: str = typer.Option("", help="Real pool folder (default: the most recent)."),
    shuffles: int = typer.Option(200, help="Name shuffles for the chance model."),
) -> None:
    """Measure name_theme lift on ordinary linked groups and propose real-data thresholds."""
    import json

    from rich.table import Table

    from ringdetect.calibrate import name_lift_null
    from ringdetect.io import load_dataset
    from ringdetect.normalize.names import build_theme_index, load_lexicon

    cfg = load_config(config)
    if source == "real":
        root = cfg.paths.raw_dir / "companies_house"
        pools = sorted(p.name for p in root.glob("*") if (p / "dataset.json").exists())
        if not pools:
            console.print("[red]No real pool yet: run `ringdetect fetch --yes` first.[/red]")
            raise typer.Exit(code=1)
        name = pool or pools[-1]
        ds, out = load_dataset(root / name), cfg.paths.processed_dir / "real" / name
    else:
        name = preset
        ds, out = load_dataset(cfg.paths.synthetic_dir / preset), cfg.paths.processed_dir / preset
    index = build_theme_index(load_lexicon(cfg.paths.theme_lexicon))
    with console.status("Building the pool and its linked groups..."):
        r = name_lift_null(ds, cfg, index, shuffles=shuffles)

    console.print(f"{source} pool {name}: {r['companies']:,} companies, {r['linked_groups']:,} "
                  f"linked groups (shared person or address), "
                  f"{r['groups_with_name_pattern']:,} with a theme or template on 3+ names "
                  f"{r['pattern_kind']}")
    t = Table(title="Share of linked groups that would get name evidence")
    t.add_column("name_min_lift", justify="right")
    t.add_column("observed", justify="right")
    t.add_column(f"chance ({r['shuffles']} name shuffles)", justify="right")
    for L, sh in r["share_firing_at"].items():
        t.add_row(str(L), f"{sh['observed']:.2%}", f"{sh['chance']:.2%}")
    console.print(t)
    console.print(f"Rule: the smallest lift at which shuffled names fire in at most "
                  f"{r['chance_rate_target']:.1%} of groups ({r['chance_samples']:,} chance "
                  f"samples).")
    console.print("Theme base rates: " + ", ".join(
        f"{k} {v:.2%}" for k, v in r["theme_base_rates"].items()))
    cur, prop = r["current"], r["proposed"]
    console.print(f"Current: name_min_lift {cur['name_min_lift']}, name_full_lift "
                  f"{cur['name_full_lift']} (observed {cur['observed_share']:.2%}, chance "
                  f"{cur['chance_share']:.2%} of groups fire).")
    console.print(f"Proposed for real data (real_thresholds): name_min_lift "
                  f"{prop['name_min_lift']}, name_full_lift {prop['name_full_lift']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(r, indent=1, default=str),
                                          encoding="utf-8")
    console.print(f"Wrote {out / 'calibration.json'}")


def _real_pools(cfg, names: str) -> tuple[list[str], Dataset]:
    from ringdetect.io import load_dataset

    root = cfg.paths.raw_dir / "companies_house"
    available = sorted(p.name for p in root.glob("*") if (p / "dataset.json").exists())
    chosen = [n.strip() for n in names.split(",") if n.strip()] or available
    missing = [n for n in chosen if n not in available]
    if not chosen or missing:
        console.print(f"[red]Real pools not found: {missing or 'none fetched'}[/red]")
        raise typer.Exit(code=1)
    parts = [load_dataset(root / n) for n in chosen]
    return chosen, Dataset(companies=[c for d in parts for c in d.companies],
                           officers=[o for d in parts for o in d.officers],
                           source="companies_house")


@app.command("er-sample")
def er_sample(
    config: Path = ConfigOpt,
    pools: str = typer.Option("", help="Comma-separated real pools (default: all fetched)."),
    n: int = typer.Option(100, help="Pairs to sample."),
    seed: int = typer.Option(0, help="Sampling seed."),
) -> None:
    """Write a blind CSV of person-match pairs from real data for hand-labelling."""
    from ringdetect.evaluate.er_real import write_sample

    cfg = load_config(config)
    names, ds = _real_pools(cfg, pools)
    out = cfg.paths.processed_dir / "real" / "er_labels"
    with console.status("Scoring candidate pairs..."):
        meta = write_sample(ds, cfg.thresholds.person_match_min_confidence, out, n, seed)
    console.print(f"Pools {names}: {meta['companies']:,} companies. Candidate pairs by "
                  f"stratum: {meta['stratum_sizes']}; sampled {meta['sampled']}.")
    console.print(f"Label {out / 'pairs_to_label.csv'}: fill the 'same_person (y/n)' column "
                  f"(y, n, or leave blank if unsure). The model's answers are in "
                  f"pairs_key.csv; do not open it before labelling. Both are gitignored.")


@app.command("er-score")
def er_score(config: Path = ConfigOpt) -> None:
    """Resolution precision and recall from the hand-labelled real pairs."""
    from ringdetect.evaluate.er_real import score_labels

    cfg = load_config(config)
    r = score_labels(cfg.paths.processed_dir / "real" / "er_labels")

    def fmt(x, ci=None) -> str:
        if x is None:
            return "n/a"
        return f"{x:.3f}" + (f" (95% interval {ci[0]:.3f} to {ci[1]:.3f})" if ci else "")

    meaning = {"confident_merge": "precision of these merges",
               "borderline_merge": "precision of these merges",
               "near_miss": "share that were the same person (missed matches)"}
    for k, v in r["per_stratum"].items():
        console.print(f"{k}: {v['y']} same, {v['n']} different, {v['unsure']} unsure "
                      f"(stratum size {v['pool_size']:,}); {meaning[k]} "
                      f"{fmt(v['same_person_rate'], v['interval_95'])}")
    console.print(f"Labelled {r['labelled']} pairs ({r['unsure_or_blank']} unsure or blank). "
                  f"Weighted by stratum size: precision of merges "
                  f"{fmt(r['precision'], r['precision_interval_95'])}; recall within the "
                  f"sampled strata {fmt(r['recall_within_strata'], r['recall_interval_95'])}.")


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
