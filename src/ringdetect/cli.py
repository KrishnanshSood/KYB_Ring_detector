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
    n_companies: int | None = typer.Option(None, help="Override synth.n_companies."),
    n_rings: int | None = typer.Option(None, help="Override synth.n_rings."),
    seed: int | None = typer.Option(None, help="Override the random seed."),
    benign_only: bool = typer.Option(False, help="Generate a pool with no planted rings."),
) -> None:
    """Generate a synthetic pool with planted fraud rings."""
    load_config(config)
    _not_yet("synth", 2)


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
) -> None:
    """Score candidate clusters and write data/processed/clusters.json."""
    load_config(config)
    _not_yet("detect", 4)


@app.command("eval")
def evaluate(
    config: Path = ConfigOpt,
    ablation: bool = typer.Option(True, help="Also run the drop-one-signal ablation."),
) -> None:
    """Measure precision, recall and F1 against planted rings."""
    load_config(config)
    _not_yet("eval", 5)


@app.command()
def report(
    config: Path = ConfigOpt,
    source: str = typer.Option("synthetic", help="synthetic or real (real is redacted)."),
    memo: bool = typer.Option(False, help="Add an LLM analyst memo (needs ANTHROPIC_API_KEY)."),
) -> None:
    """Write markdown reports and figures under reports/."""
    load_config(config)
    _not_yet("report", 5)


if __name__ == "__main__":
    app()
