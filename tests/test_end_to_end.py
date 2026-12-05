"""End-to-end tests. For now: the CLI wires up and every command is registered."""

from typer.testing import CliRunner

from ringdetect.cli import app

runner = CliRunner()


def test_help_lists_all_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("synth", "fetch", "detect", "eval", "report"):
        assert cmd in result.output


def test_fetch_requires_dates():
    result = runner.invoke(app, ["fetch"])
    assert result.exit_code != 0
