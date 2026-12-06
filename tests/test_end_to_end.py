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


def test_detection_end_to_end_on_a_fresh_seed(tmp_path):
    """Generate a pool the detector was not tuned on, detect, and check that every easy
    ring is flagged as one cluster and every flag carries evidence."""
    import json
    from collections import Counter

    from ringdetect.config import load_config
    from ringdetect.detect.pipeline import run_detection, write_outputs
    from ringdetect.normalize.names import build_theme_index, load_lexicon
    from ringdetect.synth.generator import generate

    cfg = load_config()
    lexicon = load_lexicon(cfg.paths.theme_lexicon)
    s = cfg.synth.model_copy(update={"n_companies": 3000, "n_rings": 9, "long_tail_rings": 1})
    ds, labels = generate(s, 1234, lexicon)
    result = run_detection(ds, cfg, build_theme_index(lexicon))

    assert result.flagged
    for c in result.flagged:
        fired = [e for e in c.evidence if e.score > 0]
        assert fired and all(e.messages for e in fired)
        assert c.score == round(sum(e.contribution for e in c.evidence), 3)

    owner = labels.company_ring()
    hits = {}
    for c in result.flagged:
        ring, k = Counter(owner.get(cn) for cn in c.company_numbers).most_common(1)[0]
        if ring and k >= 0.5 * c.size:
            hits.setdefault(ring, []).append(c)
    for r in labels.rings:
        if r.difficulty == "easy":
            assert r.ring_id in hits, f"easy ring {r.ring_id} not flagged"
            assert len(hits[r.ring_id]) == 1, f"easy ring {r.ring_id} split"

    json_path, md_path = write_outputs(result, tmp_path, real=False, title="test")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["clusters"][0]["evidence"] and payload["clusters"][0]["companies"]
    assert "Flagged cluster" in md_path.read_text(encoding="utf-8")


def test_real_output_says_cluster_for_review(tmp_path):
    from ringdetect.config import load_config
    from ringdetect.detect.pipeline import run_detection, write_outputs
    from ringdetect.normalize.names import build_theme_index, load_lexicon
    from ringdetect.synth.generator import generate

    cfg = load_config()
    lexicon = load_lexicon(cfg.paths.theme_lexicon)
    ds, _ = generate(cfg.synth.model_copy(update={"n_companies": 800, "n_rings": 3}), 5, lexicon)
    result = run_detection(ds, cfg, build_theme_index(lexicon))
    json_path, md_path = write_outputs(result, tmp_path, real=True, title="real")
    text = md_path.read_text(encoding="utf-8") + json_path.read_text(encoding="utf-8")
    assert "for review" in text
    assert "fraud" not in text.lower() and "Flagged cluster" not in text
