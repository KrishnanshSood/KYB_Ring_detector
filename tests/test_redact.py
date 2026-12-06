"""Redacted real-data output must not contain names, addresses or birth months."""

import re

from ringdetect.config import load_config
from ringdetect.detect.pipeline import run_detection
from ringdetect.normalize.names import build_theme_index, load_lexicon
from ringdetect.report.redact import Redactor, postcode_district, redacted_cluster_markdown
from ringdetect.synth.generator import generate


def test_tokens_are_stable_and_salted(tmp_path):
    r1, r2 = Redactor(tmp_path / "a" / "salt"), Redactor(tmp_path / "b" / "salt")
    assert r1.token("person", "SMITH, John") == r1.token("person", "smith, john ")
    assert re.fullmatch(r"person_[0-9a-f]{4}", r1.token("person", "SMITH, John"))
    assert r1.salt != r2.salt   # a new salt per installation


def test_postcode_district():
    assert postcode_district("ZZ9 9ZZ") == "ZZ9" and postcode_district("EC1A1BB") == "EC1A"
    assert postcode_district(None) == "unknown"


def test_redacted_cluster_leaks_nothing(tmp_path):
    cfg = load_config()
    lex = load_lexicon(cfg.paths.theme_lexicon)
    synth = cfg.synth.model_copy(update={"n_companies": 2000, "n_rings": 6,
                                         "long_tail_rings": 0})
    ds, _ = generate(synth, 4, lex)
    res = run_detection(ds, cfg, build_theme_index(lex))
    red = Redactor(tmp_path / "salt")
    for c in res.flagged[:5]:
        text = redacted_cluster_markdown(c, res.context, red)
        assert text.startswith("**Cluster for review**")
        members = set(c.company_numbers)
        for co in res.context.companies.values():
            if co.company_number in members:
                assert co.name.upper() not in text.upper()
                assert co.registered_office_address.postal_code not in text
                assert co.registered_office_address.address_line_1 not in text
        for o in ds.officers:
            if o.company_number in members:
                assert o.name.upper() not in text.upper()
                surname = o.name.split(",")[0]
                assert not re.search(rf"\b{re.escape(surname)}\b", text, re.IGNORECASE) \
                    or o.officer_kind.value != "individual"
        assert not re.search(r"\b(19|20)\d{2}-\d{2}\b(?!-\d)", text)


def test_source_has_no_control_characters():
    """A heredoc once turned regex \b into a backspace character, silently."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    bad = [str(p) for d in ("src", "tests") for p in (root / d).rglob("*.py")
           if any(ch in p.read_text(encoding="utf-8") for ch in "\x00\x07\x08\x0b\x0c")]
    assert bad == []
