from datetime import date

import pytest
from pydantic import ValidationError

from ringdetect.config import SIGNALS, load_config
from ringdetect.models import Address, Cluster, Company, Evidence, Officer


def test_address_one_line_skips_blanks():
    a = Address(premises="12", address_line_1="Example Street ", locality="London", postal_code="")
    assert a.one_line() == "12, Example Street, London"


def test_company_defaults_and_hidden_ring_id():
    c = Company(company_number="00000001", name="Eiffel Holdings Ltd",
                incorporation_date=date(2026, 11, 14))
    assert c.ring_id is None
    assert "ring_id" not in repr(c)


def test_officer_dob_month_range():
    with pytest.raises(ValidationError):
        Officer(name="A Person", company_number="1", dob_month=13, dob_year=1980)


def test_evidence_score_bounds_and_messages():
    with pytest.raises(ValidationError):
        Evidence(signal="shared_address", score=1.5)
    with pytest.raises(ValidationError):
        Evidence(signal="shared_address", score=0.5, messages=["  "])


def test_cluster_signals_fired():
    cl = Cluster(
        cluster_id="c1",
        company_numbers=["1", "2", "3"],
        evidence=[
            Evidence(signal="shared_address", score=0.8, messages=["3 share an office"]),
            Evidence(signal="sic_homogeneity", score=0.0),
        ],
    )
    assert cl.size == 3
    assert cl.signals_fired == ["shared_address"]


def test_default_config_loads():
    cfg = load_config()
    assert set(cfg.weights) == set(SIGNALS)
    assert cfg.weights["sic_homogeneity"] < min(
        w for k, w in cfg.weights.items() if k != "sic_homogeneity"
    )
    assert cfg.paths.theme_lexicon.exists()
