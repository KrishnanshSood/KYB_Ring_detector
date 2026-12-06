from datetime import date

import pytest
from pydantic import ValidationError

from ringdetect.config import SIGNALS, load_config
from ringdetect.models import (
    Address,
    Cluster,
    Company,
    Evidence,
    Officer,
    OfficerKind,
    OfficerRole,
)


def test_address_one_line_skips_blanks():
    a = Address(premises="12", address_line_1="Example Street ", locality="London", postal_code="")
    assert a.one_line() == "12, Example Street, London"


def test_company_defaults():
    c = Company(company_number="00000001", name="EIFFEL HOLDINGS LTD",
                incorporation_date=date(2026, 11, 14))
    assert c.status == "active" and c.sic_codes == []


def test_officer_dob_month_range():
    with pytest.raises(ValidationError):
        Officer(officer_id="x", name="PERSON, A", company_number="1", dob_month=13,
                dob_year=1980)


def test_officer_kind_and_resignation():
    o = Officer(officer_id="x", name="SHELL HOLDINGS LTD", company_number="1",
                officer_kind=OfficerKind.CORPORATE, role=OfficerRole.PSC,
                registration_number="AB12345", resigned_on=date(2026, 12, 1))
    assert not o.is_active
    assert o.officer_kind == "corporate"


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
    positive = {k: w for k, w in cfg.weights.items() if w > 0}
    assert cfg.weights["sic_homogeneity"] == min(positive.values())  # weakest signal
    assert cfg.weights["legitimate_group"] < 0  # lowers the score, never raises it
    assert cfg.paths.theme_lexicon.exists()
