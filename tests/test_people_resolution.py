"""Companies House officer-name format. Entity resolution tests arrive in milestone 3."""

import pytest

from ringdetect.normalize.people import format_ch_name, parse_ch_name


@pytest.mark.parametrize(
    "raw, surname, forenames, title",
    [
        ("SMITH, John Paul", "smith", ("john", "paul"), None),
        ("SMITH, John P", "smith", ("john", "p"), None),
        ("SMITH, J. P.", "smith", ("j", "p"), None),
        ("O'BRIEN, Mary-Jane", "o'brien", ("mary-jane",), None),
        ("O’BRIEN, Mary-Jane", "o'brien", ("mary-jane",), None),
        ("VAN DER BERG, Anna", "van der berg", ("anna",), None),
        ("SMITH-JONES, Dr Rhys", "smith-jones", ("rhys",), "dr"),
        ("MÜLLER, Jürgen", "muller", ("jurgen",), None),
        ("  KHAN ,  Omar   Ali ", "khan", ("omar", "ali"), None),
        ("SMITH, John Jnr", "smith", ("john",), None),
        # PSC endpoint style ("Mr Forename Surname"), no comma
        ("Mr John Paul Smith", "smith", ("john", "paul"), "mr"),
        ("ALI", "ali", (), None),
    ],
)
def test_parse_ch_name(raw, surname, forenames, title):
    p = parse_ch_name(raw)
    assert (p.surname, p.forenames, p.title) == (surname, forenames, title)


def test_parse_rejects_empty():
    with pytest.raises(ValueError):
        parse_ch_name("   ")


def test_format_round_trip():
    raw = format_ch_name("O'Brien", ["Mary-Jane", "Ann"])
    assert raw == "O'BRIEN, Mary-Jane Ann"
    p = parse_ch_name(raw)
    assert p.surname == "o'brien" and p.forenames == ("mary-jane", "ann")
    assert p.initials == "ma"


# --------------------------------------------------------------------------- resolution

from datetime import date  # noqa: E402

from ringdetect.models import Address, Officer, OfficerKind, OfficerRole  # noqa: E402
from ringdetect.normalize.people import name_compatibility, resolve_officers  # noqa: E402

HOME = Address(premises="4", address_line_1="Elm Road", postal_code="LS1 4AB")
OTHER = Address(premises="90", address_line_1="Mill Lane", postal_code="M1 1AA")
_n = 0


def off(name, company, month=7, year=1985, nat="British", res="England", addr=HOME,
        kind=OfficerKind.INDIVIDUAL, reg=None, role=OfficerRole.DIRECTOR):
    global _n
    _n += 1
    ind = kind == OfficerKind.INDIVIDUAL
    return Officer(officer_id=f"o{_n:04d}", name=name, company_number=company, role=role,
                   officer_kind=kind, dob_month=month if ind else None,
                   dob_year=year if ind else None, nationality=nat if ind else None,
                   country_of_residence=res if ind else None, correspondence_address=addr,
                   appointed_on=date(2026, 11, 2), registration_number=reg)


def same(res, a, b):
    return res.entity(a.officer_id) == res.entity(b.officer_id)


@pytest.mark.parametrize(
    "a, b, ok",
    [
        ("SMITH, John Paul", "SMITH, John Paul", True),
        ("SMITH, John Paul", "SMITH, John", True),       # middle name dropped
        ("SMITH, John Paul", "SMITH, John P", True),     # middle initial
        ("SMITH, John Paul", "SMITH, J Paul", True),     # first initial
        ("SMITH, John", "JOHN, Smith", True),            # order swapped
        ("SMITH, John", "Mr John Smith", True),          # PSC style
        ("FITZGERALD, Liam", "FITZGERLD, Liam", True),   # surname typo
        ("SMITH, John", "SMITH, James", False),
        ("SMITH, John Paul", "SMITH, John Mark", False),
        ("SMITH, John", "JONES, John", False),
    ],
)
def test_name_compatibility(a, b, ok):
    score, _ = name_compatibility(parse_ch_name(a), parse_ch_name(b))
    assert (score > 0) == ok


def test_links_variants_across_companies_with_reasons():
    a = off("SMITH, John Paul", "C1")
    b = off("SMITH, John", "C2")
    c = off("SMITH, John P", "C3", res="United Kingdom")
    res = resolve_officers([a, b, c])
    assert same(res, a, b) and same(res, a, c)
    ent = res.entity(a.officer_id)
    assert 0.85 <= res.confidence[ent] <= 1.0
    reasons = " ".join(r for link in res.links for r in link.reasons)
    assert "same month and year of birth" in reasons and "middle name" in reasons


def test_different_birth_month_never_links():
    a, b = off("SMITH, John Paul", "C1", month=7), off("SMITH, John Paul", "C2", month=8)
    assert not same(resolve_officers([a, b]), a, b)


def test_nationality_mismatch_blocks_a_weak_match():
    a = off("SMITH, John Paul", "C1", nat="British")
    b = off("SMITH, John", "C2", nat="Polish", addr=OTHER)
    assert not same(resolve_officers([a, b]), a, b)


def test_initial_only_needs_corroboration():
    full = off("GREEN, Jessica", "C1")
    bare = off("GREEN, J", "C2", addr=OTHER)            # different company, different address
    assert not same(resolve_officers([full, bare]), full, bare)
    bare_same_addr = off("GREEN, J", "C3")              # same correspondence address
    assert same(resolve_officers([full, bare_same_addr]), full, bare_same_addr)
    psc = off("GREEN, J", "C1", addr=OTHER, role=OfficerRole.PSC)  # same company
    assert same(resolve_officers([full, psc]), full, psc)


def test_ambiguous_initial_cannot_chain_two_people():
    john = off("SMITH, John", "C1")
    james = off("SMITH, James", "C2")
    j = off("SMITH, J", "C3")                            # compatible with both
    res = resolve_officers([john, james, j])
    assert not same(res, john, james)


def test_corporate_resolution():
    corp = OfficerKind.CORPORATE
    a = off("SOLID BEACON HOLDINGS LTD", "C1", kind=corp, reg="IBULJ8M")
    b = off("SOLID BEACON HOLDINGS LIMITED", "C2", kind=corp, reg="IBULJ8M")
    c = off("Solid Beacon Holdings Ltd.", "C3", kind=corp, reg=None)
    d = off("SOLID BEACON HOLDINGS LTD", "C4", kind=corp, reg="ZZ99999")  # a different company
    res = resolve_officers([a, b, c, d])
    assert same(res, a, b) and same(res, a, c)
    assert not same(res, a, d)
    # registration numbers match despite formatting
    e = off("ACME LTD", "C5", kind=corp, reg="01234567")
    f = off("ACME TRADING LTD", "C6", kind=corp, reg="1234567")
    assert same(resolve_officers([e, f]), e, f)


def test_individuals_and_corporates_never_merge():
    person = off("SMITH, John", "C1")
    company = off("SMITH JOHN LTD", "C2", kind=OfficerKind.CORPORATE)
    assert not same(resolve_officers([person, company]), person, company)


def test_resolution_quality_on_synthetic_pool():
    """Pairwise precision and recall against generator ground truth (evaluation use)."""
    from collections import defaultdict
    from itertools import combinations

    from ringdetect.config import load_config
    from ringdetect.normalize.names import load_lexicon
    from ringdetect.synth.generator import generate

    cfg = load_config()
    s = cfg.synth.model_copy(update={"n_companies": 2000, "n_rings": 10})
    ds, labels = generate(s, 3, load_lexicon(cfg.paths.theme_lexicon))
    res = resolve_officers(ds.officers)
    company = {o.officer_id: o.company_number for o in ds.officers}

    def cross_pairs(groups):
        return {(a, b) for g in groups for a, b in combinations(sorted(g), 2)
                if company[a] != company[b]}

    truth = defaultdict(list)
    for oid, ent in labels.officer_entity.items():
        truth[ent].append(oid)
    # skip formation-agent secretaries: huge exact-match groups, trivially right
    small = lambda gs: [g for g in gs if len(g) < 100]  # noqa: E731
    t, p = cross_pairs(small(truth.values())), cross_pairs(small(res.members.values()))
    precision, recall = len(t & p) / len(p), len(t & p) / len(t)
    assert precision >= 0.99, precision
    assert recall >= 0.97, recall
