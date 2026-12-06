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


# --------------------------------------------------------------------------- namesakes

AGENT = Address(premises="Suite 1, Carlton House", address_line_1="71 High Street",
                postal_code="WC2H 9AA")


def common_name_pool():
    """Five different DAVID SMITHs born in different months make the name visibly common."""
    return [off("SMITH, David", f"BG{m}", month=m, addr=Address(premises=str(m),
                address_line_1="Lane", postal_code="M1 1AA")) for m in range(1, 6)]


def test_common_name_namesakes_are_not_merged():
    pool = common_name_pool()
    a = off("SMITH, David", "C1", month=9, addr=HOME)
    b = off("SMITH, David", "C2", month=9, addr=OTHER)  # same nationality and residence too
    res = resolve_officers(pool + [a, b])
    assert not same(res, a, b)
    reasons = [r for link in res.links for r in link.reasons]
    assert not any("same month and year of birth (1985-09)" in r for r in reasons)


def test_nationality_and_residence_alone_never_merge():
    pool = common_name_pool()
    a = off("SMITH, David", "C1", month=9, addr=HOME, nat="British", res="England")
    b = off("SMITH, David", "C2", month=9, addr=OTHER, nat="British", res="England")
    from ringdetect.normalize.people import UNCORROBORATED_CAP

    assert UNCORROBORATED_CAP < 0.85
    assert not same(resolve_officers(pool + [a, b]), a, b)


@pytest.mark.parametrize("corroboration", ["company", "address", "middle"])
def test_common_name_merges_with_real_corroboration(corroboration):
    pool = common_name_pool()
    if corroboration == "company":
        a = off("SMITH, David", "C1", month=9, addr=HOME)
        b = off("SMITH, David", "C1", month=9, addr=OTHER, role=OfficerRole.PSC)
    elif corroboration == "address":
        a = off("SMITH, David", "C1", month=9, addr=HOME)
        b = off("SMITH, David", "C2", month=9, addr=HOME)
    else:
        a = off("SMITH, David Ellwood", "C1", month=9, addr=HOME)
        b = off("SMITH, David Ellwood", "C2", month=9, addr=OTHER)
    assert same(resolve_officers(pool + [a, b]), a, b)


def test_formation_agent_address_is_not_corroboration():
    pool = common_name_pool()
    # eleven unrelated people use the agent address, so it says nothing about identity
    crowd = [off(f"PERSON{i}, Alex", f"X{i}", month=1 + i % 12, addr=AGENT) for i in range(11)]
    a = off("SMITH, David", "C1", month=9, addr=AGENT)
    b = off("SMITH, David", "C2", month=9, addr=AGENT)
    res = resolve_officers(pool + crowd + [a, b])
    assert not same(res, a, b)


def test_rare_exact_name_merges_without_shared_address():
    a = off("ZWOLINSKI-ARKWRIGHT, Peregrine", "C1", addr=HOME)
    b = off("ZWOLINSKI-ARKWRIGHT, Peregrine", "C2", addr=OTHER)
    res = resolve_officers([a, b])
    assert same(res, a, b)
    assert any("name is rare" in r for link in res.links for r in link.reasons)


def test_injected_namesakes_stay_apart_on_synthetic_pool():
    """About 2% of synthetic people are namesakes: same surname, forename and month/year
    of birth, different person, different address. None with a common name may merge;
    a few with genuinely rare names can, because a rare exact name counts as evidence."""
    from collections import defaultdict

    from ringdetect.config import load_config
    from ringdetect.normalize.names import load_lexicon
    from ringdetect.synth.generator import generate

    cfg = load_config()
    s = cfg.synth.model_copy(update={"n_companies": 4000, "n_rings": 6})
    ds, labels = generate(s, 21, load_lexicon(cfg.paths.theme_lexicon))
    assert len(labels.namesake_pairs) >= 40
    res = resolve_officers(ds.officers)

    entities = defaultdict(set)
    reasons_of = defaultdict(list)
    for o in ds.officers:
        entities[labels.officer_entity[o.officer_id]].add(res.entity_of[o.officer_id])
    for link in res.links:
        reasons_of[res.entity_of[link.a]].extend(link.reasons)

    merged = [(a, b) for a, b in labels.namesake_pairs if entities[a] & entities[b]]
    for a, b in merged:
        shared = (entities[a] & entities[b]).pop()
        assert "name is rare" in reasons_of[shared], (a, b, reasons_of[shared])
    assert len(merged) <= 0.05 * len(labels.namesake_pairs), len(merged)


def test_shared_corporate_owner_corroborates_a_common_name():
    corp, sec = OfficerKind.CORPORATE, OfficerRole.SECRETARY
    a = off("SMITH, John", "C1", addr=OTHER)
    b = off("SMITH, John", "C2")                         # different address, other company
    # Other John Smiths in the pool make the name common.
    pool = [off("SMITH, John", f"B{i}", month=1 + i % 12, year=1950 + i,
                addr=Address(premises=str(i), address_line_1="Hill Road", postal_code="B1 1AA"))
            for i in range(40)]
    assert not same(resolve_officers([a, b, *pool]), a, b)  # common name alone: not enough
    owners = [off("SMITH GROUP LTD", c, kind=corp, reg="01234567", role=OfficerRole.PSC)
              for c in ("C1", "C2")]
    res = resolve_officers([a, b, *pool, *owners])
    assert same(res, a, b)
    assert any("corporate owner" in r for link in res.links for r in link.reasons)
    # A shared corporate SECRETARY (a service provider) is not an owner.
    secs = [off("AGENT SECRETARIES LTD", c, kind=corp, reg="07654321", role=sec)
            for c in ("C1", "C2")]
    assert not same(resolve_officers([a, b, *pool, *secs]), a, b)
