import re
from collections import Counter, defaultdict

import pytest

from ringdetect.config import load_config
from ringdetect.models import OfficerKind, OfficerRole
from ringdetect.normalize.names import load_lexicon
from ringdetect.normalize.people import parse_ch_name
from ringdetect.synth.generator import generate

CH_INDIVIDUAL = re.compile(r"^[A-Z][A-Z' \-]*, [A-Z]")


def _small(n_companies=1500, n_rings=12, seed=7):
    cfg = load_config()
    s = cfg.synth.model_copy(update={"n_companies": n_companies, "n_rings": n_rings,
                                     "benign_groups": 4})
    return generate(s, seed, load_lexicon(cfg.paths.theme_lexicon))


@pytest.fixture(scope="module")
def pool():
    return _small()


def test_deterministic_for_seed():
    a, la = _small(400, 3, seed=11)
    b, lb = _small(400, 3, seed=11)
    c, _ = _small(400, 3, seed=12)
    assert a.model_dump_json() == b.model_dump_json()
    assert la.model_dump_json() == lb.model_dump_json()
    assert a.model_dump_json() != c.model_dump_json()


def test_counts_and_integrity(pool):
    ds, labels = pool
    ring_companies = sum(len(r.company_numbers) for r in labels.rings)
    assert len(ds.companies) == 1500 + ring_companies
    numbers = [c.company_number for c in ds.companies]
    assert len(set(numbers)) == len(numbers)
    assert all(re.fullmatch(r"\d{8}", n) for n in numbers)
    assert len({c.name for c in ds.companies}) == len(ds.companies)
    ids = [o.officer_id for o in ds.officers]
    assert len(set(ids)) == len(ids)
    assert set(labels.officer_entity) == set(ids)
    known = set(numbers)
    assert all(o.company_number in known for o in ds.officers)
    assert all(cn in known for r in labels.rings for cn in r.company_numbers)
    # every company has at least one director and one PSC
    roles = defaultdict(set)
    for o in ds.officers:
        roles[o.company_number].add(o.role)
    assert all({OfficerRole.DIRECTOR, OfficerRole.PSC} <= roles[n] for n in numbers)


def test_ring_mix_and_sizes(pool):
    _, labels = pool
    cfg = load_config().synth
    diff = Counter(r.difficulty for r in labels.rings)
    assert sum(diff.values()) == 12 and set(diff) == {"easy", "medium", "hard"}
    normal = [r for r in labels.rings if len(r.company_numbers) <= cfg.ring_size.max]
    big = [r for r in labels.rings if len(r.company_numbers) > cfg.ring_size.max]
    assert len(big) == cfg.long_tail_rings
    assert all(cfg.long_tail_size.min <= len(r.company_numbers) <= cfg.long_tail_size.max
               for r in big)
    assert all(cfg.ring_size.min <= len(r.company_numbers) for r in normal)
    for r in labels.rings:
        if r.difficulty == "hard":
            assert len(r.features) == 2


def test_individual_names_use_companies_house_format(pool):
    ds, _ = pool
    individuals = [o for o in ds.officers if o.officer_kind == OfficerKind.INDIVIDUAL]
    bad = [o.name for o in individuals if not CH_INDIVIDUAL.match(o.name)]
    assert not bad, bad[:5]
    for o in individuals[:200]:
        parse_ch_name(o.name)  # parses without error
        assert o.dob_month and o.dob_year and o.registration_number is None


def test_corporate_officers_have_corporate_fields(pool):
    ds, _ = pool
    corporate = [o for o in ds.officers if o.officer_kind == OfficerKind.CORPORATE]
    assert corporate
    assert all(o.dob_month is None and "," not in o.name for o in corporate)
    assert sum(o.registration_number is not None for o in corporate) > 0.7 * len(corporate)


def test_easy_rings_plant_their_features(pool):
    ds, labels = pool
    companies = {c.company_number: c for c in ds.companies}
    directors = defaultdict(list)
    for o in ds.officers:
        if o.role == OfficerRole.DIRECTOR:
            directors[o.company_number].append(o)
    for r in (r for r in labels.rings if r.difficulty == "easy"):
        members = [companies[cn] for cn in r.company_numbers]
        assert len({c.incorporation_date for c in members}) == 1
        assert len({c.registered_office_address for c in members}) == 1
        assert len({tuple(c.sic_codes) for c in members}) == 1
        assert r.notes["themes"] == ["landmarks"]
        dobs = {(o.dob_year, o.dob_month) for cn in r.company_numbers for o in directors[cn]}
        assert dobs  # nominee birth pattern recorded
        if r.notes["birth_pattern"] == "identical" and "shared_officers" not in r.features:
            assert len(dobs) == 1


def test_corporate_psc_rings_share_an_owner(pool):
    ds, labels = pool
    psc_entities = defaultdict(set)
    for o in ds.officers:
        if o.role == OfficerRole.PSC and o.officer_kind == OfficerKind.CORPORATE:
            psc_entities[o.company_number].add(labels.officer_entity[o.officer_id])
    for r in (r for r in labels.rings if "corporate_psc" in r.features):
        owners = Counter(e for cn in r.company_numbers for e in psc_entities[cn])
        top, n = owners.most_common(1)[0]
        assert n >= 2


def test_benign_population_has_hard_negatives(pool):
    ds, labels = pool
    ring_cos = set(labels.company_ring())
    # formation agents: some addresses host many benign companies
    addr = Counter(c.registered_office_address.one_line() for c in ds.companies
                   if c.company_number not in ring_cos)
    assert addr.most_common(1)[0][1] >= 50
    # legitimate multi-company directors
    seen = defaultdict(set)
    for o in ds.officers:
        if o.role == OfficerRole.DIRECTOR and o.company_number not in ring_cos:
            seen[labels.officer_entity[o.officer_id]].add(o.company_number)
    assert sum(len(v) > 1 for v in seen.values()) >= 10
    assert labels.benign_groups and all(len(g) >= 3 for g in labels.benign_groups)
    assert not set().union(*map(set, labels.benign_groups)) & ring_cos


def test_benign_only_pool():
    ds, labels = _small(300, 0)
    assert labels.rings == [] and len(ds.companies) == 300


def test_realistic_preset_density():
    cfg = load_config()
    s = cfg.synth_preset("realistic").model_copy(
        update={"n_companies": 2000, "n_rings": 6, "benign_groups": 30})  # groups hit window edges
    ds, labels = generate(s, 5, load_lexicon(cfg.paths.theme_lexicon))
    days = Counter(c.incorporation_date for c in ds.companies)
    assert len(days) == 4 and min(days).weekday() == 0
    # rings, including multi-day bursts, fit inside the 4-day window
    assert all(min(days) <= c.incorporation_date <= max(days) for c in ds.companies)
    assert len(labels.rings) == 6


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError):
        load_config().synth_preset("nope")


def test_appointment_histories_match_the_register_shape(pool):
    ds, labels = pool
    by_sid = ds.appointments
    for o in ds.officers:
        if o.role == OfficerRole.DIRECTOR and o.officer_kind == OfficerKind.INDIVIDUAL:
            assert o.source_officer_id in by_sid
            assert o.company_number in {a.company_number for a in by_sid[o.source_officer_id]}
        if o.role == OfficerRole.PSC:
            assert o.source_officer_id is None     # PSC records carry no appointments link
    pool_numbers = {c.company_number for c in ds.companies}
    earlier = [a for apps in by_sid.values() for a in apps
               if a.company_number not in pool_numbers]
    assert earlier and all(a.company_number in ds.profiles for a in earlier)
    with_history = sum(1 for apps in by_sid.values()
                       if any(a.company_number not in pool_numbers for a in apps))
    assert 0.2 < with_history / len(by_sid) < 0.6


def test_histories_leave_the_pool_unchanged(monkeypatch):
    from ringdetect.synth import history

    with_hist, _ = _small(400, 3, seed=11)
    monkeypatch.setattr(history, "add_histories", lambda *a, **k: None)
    without, _ = _small(400, 3, seed=11)
    assert not without.appointments
    assert with_hist.companies == without.companies
    strip = [o.model_copy(update={"source_officer_id": None}) for o in with_hist.officers]
    assert strip == without.officers
