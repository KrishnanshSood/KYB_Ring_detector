"""Signals, graph, scoring and selection on small hand-built pools."""

from datetime import date, timedelta

import pytest

from ringdetect.config import load_config
from ringdetect.detect.pipeline import absorb_subsets
from ringdetect.detect.scoring import score_members
from ringdetect.features.graph import PoolContext, build_graph
from ringdetect.features.signals import (
    birth_pattern,
    incorporation_burst,
    name_theme,
    shared_address,
    shared_officers,
    sic_homogeneity,
)
from ringdetect.models import (
    Address,
    Appointment,
    Cluster,
    Company,
    CompanyProfile,
    Dataset,
    Officer,
    OfficerKind,
    OfficerRole,
)
from ringdetect.normalize.names import build_theme_index, load_lexicon
from ringdetect.normalize.people import format_ch_name

CFG = load_config()
INDEX = build_theme_index(load_lexicon(CFG.paths.theme_lexicon))
START = date(2026, 11, 2)
SURNAMES = ["Abbott", "Bain", "Carver", "Dorsey", "Ennis", "Furlong", "Gant", "Hobbs", "Irwin",
            "Jessop", "Kidd", "Lomax", "Mabey", "Nutt", "Orme", "Pask", "Quill", "Royle"]
WORDS = ["ALDER", "BIRCH", "COPSE", "DELL", "FERN", "GLEN", "HEATH", "KNOLL", "LARCH", "MOSS",
         "NOOK", "OSIER", "POPLAR", "REED", "SEDGE", "TANSY", "VALE", "WEALD"]


class Pool:
    """A tiny pool builder: benign background plus whatever a test adds."""

    def __init__(self, background: int = 120, days: int = 30):
        self.companies: list[Company] = []
        self.officers: list[Officer] = []
        self.appointments: dict[str, list[Appointment]] = {}
        self.profiles: dict[str, CompanyProfile] = {}
        for i in range(background):
            self.add(name=f"{WORDS[i % 18]} {SURNAMES[(i * 7) % 18].upper()} {i} SERVICES LTD",
                     day=i % days, address=self.addr(1000 + i), sic=[f"{10000 + i % 50}"],
                     people=[(SURNAMES[i % 18], ["Person" + str(i)], 1 + i % 12, 1950 + i % 50)])

    @staticmethod
    def addr(n: int, street: str = "Long Road", pc: str = "M1 1AA") -> Address:
        return Address(premises=str(n), address_line_1=street, postal_code=pc)

    def add(self, name, day, address, sic=None, people=(), corporate=None, secretary=None,
            corr=None) -> str:
        cn = f"{len(self.companies) + 1:08d}"
        d = START + timedelta(days=day)
        self.companies.append(Company(company_number=cn, name=name, incorporation_date=d,
                                      sic_codes=sic or ["62020"],
                                      registered_office_address=address))
        for surname, forenames, month, year in people:
            for role in (OfficerRole.DIRECTOR, OfficerRole.PSC):
                self.officers.append(Officer(
                    officer_id=f"o{len(self.officers)}", name=format_ch_name(surname, forenames),
                    role=role, dob_month=month, dob_year=year, nationality="British",
                    country_of_residence="England", company_number=cn, appointed_on=d,
                    correspondence_address=corr or self.addr(5000 + len(self.officers),
                                                             "Home Lane", "LS1 1AA"),
                    source_officer_id=(f"sid:{surname}:{forenames[0]}"
                                       if role == OfficerRole.DIRECTOR else None)))
        for ent, role in ((corporate, OfficerRole.PSC), (secretary, OfficerRole.SECRETARY)):
            if ent:
                self.officers.append(Officer(
                    officer_id=f"o{len(self.officers)}", name=ent[0], role=role,
                    officer_kind=OfficerKind.CORPORATE, registration_number=ent[1],
                    company_number=cn, appointed_on=d,
                    correspondence_address=self.addr(1, "Shell Street", "SW1 1AA")))
        return cn

    def give_history(self, who, extra_days=(), older=()) -> None:
        """A fetched appointment history for person `who`: their directorships in the
        pool, plus appointments outside it on `extra_days` (offsets from START), plus
        older companies given as (name, incorporated, accounts type or None)."""
        sid = f"sid:{who[0]}:{who[1][0]}"
        apps = [Appointment(company_number=o.company_number, appointed_on=o.appointed_on)
                for o in self.officers if o.source_officer_id == sid]
        for i, d in enumerate(extra_days):
            apps.append(Appointment(company_number=f"X{i:07d}", company_name=f"OTHER {i} LTD",
                                    appointed_on=START + timedelta(days=d)))
        for j, (name, inc, accounts) in enumerate(older):
            cn = f"OLD{j:05d}"
            apps.append(Appointment(company_number=cn, company_name=name, appointed_on=inc))
            self.profiles[cn] = CompanyProfile(
                company_number=cn, name=name, incorporation_date=inc,
                last_accounts_made_up_to=date(2025, 12, 31) if accounts else None,
                last_accounts_type=accounts)
        self.appointments[sid] = apps

    def context(self) -> PoolContext:
        ds = Dataset(companies=self.companies, officers=self.officers,
                     appointments=self.appointments, profiles=self.profiles)
        return PoolContext(ds, CFG.thresholds, INDEX)


def person(i, month=None, year=None):
    return (SURNAMES[i % 18] + "x", [f"Nominee{i}"], month or 1 + (i * 5) % 12,
            year or 1960 + (i * 3) % 30)


# --------------------------------------------------------------------------- burst


BOSS = ("Quayle", ["Martin"], 6, 1971)


def test_burst_counts_the_officers_full_history():
    p = Pool()
    group = [p.add(f"PLAIN {i} LTD", day=5, address=p.addr(9000 + i), people=[BOSS])
             for i in range(4)]
    # 4 companies in the pool: not unusual on its own
    assert incorporation_burst(group, p.context()).score == 0.0
    # the history shows 8 more appointments in the same 3 days, outside the pool
    p.give_history(BOSS, extra_days=[5, 5, 5, 6, 6, 6, 7, 7])
    ev = incorporation_burst(group, p.context())
    assert ev.score == pytest.approx(1.0)
    assert "was appointed to 12 companies between 2026-11-07 and 2026-11-09" in ev.messages[0]
    assert "4 of them in this group of 4" in ev.messages[0]
    assert "full appointment history" in ev.messages[0]


def test_burst_does_not_depend_on_the_pool_length():
    scores = []
    for days in (30, 1):
        p = Pool(days=days)
        group = [p.add(f"PLAIN {i} LTD", day=0, address=p.addr(9000 + i), people=[BOSS])
                 for i in range(4)]
        p.give_history(BOSS, extra_days=[0, 0, 1, 1])
        scores.append(incorporation_burst(group, p.context()).score)
    assert scores[0] == scores[1] > 0


def test_a_few_companies_on_one_day_are_not_a_burst():
    p = Pool()
    group = [p.add(f"OWNER {i} LTD", day=5, address=p.addr(9000 + i), people=[BOSS])
             for i in range(3)]
    p.give_history(BOSS, older=[("OLD TRADING LTD", date(2015, 3, 1), "micro-entity")])
    assert incorporation_burst(group, p.context()).score == 0.0


def test_spread_out_appointments_are_not_a_burst():
    p = Pool()
    group = [p.add(f"SPREAD {i} LTD", day=i * 5, address=p.addr(9000 + i), people=[BOSS])
             for i in range(6)]
    p.give_history(BOSS)
    assert incorporation_burst(group, p.context()).score == 0.0


def test_burst_needs_someone_linking_the_companies():
    p = Pool()
    ring = [p.add(f"RING {i} LTD", day=5, address=p.addr(9000 + i), people=[person(i)])
            for i in range(8)]
    assert incorporation_burst(ring, p.context()).score == 0.0


def test_burst_without_a_history_says_so():
    p = Pool()
    group = [p.add(f"SHELL {i} LTD", day=5, address=p.addr(9000 + i), people=[person(i)],
                   corporate=("FAR AWAY HOLDINGS LTD", "FA1")) for i in range(9)]
    ev = incorporation_burst(group, p.context())
    assert ev.score > 0
    assert "appointment history not available, counted from the pool only" in ev.messages[0]


# --------------------------------------------------------------------------- link cap


def test_one_person_and_one_address_alone_stay_below_review():
    p = Pool()
    addr = p.addr(77, "Owner Road", "B1 1AA")
    group = [p.add(f"{w} LTD", day=5, address=addr, sic=["68209"], people=[BOSS])
             for w in ("ALPHA HOMES", "BRAVO LETTINGS", "CHARLIE ESTATES")]
    p.give_history(BOSS)
    total, evidence = score_members(group, p.context(), CFG)
    by = {e.signal: e for e in evidence}
    assert by["shared_officers"].score > 0.9 and by["shared_address"].score == 1.0
    links = by["shared_officers"].contribution + by["shared_address"].contribution
    assert links == pytest.approx(CFG.thresholds.link_cap)
    assert any("together count at most 1.8" in m for m in by["shared_officers"].messages)
    assert total < CFG.thresholds.flag_score


def test_a_person_and_address_plus_a_burst_reach_review():
    p = Pool()
    addr = p.addr(77, "Owner Road", "B1 1AA")
    group = [p.add(f"{w} {i} LTD", day=5, address=addr, people=[BOSS])
             for i, w in enumerate(["ALPHA", "BRAVO", "CHARLIE", "DELTA"])]
    p.give_history(BOSS, extra_days=[5] * 8)
    total, _ = score_members(group, p.context(), CFG)
    assert total >= CFG.thresholds.flag_score


# --------------------------------------------------------------------------- officers


def test_shared_corporate_owner():
    p = Pool()
    shell = ("SOLID BEACON HOLDINGS LTD", "IB123")
    ring = [p.add(f"R{i} LTD", day=i, address=p.addr(9000 + i), people=[person(i)],
                  corporate=shell) for i in range(5)]
    ev = shared_officers(ring, p.context())
    assert ev.score == pytest.approx(1.0)
    assert ev.details["corporate"]
    assert any("Corporate owner SOLID BEACON HOLDINGS LTD" in m and "5 of 5" in m
               for m in ev.messages)


def test_corporate_secretary_is_a_service_provider_not_a_link():
    p = Pool()
    agent = ("ACME SECRETARIES LIMITED", "0999")
    cos = [p.add(f"R{i} LTD", day=i, address=p.addr(9000 + i), people=[person(i)],
                 secretary=agent) for i in range(5)]
    ctx = p.context()
    assert shared_officers(cos, ctx).score == 0.0
    assert not any(build_graph(ctx).has_edge(a, b) for a in cos for b in cos if a < b)


def test_shared_person_across_name_variants():
    p = Pool()
    variants = [["Wilhelmina", "Rose"], ["Wilhelmina"], ["Wilhelmina", "R"]]
    home = p.addr(7, "Quiet Lane", "YO1 1AA")
    ring = [p.add(f"R{i} LTD", day=i, address=p.addr(9000 + i),
                  people=[("Quarrington", variants[i % 3], 4, 1980)], corr=home)
            for i in range(4)]
    ev = shared_officers(ring, p.context())
    assert ev.score > 0.85
    assert any("spellings resolved to one person" in m for m in ev.messages)


# --------------------------------------------------------------------------- names


def test_theme_lift_over_base_rate():
    p = Pool()
    ring = [p.add(f"{w} HOLDINGS LTD", day=3, address=p.addr(9000 + i))
            for i, w in enumerate(["EIFFEL", "SPHINX", "LOUVRE", "PETRA", "TAJ"])]
    ev = name_theme(ring, p.context())
    assert ev.score > 0.5
    assert "pool base rate" in ev.messages[0] and "lift" in ev.messages[0]


def test_common_theme_in_the_pool_does_not_fire():
    p = Pool()
    for i in range(60):  # THAMES / AVON style names are everywhere in this pool
        p.add(f"{['THAMES', 'AVON', 'SEVERN', 'TRENT'][i % 4]} TRADE {i} LTD", day=i % 30,
              address=p.addr(20000 + i))
    ring = [p.add(f"{w} {i} LTD", day=3, address=p.addr(9000 + i))  # no template, theme only
            for i, w in enumerate(["THAMES", "AVON", "SEVERN", "TRENT"])]
    assert name_theme(ring, p.context()).score == 0.0


# --------------------------------------------------------------------------- births


@pytest.mark.parametrize("dobs, pattern", [
    ([(3, 1988)] * 5, "identical"),
    ([(m, 1990) for m in range(1, 6)], "sequential_months"),
    ([(6, y) for y in range(1980, 1985)], "sequential_years"),
    ([(1, 1930), (5, 1931), (9, 1929), (2, 1975), (8, 1966)], "implausible_age"),
])
def test_birth_patterns(dobs, pattern):
    p = Pool()
    ring = [p.add(f"R{i} LTD", day=i, address=p.addr(9000 + i),
                  people=[person(i, month=m, year=y)]) for i, (m, y) in enumerate(dobs)]
    ev = birth_pattern(ring, p.context())
    assert ev.score > 0.3
    assert pattern in {ev.details["pattern"]} | {
        m for m in ("identical", "sequential_months", "sequential_years", "implausible_age",
                    "birth_span") if m == ev.details["pattern"]}


def test_one_person_on_many_companies_is_not_a_birth_pattern():
    p = Pool()
    same = ("Zebedee", ["Solo"], 3, 1988)
    ring = [p.add(f"R{i} LTD", day=i, address=p.addr(9000 + i), people=[same])
            for i in range(5)]
    assert birth_pattern(ring, p.context()).score == 0.0


# --------------------------------------------------------------------------- address


def test_shared_address_written_differently():
    p = Pool()
    spellings = [Address(premises="12", address_line_1="Oak Street", postal_code="NG1 2AB"),
                 Address(address_line_1="12 Oak St.", postal_code="ng12ab"),
                 Address(premises="12", address_line_1="OAK ST", postal_code="NG1 2AB",
                         country="UK")]
    ring = [p.add(f"R{i} LTD", day=i, address=spellings[i % 3]) for i in range(6)]
    ev = shared_address(ring, p.context())
    assert ev.score == pytest.approx(1.0)
    assert "written 3 different ways" in ev.messages[0]


def test_formation_agent_address_counts_for_little():
    p = Pool()
    agent = Address(premises="Suite 1, Agent House", address_line_1="1 Main Street",
                    postal_code="EC1A 1AA")
    cos = [p.add(f"AG{i} LTD", day=i % 30, address=agent) for i in range(60)]
    ctx = p.context()
    ev = shared_address(cos[:5], ctx)
    assert ev.score <= CFG.thresholds.formation_agent_weight + 1e-9
    assert "formation agent" in ev.messages[0]


def test_household_address_is_not_a_shared_address():
    p = Pool()
    home = p.addr(3, "Family Road", "BS1 1AA")
    family = [p.add(f"FAM{i} LTD", day=i * 4, address=p.addr(9000 + i),
                    people=[("Okonjo", [f"Child{i}"], 1 + i, 1970 + i)], corr=home)
              for i in range(4)]
    assert shared_address(family, p.context()).score == 0.0


# --------------------------------------------------------------------------- SIC


def test_generic_sic_scores_higher_than_specific():
    p = Pool()
    generic = [p.add(f"G{i} LTD", day=i, address=p.addr(9000 + i), sic=["82990"])
               for i in range(5)]
    specific = [p.add(f"S{i} LTD", day=i, address=p.addr(9100 + i), sic=["43220"])
                for i in range(5)]
    ctx = p.context()
    g, s = sic_homogeneity(generic, ctx), sic_homogeneity(specific, ctx)
    assert g.score > s.score > 0
    assert "generic SIC code 82990" in g.messages[0]


# --------------------------------------------------------------------------- selection


def test_absorb_subsets_keeps_the_whole_ring():
    whole = Cluster(cluster_id="a", company_numbers=[str(i) for i in range(20)], score=6.0,
                    sources=["graph"])
    slice_ = Cluster(cluster_id="b", company_numbers=[str(i) for i in range(8)], score=7.0,
                     sources=["names"])
    other = Cluster(cluster_id="c", company_numbers=["x", "y", "z"], score=3.0)
    kept = absorb_subsets([slice_, whole, other])
    assert [c.cluster_id for c in kept] == ["a", "c"]
    assert kept[0].sources == ["graph", "names"]


def test_every_fired_signal_explains_itself():
    p = Pool()
    shell = ("QUIET HARBOUR LTD", "QH1")
    addr = p.addr(77, "Ring Road", "B1 1AA")
    ring = [p.add(f"{w} HOLDINGS LTD", day=4, address=addr, sic=["82990"],
                  people=[person(i, month=2, year=1988)], corporate=shell)
            for i, w in enumerate(["EIFFEL", "SPHINX", "LOUVRE", "PETRA", "TAJ", "KREMLIN"])]
    total, evidence = score_members(ring, p.context(), CFG)
    fired = [e for e in evidence if e.score > 0]
    assert {e.signal for e in fired} == {"incorporation_burst", "shared_officers", "name_theme",
                                         "birth_pattern", "shared_address", "sic_homogeneity"}
    assert all(e.messages for e in fired)
    assert total >= CFG.thresholds.flag_score


# --------------------------------------------------------------------------- legit group

from ringdetect.features.signals import legitimate_group  # noqa: E402


def _group(p, stem="NOWAK", sic="68100", people=None, parent=True, day=6):
    parent_ent = (f"{stem} GROUP LTD", "12345678") if parent else None
    people = people or [("Nowak", ["Piotr"], 4, 1970)]
    return [p.add(f"{stem} {sfx} LTD", day=day, address=p.addr(42, "Group Road", "B2 2BB"),
                  sic=[sic], people=people, corporate=parent_ent)
            for sfx in ("PROPERTIES", "HOMES", "ESTATES", "LETTINGS", "FINANCE")]


def test_legitimate_group_fires_with_reasons():
    p = Pool()
    group = _group(p)
    ev = legitimate_group(group, p.context())
    assert ev.score == pytest.approx(1.0)
    text = " ".join(ev.messages)
    assert "share the stem NOWAK" in text and "director NOWAK, Piotr" in text
    assert "UK-registered parent NOWAK GROUP LTD" in text
    assert "same person directs" in text and "specific SIC" in text
    assert "not cleared" in text


def test_legitimate_group_lowers_score_below_flag():
    p = Pool()
    group = _group(p)
    total, evidence = score_members(group, p.context(), CFG)
    legit = next(e for e in evidence if e.signal == "legitimate_group")
    assert legit.contribution < 0
    assert total < CFG.thresholds.flag_score


def test_legitimate_group_needs_a_matching_brand():
    p = Pool()
    # shared stem but no director surname or UK parent with that stem
    cos = _group(p, stem="ZENITH", people=[("Okafor", ["Ada"], 4, 1970)], parent=False)
    assert legitimate_group(cos, p.context()).score == 0.0


def test_an_older_brand_company_with_accounts_counts():
    p = Pool()
    who = ("Okafor", ["Ada"], 4, 1970)
    cos = _group(p, stem="ZENITH", people=[who], parent=False)
    p.give_history(who, older=[("ZENITH TRADING LIMITED", date(2012, 5, 1),
                                "total-exemption-full")])
    ev = legitimate_group(cos, p.context())
    assert ev.score > 0
    assert "older company ZENITH TRADING LIMITED (incorporated in 2012" in ev.messages[0]


@pytest.mark.parametrize("incorporated, accounts", [
    (date(2012, 5, 1), "dormant"),          # a dormant shell does not count
    (date(2012, 5, 1), None),               # nor one with no accounts filed
    (date(2026, 6, 1), "micro-entity"),     # nor one less than a year older
])
def test_older_company_must_be_old_and_trading(incorporated, accounts):
    p = Pool()
    who = ("Okafor", ["Ada"], 4, 1970)
    cos = _group(p, stem="ZENITH", people=[who], parent=False)
    p.give_history(who, older=[("ZENITH TRADING LIMITED", incorporated, accounts)])
    assert legitimate_group(cos, p.context()).score == 0.0


def test_a_shared_brand_word_alone_is_not_legitimate():
    p = Pool()
    who = ("Okafor", ["Ada"], 4, 1970)
    cos = _group(p, stem="ZENITH", people=[who], parent=False)
    p.give_history(who, older=[("UNRELATED BAKERY LIMITED", date(2010, 1, 1), "full")])
    assert legitimate_group(cos, p.context()).score == 0.0


def test_nominees_and_generic_sic_weaken_it():
    p = Pool()
    nominees = [p.add(f"NOWAK {sfx} LTD", day=6, address=p.addr(42, "Group Road", "B2 2BB"),
                      sic=["82990"], people=[person(i)], corporate=("NOWAK GROUP LTD", "12345678"))
                for i, sfx in enumerate(("PROPERTIES", "HOMES", "ESTATES", "LETTINGS"))]
    ev = legitimate_group(nominees, p.context())
    assert 0 < ev.score < 0.5
    assert any("appear on only one company" in m for m in ev.messages)


def test_a_ring_imitating_a_group_is_lowered_not_vetoed():
    p = Pool()
    ring = [p.add(f"NOWAK {w} LTD", day=6, address=p.addr(42, "Group Road", "B2 2BB"),
                  sic=["68100"], people=[("Nowak", ["Piotr"], 4, 1970), person(i, 2, 1988)],
                  corporate=("NOWAK GROUP LTD", "12345678"))
            for i, w in enumerate(["EIFFEL", "SPHINX", "LOUVRE", "PETRA", "TAJ", "KREMLIN"])]
    p.give_history(("Nowak", ["Piotr"], 4, 1970), extra_days=[6] * 6)  # and a burst
    total, evidence = score_members(ring, p.context(), CFG)
    legit = next(e for e in evidence if e.signal == "legitimate_group")
    assert legit.score > 0 and legit.contribution < 0
    assert total >= CFG.thresholds.flag_score  # other evidence still flags it


# --------------------------------------------------------------------------- theme blocks

from ringdetect.detect.clusters import theme_block_candidates  # noqa: E402


def test_theme_block_finds_a_ring_with_no_shared_person_or_address():
    p = Pool()
    words = ["EIFFEL", "SPHINX", "LOUVRE", "PETRA", "TAJ", "KREMLIN"]
    ring = [p.add(f"{w} {['DESIGN', 'MEDIA', 'TRAVEL'][i % 3]} LTD", day=9,
                  address=p.addr(9000 + i), people=[person(i, month=2, year=1988)])
            for i, w in enumerate(words)]
    ctx = p.context()
    blocks = [c.members for c in theme_block_candidates(ctx)]
    assert sorted(ring) in [sorted(b) for b in blocks]
    total, evidence = score_members(ring, ctx, CFG, theme_block=True)
    by = {e.signal: e for e in evidence}
    assert "concentration in time" in by["name_theme"].messages[0]
    assert by["incorporation_burst"].contribution == 0.0
    assert total >= CFG.thresholds.flag_score  # theme concentration + birth pattern


def test_theme_concentration_is_low_when_the_theme_is_busy_that_day():
    p = Pool()
    for i in range(40):  # an ordinary busy day of landmark-named companies
        p.add(f"PYRAMID {i} PLUMBING LTD", day=9, address=p.addr(30000 + i))
    for d in range(30):
        p.add(f"SPHINX {d} PLUMBING LTD", day=d, address=p.addr(31000 + d))
    block = [c.company_number for c in p.companies
             if c.incorporation_date == START + timedelta(days=9) and "PYRAMID" in c.name]
    from ringdetect.features.signals import theme_concentration

    ev = theme_concentration(block[:6], p.context())
    assert ev.score < 0.3


# --------------------------------------------------------------------------- scoring rules


def test_one_shared_person_alone_counts_half():
    p = Pool()
    serial = ("Hartley", ["Joan"], 4, 1970)
    names = ["ARBOUR CONSULTING", "BRAMBLE BAKERY", "CINDER MOTORS", "DUNE DESIGN",
             "EMBER CATERING"]
    members = [p.add(f"{n} LTD", day=i * 5, address=p.addr(40000 + i), people=[serial],
                     sic=[f"{70000 + i}"]) for i, n in enumerate(names)]
    total, evidence = score_members(members, p.context(), CFG)
    officers = next(e for e in evidence if e.signal == "shared_officers")
    assert officers.score > 0.9
    assert officers.contribution == round(CFG.weights["shared_officers"] * officers.score * 0.5, 3)
    assert "serial directors" in officers.messages[-1]
    assert total < CFG.thresholds.flag_score


def test_shared_person_with_shared_address_counts_full():
    p = Pool()
    ctrl = ("Hartley", ["Joan"], 4, 1970)
    members = [p.add(f"{w} CONSULTING LTD", day=i * 5, address=p.addr(7, "Quay St", "BS1 4QQ"),
                     people=[ctrl], sic=[f"{70000 + i}"])
               for i, w in enumerate(["ARBOUR", "BRAMBLE", "CINDER", "DUNE", "EMBER"])]
    _, evidence = score_members(members, p.context(), CFG)
    officers = next(e for e in evidence if e.signal == "shared_officers")
    assert not any("half weight" in m for m in officers.messages)


def test_flagged_pieces_of_one_network_are_merged():
    from ringdetect.detect.pipeline import merge_linked
    from ringdetect.detect.scoring import score_cluster

    p = Pool()
    ctrl = ("Stone", ["Hao"], 6, 1979)
    addr = p.addr(22, "Station Street", "EH11 8DJ")
    rivers = ["NILE", "SEINE", "GANGES", "MERSEY", "DANUBE"]
    planets = ["JUPITER", "SATURN", "NEPTUNE", "PLUTO", "MARS"]
    a = [p.add(f"{w} TRADING LTD", day=3, address=addr, people=[ctrl, person(i)])
         for i, w in enumerate(rivers)]
    b = [p.add(f"{w} TRADING LTD", day=5, address=addr, people=[ctrl, person(10 + i)])
         for i, w in enumerate(planets)]
    ctx = p.context()
    pieces = [score_cluster(cid, m, ["names"], ctx, CFG) for cid, m in (("x", a), ("y", b))]
    assert all(c.score >= CFG.thresholds.flag_score for c in pieces)
    merged = merge_linked(pieces, ctx, CFG, frozenset())
    assert len(merged) == 1 and merged[0].size == 10
    # Unlinked flagged clusters stay apart.
    assert len(merge_linked(pieces[:1], ctx, CFG, frozenset())) == 1


def test_absorbed_group_survives_when_its_parent_is_dropped():
    from ringdetect.detect.pipeline import select

    ring = [f"r{i}" for i in range(5)]
    others = [f"x{i}" for i in range(9)]
    # Scores under the flag threshold, so selection alone is exercised (no merging).
    claimer = Cluster(cluster_id="a", company_numbers=others, score=2.0)
    parent = Cluster(cluster_id="b", company_numbers=sorted(ring + others), score=1.3)
    child = Cluster(cluster_id="c", company_numbers=ring, score=1.5)
    kept = absorb_subsets([claimer, parent, child])
    assert child not in kept                       # folded into the parent ...
    chosen = select(kept, None, CFG, frozenset(), fallbacks=[child])
    assert sorted(c.size for c in chosen) == [5, 9]  # ... but back once the parent is dropped


def test_trim_removes_members_tied_only_by_date_and_sic():
    from ringdetect.detect.pipeline import trim_boundary
    from ringdetect.detect.scoring import score_cluster

    p = Pool()
    addr = p.addr(9, "Quay St", "BS1 4QQ")
    ctrl = ("Stone", ["Hao"], 6, 1979)
    ring = [p.add(f"{w} TRADING LTD", day=3, address=addr, people=[ctrl, person(i)],
                  sic=["82990"])
            for i, w in enumerate(["NILE", "SEINE", "GANGES", "MERSEY", "DANUBE"])]
    # Same day and SIC code, otherwise unrelated: no shared person, address or theme.
    strays = [p.add(f"STRAY {i} SERVICES LTD", day=3, address=p.addr(60000 + i),
                    people=[person(40 + i)], sic=["82990"]) for i in range(3)]
    ctx = p.context()
    c = score_cluster("x", ring + strays, ["graph"], ctx, CFG)
    trimmed = trim_boundary(c, ctx, CFG, frozenset())
    assert sorted(trimmed.company_numbers) == sorted(ring)
    assert trimmed.trimmed == sorted(strays)
    assert trimmed.score >= CFG.thresholds.flag_score and trimmed.flagged


def test_incidental_shared_company_does_not_merge_two_networks():
    from ringdetect.detect.pipeline import merge_linked
    from ringdetect.detect.scoring import score_cluster

    p = Pool()
    a_addr, b_addr = p.addr(1, "Quay St", "BS1 4QQ"), p.addr(2, "Dock Rd", "L3 4AA")
    a_ctrl, b_ctrl = ("Stone", ["Hao"], 6, 1979), ("Bell", ["John"], 3, 1993)
    a = [p.add(f"{w} TRADING LTD", day=3, address=a_addr, people=[a_ctrl, person(i)])
         for i, w in enumerate(["NILE", "SEINE", "GANGES", "MERSEY", "DANUBE"])]
    b = [p.add(f"{w} CAPITAL LTD", day=4, address=b_addr, people=[b_ctrl, person(10 + i)])
         for i, w in enumerate(["JUPITER", "SATURN", "NEPTUNE", "PLUTO", "MARS"])]
    # One company of network B also has network A's controller on it.
    p.add("ODD ONE LTD", day=4, address=b_addr, people=[b_ctrl, a_ctrl])
    b.append(p.companies[-1].company_number)
    ctx = p.context()
    pieces = [score_cluster(cid, m, ["graph"], ctx, CFG) for cid, m in (("a", a), ("b", b))]
    assert all(c.flagged for c in pieces)
    assert len(merge_linked(pieces, ctx, CFG, frozenset())) == 2


# --------------------------------------------------------------------------- real-data fixes


@pytest.mark.parametrize("token, key", [("QUENBERRYS", "quenberry"), ("QUENBERRY'S", "quenberry"),
                                        ("QUENBERRY", "quenberry"), ("ROSS", "ross"),
                                        ("ARKS", "arks")])
def test_stem_key_folds_plurals_and_possessives(token, key):
    from ringdetect.features.signals import _stem_key

    assert _stem_key(token) == key        # "ss" endings and short words are left alone


@pytest.mark.parametrize("place, reg, uk", [
    ("Uk Register Of Companies", None, True), ("Companies House", None, True),
    ("England & Wales", None, True), ("Registrar Of Companies For England And Wales", None, True),
    ("United Kingdom", None, True), ("New South Wales", None, False),
    ("Register Of Companies", None, False), ("Register Of Companies", "16999002", True),
    ("HONG KONG", "1234567", False), (None, "SC123456", True),
])
def test_uk_registry_spellings(place, reg, uk):
    from ringdetect.features.signals import _uk_registered

    assert _uk_registered(place, reg) is uk


def test_plural_brand_matches_a_uk_parent():
    from ringdetect.features.signals import legitimate_group

    p = Pool()
    parent = ("QUENBERRY FIELDS PROPERTY GROUP LIMITED", "16999001")
    owners = [("Ashgrove", ["Tamsin"], 2, 1981), ("Pellow", ["Oskar"], 8, 1966)]
    members = [p.add(n, day=4, address=p.addr(6, "Fictional Square", "ZZ1 1ZZ"),
                     people=owners, corporate=parent, sic=["68100"])
               for n in ("QUENBERRY FIELDS LTD", "QUENBERRYS (NORTH) LIMITED",
                         "QUENBERRYS (SOUTH) LIMITED")]
    ev = legitimate_group(members, p.context())
    assert ev.score > 0 and "QUENBERRY" in ev.messages[0]


def test_generic_template_counts_far_below_a_theme():
    p = Pool()
    tpl = [p.add(f"{w} MANAGEMENT COMPANY LIMITED", day=4, address=p.addr(20000 + i))
           for i, w in enumerate(["EUROPA HOUSE", "EGGLESTON COURT", "WATERSIDE COURT",
                                  "LONDON HOUSE", "VICTORIA HOUSE"])]
    ctx = p.context()
    ev = name_theme(tpl, ctx)
    assert "generic business word" in ev.messages[0]
    assert ev.score <= CFG.thresholds.name_template_factor
