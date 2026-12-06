"""Benign background population of companies and officers.

The background is built to make false positives possible, because a detector
that is only tested against clean noise proves nothing:

* formation agents register a large share of companies at a handful of
  addresses, every day, often with the agent's own corporate secretary;
* some people legitimately direct several new companies;
* families set up companies together (same surname, same home address);
* small corporate groups incorporate several subsidiaries on one day at one
  address with one parent company as PSC. These look like rings and are not.

Everything is driven by one random.Random(seed), so a seed gives the same pool.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field
from datetime import date, timedelta

from ringdetect.config import SynthConfig
from ringdetect.models import Address, Company, Dataset, Officer, OfficerKind, OfficerRole
from ringdetect.normalize.names import load_lexicon  # noqa: F401  (re-exported)
from ringdetect.normalize.people import format_ch_name
from ringdetect.synth import vocab
from ringdetect.synth.labels import Labels, RingLabel

_POSTCODE_LETTERS = "ABDEFGHJLNPQRSTUWXYZ"
_ID_ALPHABET = string.ascii_letters + string.digits + "-_"


# --------------------------------------------------------------------------- drafts


@dataclass
class Person:
    pid: str
    surname: str
    forenames: list[str]
    dob_month: int
    dob_year: int
    nationality: str
    country_of_residence: str
    home: Address


@dataclass
class Entity:
    """A corporate or legal-person officer/PSC."""

    eid: str
    name: str
    kind: OfficerKind
    address: Address
    registration_number: str | None = None
    place_registered: str | None = None


@dataclass
class DraftOfficer:
    entity_id: str
    name: str
    role: OfficerRole
    kind: OfficerKind
    correspondence_address: Address
    appointed_on: date
    resigned_on: date | None = None
    dob_month: int | None = None
    dob_year: int | None = None
    nationality: str | None = None
    country_of_residence: str | None = None
    registration_number: str | None = None
    place_registered: str | None = None


@dataclass
class DraftCompany:
    key: str
    name: str
    incorporation_date: date
    sic_codes: list[str]
    address: Address
    officers: list[DraftOfficer] = field(default_factory=list)


# --------------------------------------------------------------------------- builder


class PoolBuilder:
    """Shared machinery for benign companies and planted rings."""

    def __init__(self, cfg: SynthConfig, rng: random.Random, lexicon: dict[str, list[str]]):
        self.cfg = cfg
        self.rng = rng
        self.lexicon = lexicon
        self.ref_year = cfg.start_date.year
        self.days = [cfg.start_date + timedelta(days=i) for i in range(cfg.days)]
        # Weekends see far fewer incorporations.
        self.day_weights = [1.0 if d.weekday() < 5 else 0.35 for d in self.days]
        self.companies: list[DraftCompany] = []
        self.names_taken: set[str] = set()
        self.people: list[Person] = []
        self.serial_people: list[Person] = []
        self.entities: list[Entity] = []
        self.namesake_pairs: list[tuple[str, str]] = []
        self._counter = 0
        # For appointment histories (synth/history.py); no effect on the pool itself.
        self.history_role: dict[str, str] = {}   # pid -> ring_controller | ring_nominee | group
        self.group_brand: dict[str, str] = {}    # pid -> brand of a legitimate group

    # ---- basics

    def _next(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}{self._counter:06d}"

    def weighted(self, pairs: list[tuple[str, float]]) -> str:
        values, weights = zip(*pairs, strict=True)
        return self.rng.choices(values, weights=weights)[0]

    def random_day(self) -> date:
        return self.rng.choices(self.days, weights=self.day_weights)[0]

    def legal_suffix(self) -> str:
        return self.weighted(vocab.LEGAL_SUFFIXES)

    # ---- addresses

    def postcode(self, area: str) -> str:
        letters = "".join(self.rng.choices(_POSTCODE_LETTERS, k=2))
        return f"{area}{self.rng.randint(1, 20)} {self.rng.randint(1, 9)}{letters}"

    def new_address(self, kind: str = "residential") -> Address:
        locality, area = self.rng.choice(vocab.TOWNS)
        street = f"{self.rng.choice(vocab.STREET_NAMES)} {self.weighted(vocab.STREET_TYPES)}"
        number = str(self.rng.randint(1, 240))
        line2 = None
        if kind == "residential" and self.rng.random() < 0.25:
            number = f"Flat {self.rng.randint(1, 30)}, {number}"
        elif kind == "office":
            building = f"{self.rng.choice(vocab.STREET_NAMES)} {self.rng.choice(vocab.BUILDINGS)}"
            unit = (f"Suite {self.rng.randint(1, 40)}" if self.rng.random() < 0.5
                    else f"Unit {self.rng.randint(1, 25)}")
            number = f"{unit}, {building}"
        country = self.weighted([("England", 6), ("United Kingdom", 4)])
        if locality in ("Glasgow", "Edinburgh"):
            country = "Scotland"
        elif locality == "Cardiff":
            country = "Wales"
        return Address(premises=number, address_line_1=street, address_line_2=line2,
                       locality=locality, postal_code=self.postcode(area), country=country)

    def address_variant(self, a: Address) -> Address:
        """The same place, written differently: abbreviations, case, spacing."""
        d = a.model_dump()
        ops = self.rng.sample(["abbrev", "upper", "nospace", "merge", "country"],
                              k=self.rng.randint(1, 3))
        line1 = d["address_line_1"] or ""
        if "abbrev" in ops:
            for full, short in vocab.STREET_ABBREV.items():
                if line1.endswith(" " + full):
                    line1 = line1[: -len(full)] + short + self.rng.choice(["", "."])
        if "merge" in ops and d["premises"]:
            line1 = f"{d['premises']} {line1}"
            d["premises"] = None
        d["address_line_1"] = line1
        if "nospace" in ops and d["postal_code"]:
            d["postal_code"] = d["postal_code"].replace(" ", "")
        if "country" in ops:
            d["country"] = self.rng.choice([None, "United Kingdom", "England", "UK"])
        if "upper" in ops:
            d = {k: (v.upper() if isinstance(v, str) else v) for k, v in d.items()}
        return Address(**d)

    # ---- people and entities

    def dob(self) -> tuple[int, int]:
        age = int(min(max(self.rng.gauss(42, 11), 19), 88))
        return self.rng.randint(1, 12), self.ref_year - age

    def forenames(self, n: int, male: bool) -> list[str]:
        pool, weights = ((vocab.MALE_FORENAMES, vocab.MALE_WEIGHTS) if male
                         else (vocab.FEMALE_FORENAMES, vocab.FEMALE_WEIGHTS))
        names: list[str] = []
        while len(names) < n:
            name = self.rng.choices(pool, weights=weights)[0]
            if name not in names:
                names.append(name)
        return names

    def new_person(self, **overrides) -> Person:
        surname = self.rng.choices(vocab.SURNAMES, weights=vocab.SURNAME_WEIGHTS)[0]
        n_names = 1 if self.rng.random() < 0.55 else 2
        forenames = self.forenames(n_names, male=self.rng.random() < 0.6)
        month, year = self.dob()
        p = Person(
            pid=self._next("P"),
            surname=surname,
            forenames=forenames,
            dob_month=month,
            dob_year=year,
            nationality=self.weighted(vocab.NATIONALITIES),
            country_of_residence=self.weighted(vocab.COUNTRIES_OF_RESIDENCE),
            home=self.new_address("residential"),
        )
        for k, v in overrides.items():
            setattr(p, k, v)
        self.people.append(p)
        return p

    def new_namesake(self) -> Person:
        """A different person with the same surname, first forename and month/year of
        birth as an existing one, living elsewhere. Middle names always differ (one has
        none, or they are different), as they would for two real people."""
        t = self.rng.choice(self.people)
        male = t.forenames[0] in vocab.MALE_FORENAMES
        if len(t.forenames) > 1 and self.rng.random() < 0.5:
            forenames = [t.forenames[0]]
        else:
            middle = [m for m in self.forenames(3, male) if m not in t.forenames][:1]
            forenames = [t.forenames[0]] + middle
        p = self.new_person(surname=t.surname, forenames=forenames, dob_month=t.dob_month,
                            dob_year=t.dob_year, nationality=t.nationality,
                            country_of_residence=t.country_of_residence)
        self.namesake_pairs.append((t.pid, p.pid))
        return p

    def pick_person(self) -> Person:
        """A new person, now and then a legitimate serial director, or a namesake."""
        if self.serial_people and self.rng.random() < 0.04:
            return self.rng.choice(self.serial_people)
        if self.people and self.rng.random() < self.cfg.namesake_share:
            p = self.new_namesake()
        else:
            p = self.new_person()
        if self.rng.random() < self.cfg.multi_director_share:
            self.serial_people.append(p)
        return p

    def render_name(self, p: Person, variant_prob: float) -> str:
        """Companies House style name, occasionally abbreviated as real filings are."""
        forenames = list(p.forenames)
        r = self.rng.random()
        if len(forenames) > 1 and r < variant_prob:
            forenames = self.rng.choice([forenames[:1], [forenames[0], forenames[1][0]]])
        elif r < variant_prob * 1.3:
            forenames = [forenames[0][0]] + forenames[1:]
        return format_ch_name(p.surname, forenames)

    def new_entity(self, name: str, kind: OfficerKind = OfficerKind.CORPORATE,
                   place: str = "England and Wales", address: Address | None = None) -> Entity:
        reg = None
        if kind == OfficerKind.CORPORATE:
            reg = (f"{self.rng.randint(10_000_000, 15_999_999):08d}" if place == "England and Wales"
                   else "".join(self.rng.choices(string.ascii_uppercase + string.digits, k=7)))
        e = Entity(eid=self._next("E"), name=name, kind=kind,
                   address=address or self.new_address("office"),
                   registration_number=reg, place_registered=place)
        self.entities.append(e)
        return e

    # ---- appointments

    def resignation(self, appointed: date) -> date | None:
        if self.rng.random() < 0.02:
            return appointed + timedelta(days=self.rng.randint(3, 40))
        return None

    def appoint_person(self, c: DraftCompany, p: Person, role: OfficerRole,
                       corr: Address | None = None, variant_prob: float = 0.1,
                       name: str | None = None) -> DraftOfficer:
        o = DraftOfficer(
            entity_id=p.pid,
            name=name or self.render_name(p, variant_prob),
            role=role,
            kind=OfficerKind.INDIVIDUAL,
            correspondence_address=corr or p.home,
            appointed_on=c.incorporation_date,
            resigned_on=self.resignation(c.incorporation_date) if role != OfficerRole.PSC else None,
            dob_month=p.dob_month,
            dob_year=p.dob_year,
            nationality=p.nationality,
            country_of_residence=p.country_of_residence,
        )
        c.officers.append(o)
        return o

    def appoint_entity(self, c: DraftCompany, e: Entity, role: OfficerRole,
                       name: str | None = None, drop_reg: bool = False) -> DraftOfficer:
        o = DraftOfficer(
            entity_id=e.eid,
            name=name or e.name,
            role=role,
            kind=e.kind,
            correspondence_address=e.address,
            appointed_on=c.incorporation_date,
            registration_number=None if drop_reg else e.registration_number,
            place_registered=e.place_registered,
        )
        c.officers.append(o)
        return o

    # ---- companies

    def claim_name(self, name: str) -> bool:
        if name in self.names_taken:
            return False
        self.names_taken.add(name)
        return True

    def benign_name(self) -> tuple[str, str | None]:
        """Returns (name, industry word or None)."""
        rng = self.rng
        for _ in range(50):
            industry = rng.choice(list(vocab.INDUSTRIES))
            noun = rng.choice(vocab.NOUNS)
            if rng.random() < self.cfg.benign_theme_rate:  # "THAMES PLUMBING LTD" is legit
                theme_words = rng.choice(list(self.lexicon.values()))
                noun = rng.choice(theme_words)
            template = rng.choices(range(8), weights=[22, 16, 8, 10, 8, 10, 18, 8])[0]
            if template == 0:
                stem, ind = f"{rng.choice(vocab.SURNAMES).upper()} {industry}", industry
            elif template == 1:
                stem, ind = f"{rng.choice(vocab.ADJECTIVES)} {noun}", None
            elif template == 2:
                stem, ind = f"{rng.choice(vocab.ADJECTIVES)} {noun} {industry}", industry
            elif template == 3:
                initials = "".join(rng.choices(string.ascii_uppercase, k=rng.choice([2, 3])))
                stem, ind = f"{initials} {industry}", industry
            elif template == 4:
                f, s = rng.choice(vocab.FORENAMES).upper(), rng.choice(vocab.SURNAMES).upper()
                stem, ind = f"{f} {s} {rng.choice(['SERVICES', 'CONSULTING', 'LTD'])}", None
                stem = stem.removesuffix(" LTD")
            elif template == 5:
                stem, ind = f"{rng.choice(vocab.TOWNS)[0].upper()} {industry}", industry
            elif template == 6:
                stem, ind = f"{noun} {rng.choice(vocab.GENERIC_WORDS)}", None
            else:
                stem, ind = f"{noun} {industry}", industry
            name = f"{stem} {self.legal_suffix()}"
            if self.claim_name(name):
                return name, ind
        raise RuntimeError("could not find a free company name")

    def sic_for(self, industry: str | None) -> list[str]:
        if industry and self.rng.random() < 0.85:
            codes = [self.rng.choice(vocab.INDUSTRIES[industry])]
        else:
            codes = [self.weighted(vocab.GENERIC_SIC)]
        if self.rng.random() < 0.2:
            extra = self.weighted(vocab.GENERIC_SIC)
            if extra not in codes:
                codes.append(extra)
        return codes

    def new_company(self, name: str, day: date, sic: list[str], address: Address) -> DraftCompany:
        c = DraftCompany(key=self._next("C"), name=name, incorporation_date=day,
                         sic_codes=sic, address=address)
        self.companies.append(c)
        return c

    # ---- output

    def finalize(self) -> tuple[Dataset, dict[str, str], dict[str, str]]:
        """Assign company numbers in incorporation order and officer ids.

        Returns the dataset, a draft-key -> company_number map and an
        officer_id -> true entity map (the latter goes to labels only).
        """
        order = sorted(self.companies, key=lambda c: (c.incorporation_date, self.rng.random()))
        key_to_number: dict[str, str] = {}
        officer_entity: dict[str, str] = {}
        companies, officers = [], []
        used_ids: set[str] = set()
        for i, c in enumerate(order):
            number = f"{16_100_000 + i:08d}"
            key_to_number[c.key] = number
            companies.append(Company(
                company_number=number, name=c.name, incorporation_date=c.incorporation_date,
                sic_codes=c.sic_codes, registered_office_address=c.address,
            ))
            for o in c.officers:
                oid = "".join(self.rng.choices(_ID_ALPHABET, k=27))
                while oid in used_ids:
                    oid = "".join(self.rng.choices(_ID_ALPHABET, k=27))
                used_ids.add(oid)
                officer_entity[oid] = o.entity_id
                officers.append(Officer(
                    officer_id=oid, name=o.name, role=o.role, officer_kind=o.kind,
                    dob_month=o.dob_month, dob_year=o.dob_year, nationality=o.nationality,
                    country_of_residence=o.country_of_residence,
                    correspondence_address=o.correspondence_address,
                    appointed_on=o.appointed_on, resigned_on=o.resigned_on,
                    company_number=number, registration_number=o.registration_number,
                    place_registered=o.place_registered,
                ))
        return Dataset(companies=companies, officers=officers, source="synthetic"), \
            key_to_number, officer_entity


# --------------------------------------------------------------------------- benign pool


@dataclass
class FormationAgent:
    address: Address
    secretary: Entity
    weight: float


def make_agents(b: PoolBuilder) -> list[FormationAgent]:
    agents = []
    for i in range(b.cfg.formation_agents):
        word = b.rng.choice(vocab.NOUNS)
        addr = b.new_address("office")
        sec = b.new_entity(f"{word} SECRETARIES LIMITED", address=addr)
        agents.append(FormationAgent(address=addr, secretary=sec, weight=1 / (i + 1) ** 1.1))
    return agents


def add_benign_company(b: PoolBuilder, agents: list[FormationAgent]) -> DraftCompany:
    rng = b.rng
    day = b.random_day()
    agent = None
    if rng.random() < b.cfg.formation_agent_share:
        agent = rng.choices(agents, weights=[a.weight for a in agents])[0]
        # Agents' own staff and old records write their address inconsistently.
        address = agent.address if rng.random() < 0.8 else b.address_variant(agent.address)
    else:
        address = b.new_address("office" if rng.random() < 0.3 else "residential")
    name, industry = b.benign_name()
    c = b.new_company(name, day, b.sic_for(industry), address)

    n_directors = rng.choices([1, 2, 3], weights=[75, 22, 3])[0]
    first = b.pick_person()
    directors = [first]
    for _ in range(n_directors - 1):
        if rng.random() < 0.4:  # family business: same surname, same home
            directors.append(b.new_person(surname=first.surname, home=first.home))
        else:
            directors.append(b.pick_person())

    for p in directors:
        if agent and rng.random() < 0.7:
            corr = address
        else:
            corr = address if rng.random() < 0.5 else p.home
        b.appoint_person(c, p, OfficerRole.DIRECTOR, corr=corr)

    r = rng.random()
    if r < 0.05:  # legitimate corporate parent
        parent = b.new_entity(f"{rng.choice(vocab.SURNAMES).upper()} GROUP LIMITED")
        b.appoint_entity(c, parent, OfficerRole.PSC)
    elif r < 0.053:
        trust = b.new_entity(
            f"THE TRUSTEES OF THE {rng.choice(vocab.SURNAMES).upper()} FAMILY TRUST",
            kind=OfficerKind.LEGAL_PERSON,
        )
        b.appoint_entity(c, trust, OfficerRole.PSC)
    else:
        for i, p in enumerate(directors):
            if i == 0 or rng.random() < 0.6:
                b.appoint_person(c, p, OfficerRole.PSC, corr=p.home, variant_prob=0.05)

    if agent and rng.random() < 0.3:
        b.appoint_entity(c, agent.secretary, OfficerRole.SECRETARY)
    return c


def add_benign_group(b: PoolBuilder, agents: list[FormationAgent]) -> list[DraftCompany]:
    """A legitimate parent company setting up several subsidiaries together."""
    rng = b.rng
    brand = rng.choice([rng.choice(vocab.NOUNS), rng.choice(vocab.SURNAMES).upper()])
    if rng.random() < 0.3:
        address = rng.choice(agents).address
    else:
        address = b.new_address("office")
    parent = b.new_entity(f"{brand} GROUP {b.legal_suffix()}", address=address)
    directors = [b.new_person() for _ in range(rng.choice([1, 2]))]
    for p in directors:
        b.history_role[p.pid] = "group"
        b.group_brand[p.pid] = brand
    day = b.random_day()
    days = [day]
    if rng.random() < 0.2 and len(b.days) > 1:  # two-day group, kept inside the window
        other = day + timedelta(days=1) if day < b.days[-1] else day - timedelta(days=1)
        days = sorted([day, other])
    suffixes = rng.sample(["PROPERTIES", "DEVELOPMENTS", "HOMES", "ESTATES", "LETTINGS",
                           "CONSTRUCTION", "(NORTH)", "(SOUTH)", "FINANCE", "MANAGEMENT"],
                          k=rng.randint(3, 6))
    group_sic = rng.choice([["68100"], ["68209"], ["41100"], ["41202"], ["64209"]])
    members = []
    for sfx in suffixes:
        name = f"{brand} {sfx} {b.legal_suffix()}"
        if not b.claim_name(name):
            continue
        c = b.new_company(name, rng.choice(days), list(group_sic), address)
        for p in directors:
            b.appoint_person(c, p, OfficerRole.DIRECTOR, corr=address, variant_prob=0.0,
                             name=format_ch_name(p.surname, p.forenames))
        b.appoint_entity(c, parent, OfficerRole.PSC)
        members.append(c)
    return members


# --------------------------------------------------------------------------- entry point


def generate(cfg: SynthConfig, seed: int, lexicon: dict[str, list[str]]) -> tuple[Dataset, Labels]:
    """Build a full synthetic pool: benign background plus planted rings."""
    from ringdetect.synth.history import add_histories  # local imports: both use this module
    from ringdetect.synth.rings import plant_rings

    rng = random.Random(seed)
    b = PoolBuilder(cfg, rng, lexicon)

    agents = make_agents(b)
    groups = [add_benign_group(b, agents) for _ in range(cfg.benign_groups)]
    n_singletons = cfg.n_companies - sum(len(g) for g in groups)
    for _ in range(n_singletons):
        add_benign_company(b, agents)

    ring_drafts = plant_rings(b, lexicon, agents)

    dataset, key_to_number, officer_entity = b.finalize()
    # Its own random stream: the pool is identical with or without histories.
    add_histories(b, dataset, officer_entity, random.Random(seed * 7919 + 1))
    labels = Labels(
        seed=seed,
        rings=[
            RingLabel(ring_id=r.ring_id, difficulty=r.difficulty, features=r.features,
                      company_numbers=sorted(key_to_number[k] for k in r.keys), notes=r.notes)
            for r in ring_drafts
        ],
        officer_entity=officer_entity,
        benign_groups=[sorted(key_to_number[c.key] for c in g) for g in groups if g],
        namesake_pairs=[list(p) for p in b.namesake_pairs],
    )
    return dataset, labels
