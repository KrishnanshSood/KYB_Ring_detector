"""Officer names and entity resolution.

Companies House returns individual officer names as "SURNAME, Forename Middle",
with the surname in capitals, for example "SMITH, John Paul" or "O'BRIEN, Mary-Jane".
This module is the single source of truth for that format: the synthetic generator
formats names with format_ch_name and the detector parses them with parse_ch_name.

resolve_officers links appointment records that belong to one person or entity:

* individuals are blocked on month and year of birth (the only birth data UK
  filings expose), then compared on surname (typo tolerant, order swaps allowed),
  forenames (initials and missing middle names allowed), nationality, country of
  residence and correspondence address. Every link carries a confidence and the
  reasons behind it.
* corporate officers match on registration number when both records have one
  (different numbers never merge) and otherwise on the cleaned name.
* merges that would put clearly different forenames into one person are
  refused, so an ambiguous "SMITH, J" cannot chain John and James together.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations

from pydantic import BaseModel, ConfigDict
from rapidfuzz import fuzz

from ringdetect.models import Officer, OfficerKind, OfficerRole
from ringdetect.normalize.addresses import normalize_address
from ringdetect.normalize.names import clean_company_name

TITLES = frozenset(
    {"mr", "mrs", "ms", "miss", "mx", "dr", "prof", "professor", "sir", "dame", "lord", "lady",
     "rev", "revd"}
)
_SUFFIXES = frozenset({"jr", "jnr", "sr", "snr", "ii", "iii", "iv", "obe", "mbe", "cbe"})


class PersonName(BaseModel):
    model_config = ConfigDict(frozen=True)

    surname: str                     # lowercase, accents stripped, e.g. "o'brien"
    forenames: tuple[str, ...] = ()  # lowercase, e.g. ("john", "paul") or ("j",)
    title: str | None = None

    @property
    def first(self) -> str | None:
        return self.forenames[0] if self.forenames else None

    @property
    def initials(self) -> str:
        return "".join(f[0] for f in self.forenames)


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("’", "'").replace("`", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def _tokens(text: str) -> list[str]:
    # Keep hyphens and apostrophes inside names; drop other punctuation such as "J." -> "j".
    return [t for t in re.split(r"[^\w'\-]+", _fold(text)) if t.strip("'-")]


def parse_ch_name(raw: str) -> PersonName:
    """Parse a Companies House individual name.

    Accepts the canonical "SURNAME, Forename Middle" form. Falls back to
    "Forename Middle Surname" when there is no comma (seen in some PSC records).
    """
    if not raw or not raw.strip():
        raise ValueError("empty officer name")

    if "," in raw:
        surname_part, _, given_part = raw.partition(",")
        surname_tokens = _tokens(surname_part)
        given = _tokens(given_part)
    else:
        toks = _tokens(raw)
        surname_tokens, given = toks[-1:], toks[:-1]

    title = None
    if given and given[0].rstrip(".") in TITLES:
        title = given.pop(0).rstrip(".")
    given = [g for g in given if g not in _SUFFIXES]
    surname_tokens = [s for s in surname_tokens if s not in _SUFFIXES]
    if not surname_tokens:
        raise ValueError(f"no surname in officer name: {raw!r}")

    return PersonName(surname=" ".join(surname_tokens), forenames=tuple(given), title=title)


def format_ch_name(surname: str, forenames: list[str] | tuple[str, ...], title: str | None = None
                   ) -> str:
    """Render a name the way Companies House does: "SURNAME, Title Forename Middle"."""
    given = " ".join(forenames)  # forenames keep their own casing, e.g. "Mary-Jane"
    if title:
        given = f"{title} {given}".strip()
    return f"{surname.upper()}, {given}" if given else surname.upper()


# --------------------------------------------------------------------------- resolution
#
# Individuals: two records can only link when they share month and year of birth.
# Name agreement alone is weak evidence, because common names collide: many
# "SMITH, David" were born in 1975-03. So:
#
#   confidence = name_score * (W_NAME_BASE + W_NAME_RARITY / people_with_name)
#                + nationality + residence (small)
#                + shared low-volume correspondence address, same company, same middle name
#
# where people_with_name estimates how many distinct people in the pool share the
# name (observed birth dates for the name, or surname x forename frequency,
# whichever is larger). A link must also be CORROBORATED by one of: the same
# correspondence address (not a formation-agent address used by many people), the
# same company, a matching middle name, or an exact name that is rare in the pool.
# Uncorroborated pairs are capped below any sensible threshold, so nationality and
# residence can never carry a merge on their own.

W_NAME_BASE = 0.55
W_NAME_RARITY = 0.30
W_NATIONALITY = 0.05
W_RESIDENCE = 0.03
W_ADDRESS = 0.35
W_SAME_COMPANY = 0.35  # director and PSC records of one company are usually one person
W_MIDDLE = 0.10
P_NATIONALITY_MISMATCH = 0.25
UNCORROBORATED_CAP = 0.60
# A name is "rare" when it is seen with one birth date in the pool AND the frequency
# model expects well under one carrier. Small pools make many names look unique, so
# the model check matters: "ROGERS, Jason" is unique in 13k records but is not rare.
RARE_NAME_MAX_EXPECTED = 0.2
ADDRESS_MAX_PEOPLE = 10     # busier addresses (formation agents) do not corroborate
W_CO_OWNER = 0.35           # both companies share a corporate owner or director
CO_OWNER_MAX_COMPANIES = 50  # a corporate officer on more companies is a service provider

# Additive smoothing for name frequencies, so small pools do not call every name rare.
_ALPHA = 20.0
_PRIOR_SURNAME = 1 / 1500
_PRIOR_FORENAME = 1 / 150
_PRIOR_INITIAL = 1 / 15


def _forename_compat(x: str, y: str, initial_score: float) -> float:
    if x == y:
        return 1.0
    if len(x) == 1 or len(y) == 1:
        return initial_score if x[0] == y[0] else 0.0
    if fuzz.ratio(x, y) >= 90:  # typo such as "jon" / "john" is below 90; "katherine"/"katharine"
        return 0.9
    return 0.0


def _surname_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    ratio = fuzz.ratio(a.replace(" ", ""), b.replace(" ", ""))
    return 0.92 if ratio >= 90 else 0.0


def name_compatibility(a: PersonName, b: PersonName) -> tuple[float, list[str]]:
    """0..1 score that two parsed names can belong to one person, with reasons."""
    reasons: list[str] = []
    sur = _surname_sim(a.surname, b.surname)
    a_given, b_given = a.forenames, b.forenames
    if sur == 0.0 and a.first and b.first and a.surname == b.first and b.surname == a.first:
        # "SMITH, John" vs "JOHN, Smith": read b's surname as its first forename.
        sur = 0.95
        b_given = (b.surname,) + b.forenames[1:]
        reasons.append("surname and forename swapped between filings")
    if sur == 0.0:
        return 0.0, []
    if sur < 1.0 and not reasons:
        reasons.append(f"surnames differ slightly ({a.surname} / {b.surname})")
    if not a_given or not b_given:
        reasons.append("one record has no forename")
        return sur * 0.6, reasons

    first = _forename_compat(a_given[0], b_given[0], initial_score=0.8)
    if first == 0.0:
        return 0.0, []
    if first < 1.0:
        reasons.append(f"forename {a_given[0]} ~ {b_given[0]}")

    middle = 1.0
    a_mid, b_mid = a_given[1:2], b_given[1:2]
    if a_mid and b_mid:
        middle = _forename_compat(a_mid[0], b_mid[0], initial_score=0.95)
        if middle == 0.0:
            return 0.0, []
        if middle < 1.0:
            reasons.append(f"middle name {a_mid[0]} ~ {b_mid[0]}")
    elif a_mid or b_mid:
        middle = 0.95
        reasons.append("middle name missing on one record")
    return sur * first * middle, reasons


@dataclass
class _Sig:
    """Records that agree on every field used for matching, at one company and address."""

    name: PersonName
    dob: tuple[int, int] | None
    nationality: str | None
    residence: str | None
    building: str
    company: str
    officer_ids: list[str] = field(default_factory=list)
    co_owners: frozenset[str] = frozenset()  # corporate officers of the same company


class NameStats:
    """How common names are in the pool being resolved.

    Built from the pool by default. Pass your own (for example from national name
    frequencies) to resolve_officers when the pool is too small to estimate from.
    """

    def __init__(self, sigs: list[_Sig]):
        people = {(s.name.surname, s.name.forenames, s.dob) for s in sigs}
        self.n = len({(sur, fn[:1], dob) for sur, fn, dob in people})
        self.surname: Counter[str] = Counter()
        self.first: Counter[str] = Counter()
        self.initial: Counter[str] = Counter()
        self.middle: Counter[str] = Counter()
        self.dobs: dict[tuple, set] = defaultdict(set)
        seen: set[tuple] = set()
        for sur, fn, dob in people:
            first = fn[0] if fn else ""
            if (sur, first, dob) not in seen:
                seen.add((sur, first, dob))
                self.surname[sur] += 1
                if len(first) > 1:
                    self.first[first] += 1
                if first:
                    self.initial[first[0]] += 1
            if first:
                self.dobs[(sur, first)].add(dob)
                self.dobs[(sur, first[0], "initial")].add(dob)
            if len(fn) > 1 and len(fn[1]) > 1:
                self.middle[fn[1]] += 1
                self.dobs[(sur, first, fn[1])].add(dob)

    def _p(self, counter: Counter, key: str, prior: float) -> float:
        return (counter.get(key, 0) + _ALPHA * prior) / (self.n + _ALPHA)

    def people_with_name(self, surname: str, first: str, middle: str | None = None) -> float:
        """Estimated number of distinct people in the pool who carry this name (>= 1)."""
        observed, model = self._observed_and_model(surname, first, middle)
        return max(1.0, float(observed), model)

    def is_rare(self, surname: str, first: str, middle: str | None = None) -> bool:
        observed, model = self._observed_and_model(surname, first, middle)
        return observed <= 1 and model <= RARE_NAME_MAX_EXPECTED

    def _observed_and_model(self, surname: str, first: str, middle: str | None
                            ) -> tuple[int, float]:
        if len(first) == 1:
            p_first = self._p(self.initial, first, _PRIOR_INITIAL)
            observed = len(self.dobs.get((surname, first, "initial"), ()))
        else:
            p_first = self._p(self.first, first, _PRIOR_FORENAME)
            observed = len(self.dobs.get((surname, first), ()))
        model = self.n * self._p(self.surname, surname, _PRIOR_SURNAME) * p_first
        if middle:
            model *= self._p(self.middle, middle, _PRIOR_FORENAME)
            observed = len(self.dobs.get((surname, first, middle), ()))
        return observed, model


def _norm_field(v: str | None) -> str | None:
    if not v:
        return None
    v = v.strip().lower()
    return {"uk": "united kingdom", "great britain": "united kingdom"}.get(v, v)


def _residence_match(a: str | None, b: str | None) -> bool:
    uk = {"united kingdom", "england", "scotland", "wales", "northern ireland"}
    if not a or not b:
        return False
    return a == b or (a in uk and b in uk and "united kingdom" in (a, b))


def _shared_name_parts(a: PersonName, b: PersonName) -> tuple[str, str, str | None]:
    """The name both records certainly share: surname, first forename (or its initial),
    and the middle name only when both spell it out in full and agree."""
    fa, fb = a.first or "", b.first or ""
    first = fa if len(fa) > 1 and len(fb) > 1 else (fa or fb)[:1]
    ma, mb = a.forenames[1:2], b.forenames[1:2]
    middle = ma[0] if ma and mb and ma == mb and len(ma[0]) > 1 else None
    return a.surname, first, middle


def score_individuals(a: _Sig, b: _Sig, stats: NameStats, building_people: Counter
                      ) -> tuple[float, list[str]]:
    if a.dob is None or a.dob != b.dob:
        return 0.0, []
    name_score, name_reasons = name_compatibility(a.name, b.name)
    if name_score == 0.0:
        return 0.0, []
    surname, first, middle = _shared_name_parts(a.name, b.name)
    people = stats.people_with_name(surname, first, middle) if first else 50.0

    reasons = [f"same month and year of birth ({a.dob[1]}-{a.dob[0]:02d})", *name_reasons]
    rare = bool(first) and stats.is_rare(surname, first, middle)
    if rare:
        reasons.append("name is rare")
    elif people >= 1.5:
        reasons.append(f"name is common: about {people:.0f} people in this pool carry it")
    conf = name_score * (W_NAME_BASE + W_NAME_RARITY / people)

    if a.nationality and b.nationality:
        if a.nationality == b.nationality:
            conf += W_NATIONALITY
        else:
            conf -= P_NATIONALITY_MISMATCH
            reasons.append(f"nationality differs ({a.nationality} / {b.nationality})")
    if _residence_match(a.residence, b.residence):
        conf += W_RESIDENCE

    shared_address = (a.building == b.building and not a.building.endswith("|")
                      and building_people[a.building] <= ADDRESS_MAX_PEOPLE)
    same_company = a.company == b.company
    if shared_address:
        conf += W_ADDRESS
        reasons.append("same correspondence address")
    elif a.building == b.building:
        reasons.append("shared address is used by many people, so it is not evidence")
    if same_company:
        conf += W_SAME_COMPANY
        reasons.append("appear on the same company")
    shared_owner = a.company != b.company and bool(a.co_owners & b.co_owners)
    if shared_owner:
        conf += W_CO_OWNER
        reasons.append("their companies share a corporate owner or director")
    if middle:
        conf += W_MIDDLE
        reasons.append(f"same middle name ({middle})")

    rare_exact = name_score == 1.0 and rare
    if not (shared_address or same_company or shared_owner or middle or rare_exact):
        conf = min(conf, UNCORROBORATED_CAP)
        reasons.append("not corroborated: needs a shared address, company, corporate "
                       "owner, middle name or a rare name")
    return max(0.0, min(1.0, conf)), reasons


@dataclass
class Link:
    a: str  # officer_id
    b: str
    confidence: float
    reasons: list[str]


@dataclass
class Resolution:
    entity_of: dict[str, str]             # officer_id -> entity id
    members: dict[str, list[str]]         # entity id -> officer_ids
    confidence: dict[str, float]          # entity id -> weakest link used (1.0 if trivial)
    links: list[Link]                     # accepted links between signatures

    def entity(self, officer_id: str) -> str:
        return self.entity_of[officer_id]


def _forenames_conflict(x: str, y: str) -> bool:
    return _forename_compat(x, y, 0.0) == 0.0


def _regs_conflict(x: str, y: str) -> bool:
    return x != y


class _UnionFind:
    """Union-find that refuses merges whose clusters carry conflicting tags.

    Tags are full first names for individuals (John vs James) and registration
    numbers for corporates, so a weak record in the middle cannot chain two
    clearly different people or companies together.
    """

    def __init__(self, conflict) -> None:
        self.conflict = conflict
        self.parent: dict[int, int] = {}
        self.tags: dict[int, set[str]] = {}
        self.weakest: dict[int, float] = {}

    def add(self, i: int, tags: set[str]) -> None:
        self.parent[i] = i
        self.tags[i] = set(tags)
        self.weakest[i] = 1.0

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int, conf: float) -> bool:
        ri, rj = self.find(i), self.find(j)
        if ri == rj:
            return False
        if any(self.conflict(x, y) for x in self.tags[ri] for y in self.tags[rj]):
            return False
        self.parent[rj] = ri
        self.tags[ri] |= self.tags.pop(rj)
        self.weakest[ri] = min(self.weakest[ri], self.weakest.pop(rj), conf)
        return True


def _co_owners(officers: list[Officer]) -> dict[str, frozenset[str]]:
    """Company -> keys of its corporate directors and PSCs (registration number, else
    cleaned name). Corporate secretaries and keys on many companies are left out:
    those are service providers, not owners."""
    by_company: dict[str, set[str]] = defaultdict(set)
    companies_of: dict[str, set[str]] = defaultdict(set)
    for o in officers:
        if o.officer_kind == OfficerKind.INDIVIDUAL or o.role == OfficerRole.SECRETARY:
            continue
        key = _corp_reg(o.registration_number) or clean_company_name(o.name)
        if key:
            by_company[o.company_number].add(key)
            companies_of[key].add(o.company_number)
    return {c: frozenset(k for k in keys if len(companies_of[k]) <= CO_OWNER_MAX_COMPANIES)
            for c, keys in by_company.items()}


def _signatures(officers: list[Officer], co_owners: dict[str, frozenset[str]]) -> list[_Sig]:
    sigs: dict[tuple, _Sig] = {}
    for o in officers:
        try:
            name = parse_ch_name(o.name)
        except ValueError:
            continue
        dob = (o.dob_month, o.dob_year) if o.dob_month and o.dob_year else None
        nat, res = _norm_field(o.nationality), _norm_field(o.country_of_residence)
        building = normalize_address(o.correspondence_address).building_key
        key = (name.surname, name.forenames, dob, nat, res, building, o.company_number)
        sig = sigs.get(key)
        if sig is None:
            sig = sigs[key] = _Sig(name=name, dob=dob, nationality=nat, residence=res,
                                   building=building, company=o.company_number,
                                   co_owners=co_owners.get(o.company_number, frozenset()))
        sig.officer_ids.append(o.officer_id)
    return list(sigs.values())


def _building_people(sig_list: list[_Sig]) -> Counter:
    people_at: dict[str, set] = defaultdict(set)
    for s in sig_list:
        people_at[s.building].add((s.name.surname, s.name.first, s.dob))
    return Counter({b: len(p) for b, p in people_at.items()})


def individual_pair_scorer(officers: list[Officer]):
    """Signatures of the individual records and a scorer for any pair of them, with
    the same context resolve_officers uses. For audits and hand-labelling samples."""
    individuals = [o for o in officers if o.officer_kind == OfficerKind.INDIVIDUAL]
    others = [o for o in officers if o.officer_kind != OfficerKind.INDIVIDUAL]
    sig_list = _signatures(individuals, _co_owners(others))
    stats, load = NameStats(sig_list), _building_people(sig_list)
    return sig_list, lambda a, b: score_individuals(a, b, stats, load)


def _resolve_individuals(officers: list[Officer], min_conf: float,
                         stats: NameStats | None = None,
                         co_owners: dict[str, frozenset[str]] | None = None):
    sig_list = _signatures(officers, co_owners or {})
    stats = stats or NameStats(sig_list)
    building_people = _building_people(sig_list)

    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(sig_list):
        if s.dob:
            blocks[s.dob].append(i)

    candidates: list[tuple[float, int, int, list[str]]] = []
    for idxs in blocks.values():
        for i, j in combinations(idxs, 2):
            a, b = sig_list[i].name, sig_list[j].name
            if (a.surname[:1] != b.surname[:1] and a.surname != (b.first or "")
                    and b.surname != (a.first or "")):
                continue  # cheap reject: neither a near-match nor a swap
            conf, reasons = score_individuals(sig_list[i], sig_list[j], stats, building_people)
            if conf >= min_conf:
                candidates.append((conf, i, j, reasons))
    tags = [{s.name.first} if s.name.first and len(s.name.first) > 1 else set() for s in sig_list]
    return sig_list, candidates, tags


def _corp_reg(v: str | None) -> str | None:
    if not v:
        return None
    v = re.sub(r"[^A-Z0-9]", "", v.upper())
    return v.lstrip("0") or None


def _resolve_corporates(officers: list[Officer]):
    sigs: dict[tuple, _Sig] = {}
    regs: dict[tuple, str | None] = {}
    for o in officers:
        cname = clean_company_name(o.name)
        reg = _corp_reg(o.registration_number)
        key = (o.officer_kind.value, cname, reg)
        if key not in sigs:
            sigs[key] = _Sig(name=PersonName(surname=cname or o.name.lower()), dob=None,
                             nationality=None, residence=_norm_field(o.place_registered),
                             building="", company="")
            regs[key] = reg
        sigs[key].officer_ids.append(o.officer_id)

    keys = list(sigs)
    sig_list = [sigs[k] for k in keys]
    by_name: dict[str, list[int]] = defaultdict(list)
    by_reg: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        by_name[k[1]].append(i)
        if regs[k]:
            by_reg[regs[k]].append(i)

    seen: set[tuple[int, int]] = set()
    candidates = []
    for group in list(by_reg.values()) + list(by_name.values()):
        for i, j in combinations(group, 2):
            if (i, j) in seen:
                continue
            seen.add((i, j))
            ri, rj = regs[keys[i]], regs[keys[j]]
            if ri and rj and ri != rj:
                continue  # different registration numbers: different entities
            if ri and rj:
                candidates.append((1.0, i, j, [f"same registration number ({ri})"]))
            else:
                candidates.append((0.9, i, j, ["same name after removing legal suffix; "
                                               "registration number missing on one record"]))
    return sig_list, candidates, [{regs[k]} if regs[k] else set() for k in keys]


def resolve_officers(officers: list[Officer], min_confidence: float = 0.85,
                     name_stats: NameStats | None = None) -> Resolution:
    """Group appointment records into people and entities. Deterministic for a given input."""
    individuals = [o for o in officers if o.officer_kind == OfficerKind.INDIVIDUAL]
    others = [o for o in officers if o.officer_kind != OfficerKind.INDIVIDUAL]

    entity_of: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    confidence: dict[str, float] = {}
    links: list[Link] = []

    for prefix, conflict, (sig_list, candidates, tags) in (
        ("ind", _forenames_conflict,
         _resolve_individuals(individuals, min_confidence, name_stats, _co_owners(others))),
        ("org", _regs_conflict, _resolve_corporates(others)),
    ):
        uf = _UnionFind(conflict)
        for i, t in enumerate(tags):
            uf.add(i, t)
        candidates.sort(key=lambda c: (-c[0], min(sig_list[c[1]].officer_ids),
                                       min(sig_list[c[2]].officer_ids)))
        for conf, i, j, reasons in candidates:
            if uf.union(i, j, conf):
                links.append(Link(sig_list[i].officer_ids[0], sig_list[j].officer_ids[0],
                                  round(conf, 3), reasons))
        groups: dict[int, list[str]] = defaultdict(list)
        for i, s in enumerate(sig_list):
            groups[uf.find(i)].extend(s.officer_ids)
        for root, oids in groups.items():
            oids.sort()
            eid = f"{prefix}_{oids[0]}"
            members[eid] = oids
            confidence[eid] = round(uf.weakest[root], 3)
            for oid in oids:
                entity_of[oid] = eid

    return Resolution(entity_of=entity_of, members=members, confidence=confidence, links=links)
