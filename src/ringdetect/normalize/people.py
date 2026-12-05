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
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations

from pydantic import BaseModel, ConfigDict
from rapidfuzz import fuzz

from ringdetect.models import Officer, OfficerKind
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

# Confidence model for two individual records with the same month and year of birth.
# Name compatibility scales the base; the other fields corroborate or contradict.
W_NAME = 0.70
W_NATIONALITY = 0.12
W_RESIDENCE = 0.08
W_ADDRESS = 0.10
W_SAME_COMPANY = 0.10  # director and PSC records of one company are usually one person
P_NATIONALITY_MISMATCH = 0.25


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
    """Identical-looking individual records collapsed into one signature."""

    name: PersonName
    dob: tuple[int, int] | None
    nationality: str | None
    residence: str | None
    officer_ids: list[str] = field(default_factory=list)
    buildings: set[str] = field(default_factory=set)
    companies: set[str] = field(default_factory=set)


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


def score_individuals(a: _Sig, b: _Sig) -> tuple[float, list[str]]:
    if a.dob != b.dob or a.dob is None:
        return 0.0, []
    name_score, reasons = name_compatibility(a.name, b.name)
    if name_score == 0.0:
        return 0.0, []
    reasons = [f"same month and year of birth ({a.dob[1]}-{a.dob[0]:02d})"] + reasons
    conf = W_NAME * name_score
    if a.nationality and b.nationality:
        if a.nationality == b.nationality:
            conf += W_NATIONALITY
            reasons.append(f"same nationality ({a.nationality})")
        else:
            conf -= P_NATIONALITY_MISMATCH
            reasons.append(f"nationality differs ({a.nationality} / {b.nationality})")
    if _residence_match(a.residence, b.residence):
        conf += W_RESIDENCE
    if a.buildings & b.buildings:
        conf += W_ADDRESS
        reasons.append("same correspondence address")
    if a.companies & b.companies:
        conf += W_SAME_COMPANY
        reasons.append("appear on the same company")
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


def _resolve_individuals(officers: list[Officer], min_conf: float):
    sigs: dict[tuple, _Sig] = {}
    for o in officers:
        try:
            name = parse_ch_name(o.name)
        except ValueError:
            continue
        dob = (o.dob_month, o.dob_year) if o.dob_month and o.dob_year else None
        nat, res = _norm_field(o.nationality), _norm_field(o.country_of_residence)
        key = (name.surname, name.forenames, dob, nat, res)
        sig = sigs.get(key)
        if sig is None:
            sig = sigs[key] = _Sig(name=name, dob=dob, nationality=nat, residence=res)
        sig.officer_ids.append(o.officer_id)
        sig.buildings.add(normalize_address(o.correspondence_address).building_key)
        sig.companies.add(o.company_number)

    sig_list = list(sigs.values())
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(sig_list):
        if s.dob:
            blocks[s.dob].append(i)

    candidates: list[tuple[float, int, int, list[str]]] = []
    for idxs in blocks.values():
        for i, j in combinations(idxs, 2):
            conf, reasons = score_individuals(sig_list[i], sig_list[j])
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
                             nationality=None, residence=_norm_field(o.place_registered))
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


def resolve_officers(officers: list[Officer], min_confidence: float = 0.85) -> Resolution:
    """Group appointment records into people and entities. Deterministic for a given input."""
    individuals = [o for o in officers if o.officer_kind == OfficerKind.INDIVIDUAL]
    others = [o for o in officers if o.officer_kind != OfficerKind.INDIVIDUAL]

    entity_of: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    confidence: dict[str, float] = {}
    links: list[Link] = []

    for prefix, conflict, (sig_list, candidates, tags) in (
        ("ind", _forenames_conflict, _resolve_individuals(individuals, min_confidence)),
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
