"""Address normalisation and matching.

Two keys per address:

* unit_key:     postcode + full premises and street ("flat 3 12 oak road")
* building_key: the same without flat/suite/unit/office numbers ("12 oak road")

Formation agents host thousands of companies at one building with different
suite numbers, so signals usually compare building keys and treat unit keys as
stronger evidence. Locality, region and country are left out of both keys: they
add spelling noise and the postcode already pins the place.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rapidfuzz import fuzz

from ringdetect.models import Address

POSTCODE_RE = re.compile(r"^([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[A-Z]{2})$")

STREET_ABBREV = {
    "rd": "road", "ave": "avenue", "av": "avenue", "ln": "lane", "dr": "drive", "cl": "close",
    "pl": "place", "ct": "court", "cres": "crescent", "sq": "square", "gdns": "gardens",
    "gr": "grove", "pde": "parade", "tce": "terrace", "blvd": "boulevard", "hse": "house",
    "bldg": "building", "ste": "suite", "apt": "flat", "apartment": "flat", "rm": "room",
    "bus": "business", "ctr": "centre", "center": "centre",
}
UNIT_WORDS = frozenset({"flat", "suite", "unit", "office", "room", "floor", "box", "po"})
COUNTRY_WORDS = frozenset({"england", "uk", "united kingdom", "gb", "great britain",
                           "scotland", "wales", "northern ireland"})
STREET_TYPES = frozenset({"street", "road", "avenue", "lane", "drive", "close", "place", "way",
                          "court", "crescent", "square", "gardens", "grove", "parade",
                          "terrace", "boulevard", "hill", "row", "walk", "mews"})


def normalize_postcode(raw: str | None) -> str | None:
    """'ng178zl' -> 'NG17 8ZL'. Returns None for anything that is not a UK postcode."""
    if not raw:
        return None
    compact = re.sub(r"\s+", "", raw.upper())
    m = POSTCODE_RE.match(compact)
    return f"{m.group(1)} {m.group(2)}" if m else None


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[.'’`]", "", text)
    text = text.replace("&", " and ")
    return re.sub(r"[^\w]+", " ", text).strip()


def _expand(tokens: list[str]) -> list[str]:
    out = []
    for i, t in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if t == "st":
            # "st johns road" -> saint; "oak st" -> street
            out.append("saint" if nxt and nxt.isalpha() and nxt not in STREET_TYPES else "street")
        else:
            out.append(STREET_ABBREV.get(t, t))
    return out


@dataclass(frozen=True)
class NormalizedAddress:
    postcode: str | None
    unit: str | None              # "flat 3", "suite 20" or None
    building_tokens: tuple[str, ...]
    locality: str | None

    @property
    def area(self) -> str:
        return self.postcode or (self.locality or "?")

    @property
    def building_key(self) -> str:
        return f"{self.area}|{' '.join(self.building_tokens)}"

    @property
    def unit_key(self) -> str:
        return f"{self.building_key}|{self.unit or ''}"

    @property
    def numbers(self) -> frozenset[str]:
        return frozenset(t for t in self.building_tokens if any(c.isdigit() for c in t))

    def display(self) -> str:
        parts = [self.unit.title() if self.unit else None,
                 " ".join(self.building_tokens).title() or None, self.postcode]
        return ", ".join(p for p in parts if p)


def normalize_address(a: Address) -> NormalizedAddress:
    parts = [a.premises, a.address_line_1, a.address_line_2]
    tokens = _expand(_fold(" ".join(p for p in parts if p)).split())

    units: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in UNIT_WORDS and i + 1 < len(tokens) and any(c.isdigit() for c in tokens[i + 1]):
            units.append(f"{t} {tokens[i + 1]}")
            i += 2
            continue
        rest.append(t)
        i += 1

    rest = [t for t in rest if t not in COUNTRY_WORDS]
    locality = _fold(a.locality) if a.locality else None
    if locality and rest[-len(locality.split()):] == locality.split():  # locality typed in line 1
        rest = rest[: -len(locality.split())]
    return NormalizedAddress(
        postcode=normalize_postcode(a.postal_code),
        unit=" ".join(units) or None,
        building_tokens=tuple(rest),
        locality=locality,
    )


def address_similarity(a: NormalizedAddress, b: NormalizedAddress) -> float:
    """0..1 similarity of buildings. Postcode and house numbers must agree exactly."""
    if a.area != b.area or a.numbers != b.numbers:
        return 0.0
    return fuzz.token_sort_ratio(" ".join(a.building_tokens), " ".join(b.building_tokens)) / 100


def group_addresses(addresses: list[NormalizedAddress], min_similarity: float = 0.92
                    ) -> list[str]:
    """Assign each address a building group id; fuzzy matching within a postcode only.

    Returns one group id per input, in input order. The id is the building_key of
    the group's first member, so it is readable and stable for a given input order.
    """
    by_key: dict[str, str] = {}
    reps_by_area: dict[str, list[NormalizedAddress]] = {}
    out: list[str] = []
    for addr in addresses:
        key = addr.building_key
        if key not in by_key:
            match = None
            for rep in reps_by_area.get(addr.area, []):
                if address_similarity(addr, rep) >= min_similarity:
                    match = by_key[rep.building_key]
                    break
            by_key[key] = match or key
            if match is None:
                reps_by_area.setdefault(addr.area, []).append(addr)
        out.append(by_key[key])
    return out
