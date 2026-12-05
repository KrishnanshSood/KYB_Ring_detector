"""Officer names and entity resolution.

Companies House returns individual officer names as "SURNAME, Forename Middle",
with the surname in capitals, for example "SMITH, John Paul" or "O'BRIEN, Mary-Jane".
This module is the single source of truth for that format: the synthetic generator
formats names with format_ch_name and the detector parses them with parse_ch_name.

Entity resolution (linking records that belong to one person) lands in milestone 3.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, ConfigDict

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
