"""Company name cleaning, legal suffix stripping, name templates and theme hits.

    clean_company_name("THE ACME (UK) L.T.D.")  -> "acme"
    name_template("EIFFEL HOLDINGS LTD")        -> "<x> holdings"
    theme_hits("NOTRE DAME TRADING LTD", idx)   -> [("landmarks", "notre dame")]

The generic-word list below is ordinary English business vocabulary. It is
written independently of the synthetic generator's word lists.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml

# Multi-word legal forms first so they are stripped as a unit.
_LEGAL_PHRASES = [
    "public limited company", "limited liability partnership", "community interest company",
    "limited partnership", "company limited by guarantee", "private limited company",
    "limited company",
]
_LEGAL_TOKENS = frozenset({
    "limited", "ltd", "plc", "llp", "lp", "cic", "inc", "incorporated", "llc", "corp",
    "corporation", "gmbh", "bv", "sa", "sarl", "srl", "ag", "pte", "pty",
})
# Tokens that say where, not who: dropped from the end of a name with the legal form.
_TRAILING_NOISE = frozenset({"uk", "gb", "co", "company"})

GENERIC_TOKENS = frozenset({
    # structure words
    "holdings", "holding", "group", "ventures", "trading", "traders", "solutions", "services",
    "enterprises", "enterprise", "capital", "investments", "investment", "global",
    "international", "partners", "partnership", "associates", "management", "consulting",
    "consultancy", "consultants", "industries", "systems", "network", "agency", "resources",
    "development", "developments", "properties", "property", "estates", "homes", "finance",
    "financial", "imports", "exports", "logistics", "supplies", "supply", "distribution",
    "projects", "worldwide", "uk", "europe", "media", "digital", "tech",
    "technologies", "technology", "software", "labs", "studio", "studios", "trust", "fund",
    # common trades
    "plumbing", "electrical", "electricals", "builders", "building", "construction", "roofing",
    "cleaning", "transport", "catering", "design", "lettings", "care", "healthcare", "beauty",
    "fitness", "motors", "accountancy", "accountants", "recruitment", "marketing", "foods",
    "food", "kitchens", "landscaping", "security", "training", "photography", "dental",
    "pharmacy", "taxis", "barbers", "engineering", "architects", "events", "travel", "retail",
    "wholesale", "auto", "autos", "garage", "restaurant", "cafe", "bakery", "fashion",
})


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("&", " and ").replace("+", " and ")
    text = re.sub(r"[.'’`]", "", text)        # L.T.D. -> ltd, O'NEILL -> oneill
    text = re.sub(r"[^\w]+", " ", text)            # other punctuation, brackets -> space
    return re.sub(r"\s+", " ", text).strip()


def clean_company_name(name: str) -> str:
    """Lowercase, accent-free name with legal form and trailing noise removed."""
    text = _fold(name)
    for phrase in _LEGAL_PHRASES:
        text = re.sub(rf"\b{phrase}\b", " ", text)
    tokens = text.split()
    if tokens and tokens[0] == "the" and len(tokens) > 1:
        tokens = tokens[1:]
    while len(tokens) > 1 and (tokens[-1] in _LEGAL_TOKENS or tokens[-1] in _TRAILING_NOISE
                               or tokens[-1] == "and"):
        tokens.pop()
    return " ".join(tokens)


def name_tokens(name: str) -> list[str]:
    return clean_company_name(name).split()


def name_template(name: str) -> str | None:
    """Replace distinctive tokens with <x>, keep generic ones.

    Returns None when the name has no generic token or no distinctive one,
    because then there is no template to share ("BRIGHT OAK LTD" -> None).
    """
    tokens = name_tokens(name)
    out: list[str] = []
    for t in tokens:
        if t in GENERIC_TOKENS:
            out.append(t)
        elif not out or out[-1] != "<x>":
            out.append("<x>")
    if "<x>" not in out or all(t == "<x>" for t in out):
        return None
    return " ".join(out)


# --------------------------------------------------------------------------- themes


def load_lexicon(path: Path | str) -> dict[str, list[str]]:
    """Theme lexicon from YAML, words uppercased (the form company names use)."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return {theme: [w.upper() for w in words] for theme, words in data["themes"].items()}


ThemeIndex = dict[tuple[str, ...], str]


def build_theme_index(lexicon: dict[str, list[str]]) -> ThemeIndex:
    """Map each lexicon entry, as a token tuple, to its theme."""
    index: ThemeIndex = {}
    for theme, words in lexicon.items():
        for w in words:
            key = tuple(_fold(w).split())
            if key:
                index[key] = theme
    return index


def theme_hits(name: str, index: ThemeIndex) -> list[tuple[str, str]]:
    """(theme, matched word) pairs found in the cleaned name, longest match first."""
    tokens = name_tokens(name)
    max_n = max((len(k) for k in index), default=1)
    hits: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        for n in range(min(max_n, len(tokens) - i), 0, -1):
            key = tuple(tokens[i:i + n])
            if key in index:
                hits.append((index[key], " ".join(key)))
                i += n
                break
        else:
            i += 1
    return hits
