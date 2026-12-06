"""Redaction for anything written from real data that may leave the machine.

- People and companies become stable salted hashes ("person_3f9a", "company_81c2").
  The salt is generated once and kept in data/processed/real/.redaction_salt
  (gitignored), so the same name always maps to the same token and nobody without
  the salt can reverse a token by hashing candidate names.
- No addresses at all: only the postcode district ("SK1"), which covers thousands
  of addresses. Correspondence addresses can be residential.
- Real-data wording: "cluster for review", never a judgement.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from pathlib import Path

from ringdetect.explain.evidence import SIGNAL_LABELS
from ringdetect.features.graph import PoolContext
from ringdetect.models import Cluster, OfficerKind


class Redactor:
    def __init__(self, salt_file: Path):
        salt_file.parent.mkdir(parents=True, exist_ok=True)
        if not salt_file.exists():
            salt_file.write_text(secrets.token_hex(16), encoding="utf-8")
        self.salt = salt_file.read_text(encoding="utf-8").strip()

    def token(self, kind: str, value: str) -> str:
        digest = hashlib.sha256(f"{self.salt}|{kind}|{value.strip().upper()}".encode())
        return f"{kind}_{digest.hexdigest()[:4]}"


def postcode_district(postcode: str | None) -> str:
    if not postcode:
        return "unknown"
    return postcode.strip().upper().split()[0] if " " in postcode.strip() else \
        postcode.strip().upper()[:-3] or "unknown"


def redacted_cluster_markdown(c: Cluster, ctx: PoolContext, r: Redactor) -> str:
    """A cluster with every name replaced and no address detail."""
    names: dict[str, str] = {}
    for cn in c.company_numbers:
        names[ctx.companies[cn].name] = r.token("company", ctx.companies[cn].name)
        for eid in ctx.company_entities(cn, link_only=False):
            e = ctx.entities[eid]
            kind = "person" if e.kind == OfficerKind.INDIVIDUAL else "company"
            for spelling in e.names:
                names[spelling] = r.token(kind, e.display_name)

    def scrub(text: str) -> str:
        for raw in sorted(names, key=len, reverse=True):
            text = re.sub(re.escape(raw), names[raw], text, flags=re.IGNORECASE)
        text = re.sub(r"share registered office .*?(?=( \(| ;|;|$))",
                      "share a registered office", text)
        text = re.sub(r"correspondence address .*$", "correspondence address", text)
        text = re.sub(r"\b(19|20)\d{2}-\d{2}\b(?!-\d)", "[birth month withheld]", text)
        text = re.sub(r"no\. [A-Z0-9]+", "no. [withheld]", text)
        return text

    lines = [f"**Cluster for review**: {c.size} companies, score {c.score:.2f}", ""]
    for e in c.evidence:
        if e.score <= 0:
            continue
        lines.append(f"- {SIGNAL_LABELS[e.signal]} ({e.contribution:+.2f}): "
                     + " / ".join(scrub(m) for m in e.messages))
    districts = sorted({postcode_district(ctx.companies[cn].registered_office_address
                                          .postal_code) for cn in c.company_numbers})
    tokens = ", ".join(names[ctx.companies[cn].name] for cn in c.company_numbers)
    lines += ["", f"Companies: {tokens}; registered in postcode district(s) "
                  f"{', '.join(districts)}."]
    return "\n".join(lines)
