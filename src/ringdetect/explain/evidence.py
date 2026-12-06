"""Human-readable reasons per cluster, for JSON and markdown output.

Real-data output says "cluster for review", never "fraud". Redaction of person
names and residential addresses for committed real-data reports is applied by
report/redact.py (milestone 7); synthetic output shows everything.
"""

from __future__ import annotations

from ringdetect.features.graph import PoolContext
from ringdetect.models import Cluster

SIGNAL_LABELS = {
    "incorporation_burst": "Incorporation burst",
    "shared_officers": "Shared officers",
    "name_theme": "Name theme or template",
    "birth_pattern": "Patterned birth data",
    "shared_address": "Shared address",
    "sic_homogeneity": "Identical SIC codes",
    "legitimate_group": "Looks like a legitimate group (lowers score)",
}


def cluster_record(c: Cluster, ctx: PoolContext, *, real: bool) -> dict:
    return {
        "cluster_id": c.cluster_id,
        "label": "cluster for review" if real else ("flagged" if c.flagged else "not flagged"),
        "score": c.score,
        "flagged": c.flagged,
        "size": c.size,
        "sources": c.sources,
        "signals_fired": c.signals_fired,
        "evidence": [e.model_dump() for e in c.evidence if e.score > 0],
        "trimmed": [{"company_number": cn, "name": ctx.companies[cn].name}
                    for cn in c.trimmed],
        "companies": [
            {
                "company_number": cn,
                "name": ctx.companies[cn].name,
                "incorporation_date": str(ctx.companies[cn].incorporation_date),
                "sic_codes": ctx.companies[cn].sic_codes,
                "registered_office": ctx.address_of[cn].display(),
            }
            for cn in c.company_numbers
        ],
    }


def cluster_markdown(c: Cluster, ctx: PoolContext, *, real: bool, max_rows: int = 12) -> str:
    label = "Cluster for review" if real else "Flagged cluster"
    lines = [f"## {c.cluster_id}: {c.size} companies, score {c.score:.2f}", "",
             f"{label}. Signals: "
             + ", ".join(f"{SIGNAL_LABELS[e.signal]} ({e.contribution:+.2f})"
                         for e in c.evidence if e.contribution != 0) + ".", ""]
    for e in c.evidence:
        if e.score <= 0:
            continue
        lines.append(f"**{SIGNAL_LABELS[e.signal]}** (score {e.score:.2f} x weight "
                     f"{e.weight:g} = {e.contribution:.2f})")
        lines += [f"- {m}" for m in e.messages]
        lines.append("")
    if c.trimmed:
        names = "; ".join(f"{cn} {ctx.companies[cn].name}" for cn in c.trimmed[:8])
        more = f"; and {len(c.trimmed) - 8} more" if len(c.trimmed) > 8 else ""
        lines += [f"**Trimmed** ({len(c.trimmed)} companies found with this group but "
                  f"involved in none of the signals above, removed before scoring): "
                  f"{names}{more}", ""]
    lines += ["| Company | Name | Incorporated | Registered office |", "|---|---|---|---|"]
    for cn in c.company_numbers[:max_rows]:
        co = ctx.companies[cn]
        lines.append(f"| {cn} | {co.name} | {co.incorporation_date} | "
                     f"{ctx.address_of[cn].display()} |")
    if c.size > max_rows:
        lines.append(f"| ... | {c.size - max_rows} more | | |")
    return "\n".join(lines)
