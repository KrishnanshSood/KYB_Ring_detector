"""Summary statistics for a generated pool (uses labels, so synth-side only)."""

from __future__ import annotations

from collections import Counter

from ringdetect.models import Dataset, OfficerKind, OfficerRole
from ringdetect.synth.labels import Labels


def summarize(ds: Dataset, labels: Labels) -> dict:
    ring_of = labels.company_ring()
    n_ring = len(ring_of)
    per_day = Counter(c.incorporation_date for c in ds.companies)
    addr_counts = Counter(c.registered_office_address.one_line().lower() for c in ds.companies)
    top15 = sum(n for _, n in addr_counts.most_common(15))

    entity_companies: dict[str, set[str]] = {}
    for o in ds.officers:
        if o.role == OfficerRole.DIRECTOR and o.officer_kind == OfficerKind.INDIVIDUAL:
            eid = labels.officer_entity[o.officer_id]
            entity_companies.setdefault(eid, set()).add(o.company_number)
    multi = [e for e, cs in entity_companies.items() if len(cs) > 1]
    multi_benign = [e for e in multi if not any(cn in ring_of for cn in entity_companies[e])]

    sizes = [len(r.company_numbers) for r in labels.rings]
    feature_counts = Counter(f for r in labels.rings for f in r.features)
    by_diff = Counter(r.difficulty for r in labels.rings)
    ring_examples = {}
    for r in labels.rings:
        if r.difficulty not in ring_examples:
            names = {c.company_number: c.name for c in ds.companies}
            ring_examples[r.difficulty] = (r.ring_id, r.features,
                                           [names[cn] for cn in r.company_numbers[:4]])
    return {
        "companies": len(ds.companies),
        "benign_companies": len(ds.companies) - n_ring,
        "ring_companies": n_ring,
        "date_range": (min(per_day), max(per_day)),
        "per_day_mean": len(ds.companies) / len(per_day),
        "per_day_max": max(per_day.values()),
        "officer_records": len(ds.officers),
        "by_role": dict(Counter(o.role.value for o in ds.officers)),
        "by_kind": dict(Counter(o.officer_kind.value for o in ds.officers)),
        "resigned": sum(o.resigned_on is not None for o in ds.officers),
        "distinct_entities": len(set(labels.officer_entity.values())),
        "individual_directors": len(entity_companies),
        "multi_company_directors": len(multi),
        "multi_company_directors_benign": len(multi_benign),
        "distinct_addresses_raw": len(addr_counts),
        "top15_address_share": top15 / len(ds.companies),
        "rings": len(labels.rings),
        "rings_by_difficulty": dict(by_diff),
        "ring_size": (min(sizes), sum(sizes) / len(sizes), max(sizes)) if sizes else None,
        "feature_counts": dict(feature_counts),
        "benign_groups": len(labels.benign_groups),
        "benign_group_companies": sum(len(g) for g in labels.benign_groups),
        "ring_examples": ring_examples,
    }
