"""Cluster-level and company-level precision, recall and F1 against planted rings.

A flagged cluster FINDS a ring when at least half of the cluster belongs to that
ring and it covers at least half of the ring. Each ring is found at most once;
further clusters matching an already-found ring count as false positives of type
"duplicate". A cluster that lies mostly inside one ring but covers less than half
of it is a "ring_fragment" (a long ring split in pieces). Other false positives
are typed "benign_group" (mostly members of a planted legitimate corporate group)
or "other".
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

from ringdetect.models import Cluster
from ringdetect.synth.labels import Labels

MATCH_MIN = 0.5
FP_KINDS = ("benign_group", "ring_fragment", "duplicate", "other")


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


@dataclass
class ClusterOutcome:
    cluster_id: str
    score: float
    size: int
    ring_id: str | None     # ring it found, if any
    kind: str               # "ring", "duplicate", "ring_fragment", "benign_group", "other"


@dataclass
class Metrics:
    threshold: float
    flagged: int
    true_positives: int
    rings: int
    precision: float
    recall: float
    f1: float
    recall_by_difficulty: dict[str, list[int]] = field(default_factory=dict)  # [found, total]
    false_positives: dict[str, int] = field(default_factory=dict)
    company_precision: float = 0.0
    company_recall: float = 0.0
    company_f1: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def classify(clusters: list[Cluster], labels: Labels, threshold: float) -> list[ClusterOutcome]:
    rings = {r.ring_id: set(r.company_numbers) for r in labels.rings}
    group_of = {cn: i for i, g in enumerate(labels.benign_groups) for cn in g}
    found: set[str] = set()
    out = []
    for c in sorted(clusters, key=lambda c: (-c.score, c.cluster_id)):
        if c.score < threshold:
            continue
        members = set(c.company_numbers)
        best, best_overlap = None, 0
        for rid, ring in rings.items():
            overlap = len(members & ring)
            if overlap > best_overlap:
                best, best_overlap = rid, overlap
        is_match = (best is not None and best_overlap >= MATCH_MIN * len(members)
                    and best_overlap >= MATCH_MIN * len(rings[best]))
        if is_match and best not in found:
            found.add(best)
            kind, ring_id = "ring", best
        elif is_match:
            kind, ring_id = "duplicate", None
        elif best is not None and best_overlap >= MATCH_MIN * len(members):
            kind, ring_id = "ring_fragment", None
        elif Counter(group_of.get(cn) for cn in members).most_common(1)[0][0] is not None \
                and sum(cn in group_of for cn in members) >= MATCH_MIN * len(members):
            kind, ring_id = "benign_group", None
        else:
            kind, ring_id = "other", None
        out.append(ClusterOutcome(c.cluster_id, c.score, c.size, ring_id, kind))
    return out


def evaluate(clusters: list[Cluster], labels: Labels, threshold: float) -> Metrics:
    outcomes = classify(clusters, labels, threshold)
    tp = sum(o.kind == "ring" for o in outcomes)
    flagged = len(outcomes)
    precision = tp / flagged if flagged else 1.0
    recall = tp / len(labels.rings) if labels.rings else 1.0

    found = {o.ring_id for o in outcomes if o.ring_id}
    by_diff: dict[str, list[int]] = {}
    for r in labels.rings:
        cell = by_diff.setdefault(r.difficulty, [0, 0])
        cell[0] += r.ring_id in found
        cell[1] += 1
    fps = Counter(o.kind for o in outcomes if o.kind != "ring")

    predicted = {cn for c in clusters if c.score >= threshold for cn in c.company_numbers}
    truth = set(labels.company_ring())
    cp = len(predicted & truth) / len(predicted) if predicted else 1.0
    cr = len(predicted & truth) / len(truth) if truth else 1.0
    return Metrics(threshold=threshold, flagged=flagged, true_positives=tp,
                   rings=len(labels.rings), precision=precision, recall=recall,
                   f1=_f1(precision, recall), recall_by_difficulty=by_diff,
                   false_positives={k: fps.get(k, 0) for k in FP_KINDS},
                   company_precision=cp, company_recall=cr, company_f1=_f1(cp, cr))


def pr_curve(clusters: list[Cluster], labels: Labels, thresholds: list[float]) -> list[dict]:
    return [{"threshold": t, "precision": m.precision, "recall": m.recall, "f1": m.f1,
             "flagged": m.flagged, "true_positives": m.true_positives, "rings": m.rings}
            for t in thresholds for m in [evaluate(clusters, labels, t)]]


def combine(per_seed: list[Metrics]) -> Metrics:
    """Pool several seeds (micro-average: sum counts, then divide)."""
    flagged = sum(m.flagged for m in per_seed)
    tp = sum(m.true_positives for m in per_seed)
    rings = sum(m.rings for m in per_seed)
    p = tp / flagged if flagged else 1.0
    r = tp / rings if rings else 1.0
    by_diff: dict[str, list[int]] = {}
    for m in per_seed:
        for d, (f, t) in m.recall_by_difficulty.items():
            cell = by_diff.setdefault(d, [0, 0])
            cell[0] += f
            cell[1] += t
    fps = Counter()
    for m in per_seed:
        fps.update(m.false_positives)
    n = len(per_seed)
    cp = sum(m.company_precision for m in per_seed) / n
    cr = sum(m.company_recall for m in per_seed) / n
    return Metrics(threshold=per_seed[0].threshold, flagged=flagged, true_positives=tp,
                   rings=rings, precision=p, recall=r, f1=_f1(p, r),
                   recall_by_difficulty=by_diff, false_positives=dict(fps),
                   company_precision=cp, company_recall=cr, company_f1=_f1(cp, cr))
