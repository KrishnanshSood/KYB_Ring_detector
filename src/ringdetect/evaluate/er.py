"""Entity-resolution quality against synthetic ground truth.

Pairwise precision and recall over officer records: a pair is "linked" when two
records resolve to one entity. Counted from a contingency table, so groups of
thousands of records (formation-agent secretaries) cost nothing extra.

These numbers are partly circular: the generator and the resolver share
assumptions about what name variation looks like. They are a regression check,
not a headline. Milestone 6 reports precision on hand-labelled real pairs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ringdetect.models import Dataset, OfficerKind
from ringdetect.normalize.people import Resolution
from ringdetect.synth.labels import Labels


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


@dataclass
class PairScores:
    true_pairs: int
    predicted_pairs: int
    correct_pairs: int

    @property
    def precision(self) -> float:
        return self.correct_pairs / self.predicted_pairs if self.predicted_pairs else 1.0

    @property
    def recall(self) -> float:
        return self.correct_pairs / self.true_pairs if self.true_pairs else 1.0


def pair_scores(records: list[tuple[str, str, str]], cross_company_only: bool) -> PairScores:
    """records: (true entity, predicted entity, company_number) per officer record."""
    def count(keys: Counter, by_company: Counter) -> int:
        total = sum(_pairs(n) for n in keys.values())
        if cross_company_only:
            total -= sum(_pairs(n) for n in by_company.values())
        return total

    true_ = count(Counter(t for t, _, _ in records), Counter((t, c) for t, _, c in records))
    pred = count(Counter(p for _, p, _ in records), Counter((p, c) for _, p, c in records))
    both = count(Counter((t, p) for t, p, _ in records),
                 Counter((t, p, c) for t, p, c in records))
    return PairScores(true_, pred, both)


@dataclass
class ERReport:
    scores: dict[str, PairScores]          # e.g. "individual / all pairs"
    namesake_pairs: int
    namesakes_merged: int
    true_entities: int
    predicted_entities: int


def evaluate_resolution(ds: Dataset, labels: Labels, res: Resolution) -> ERReport:
    kinds = {"individual": [OfficerKind.INDIVIDUAL],
             "corporate": [OfficerKind.CORPORATE, OfficerKind.LEGAL_PERSON]}
    scores = {}
    for name, ks in kinds.items():
        recs = [(labels.officer_entity[o.officer_id], res.entity_of[o.officer_id],
                 o.company_number) for o in ds.officers if o.officer_kind in ks]
        scores[f"{name} / all pairs"] = pair_scores(recs, cross_company_only=False)
        scores[f"{name} / cross-company pairs"] = pair_scores(recs, cross_company_only=True)

    predicted_of_entity: dict[str, set[str]] = {}
    for o in ds.officers:
        predicted_of_entity.setdefault(labels.officer_entity[o.officer_id], set()).add(
            res.entity_of[o.officer_id])
    merged = sum(1 for a, b in labels.namesake_pairs
                 if predicted_of_entity.get(a, set()) & predicted_of_entity.get(b, set()))
    used = [p for p in labels.namesake_pairs
            if p[0] in predicted_of_entity and p[1] in predicted_of_entity]
    return ERReport(
        scores=scores,
        namesake_pairs=len(used),
        namesakes_merged=merged,
        true_entities=len(set(labels.officer_entity.values())),
        predicted_entities=len(res.members),
    )
