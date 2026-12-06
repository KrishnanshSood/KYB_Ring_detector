"""Hand-labelled entity resolution on real data: sample pairs, then score the labels.

The synthetic resolution score is partly circular (generator and resolver share
assumptions), so the number reported for resolution comes from real Companies
House records labelled by a person.

Sampling, three strata of cross-company pairs of individual records:
- confident merge: the resolver joined them and scores the pair at least 0.95
- borderline merge: joined, scored below 0.95 (or joined only through others)
- near miss: not joined, but close: a pair score of at least 0.3, or the same
  surname and first forename with birth dates up to 12 months apart (a typo in
  the month or year would hide a real match from the resolver's birth-date
  blocking), or the same surname and birth month with a different forename.

The labelling file is blind: it shows the two records only. The model's decision,
score and stratum go in a separate key file read only by `score_labels`.
Estimates are weighted by stratum size, and recall is measured only over pairs
in these strata: true matches the sampler never proposes are not counted.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from ringdetect.models import Dataset, Officer
from ringdetect.normalize.people import individual_pair_scorer, resolve_officers

STRATA = ("confident_merge", "borderline_merge", "near_miss")
CONFIDENT = 0.95
LABEL_COLUMN = "same_person (y/n)"


@dataclass
class Pair:
    a: Officer
    b: Officer
    stratum: str
    score: float
    merged: bool
    reasons: list[str]


def _months(dob: tuple[int, int] | None) -> int | None:
    return dob[1] * 12 + dob[0] - 1 if dob else None


def candidate_pairs(ds: Dataset, min_confidence: float) -> dict[str, list[Pair]]:
    sigs, score = individual_pair_scorer(ds.officers)
    res = resolve_officers(ds.officers, min_confidence)
    record = {o.officer_id: o for o in ds.officers}

    seen: set[tuple[int, int]] = set()
    by_surname: dict[str, list[int]] = defaultdict(list)
    by_dob: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(sigs):
        by_surname[s.name.surname].append(i)
        if s.dob:
            by_dob[s.dob].append(i)
    out: dict[str, list[Pair]] = {k: [] for k in STRATA}
    for block in list(by_surname.values()) + list(by_dob.values()):
        for i, j in combinations(block, 2):
            if (i, j) in seen:
                continue
            seen.add((i, j))
            a, b = sigs[i], sigs[j]
            if a.company == b.company:
                continue
            merged = res.entity_of[a.officer_ids[0]] == res.entity_of[b.officer_ids[0]]
            conf, reasons = score(a, b)
            if merged:
                stratum = "confident_merge" if conf >= CONFIDENT else "borderline_merge"
            else:
                same_name = (a.name.surname == b.name.surname and a.name.first
                             and a.name.first == b.name.first)
                ma, mb = _months(a.dob), _months(b.dob)
                dob_close = ma is not None and mb is not None and abs(ma - mb) <= 12
                family = (a.name.surname == b.name.surname and a.dob == b.dob
                          and a.name.first != b.name.first)
                if not (conf >= 0.3 or (same_name and dob_close) or family):
                    continue
                stratum = "near_miss"
            out[stratum].append(Pair(record[a.officer_ids[0]], record[b.officer_ids[0]],
                                     stratum, round(conf, 3), merged, reasons))
    return out


def _allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """About a third each; a short stratum gives its share to the others."""
    want = {"borderline_merge": n * 3 // 10, "near_miss": n * 35 // 100}
    take = {k: min(sizes[k], want[k]) for k in want}
    take["confident_merge"] = min(sizes["confident_merge"], n - sum(take.values()))
    for k in ("near_miss", "borderline_merge"):
        take[k] = min(sizes[k], take[k] + n - sum(take.values()))
    return take


def _record_cols(prefix: str, o: Officer, company_names: dict[str, str]) -> dict:
    dob = f"{o.dob_year}-{o.dob_month:02d}" if o.dob_year and o.dob_month else ""
    return {
        f"{prefix}_name": o.name,
        f"{prefix}_born": dob,
        f"{prefix}_nationality": o.nationality or "",
        f"{prefix}_residence": o.country_of_residence or "",
        f"{prefix}_correspondence_address": o.correspondence_address.one_line(),
        f"{prefix}_role": o.role.value,
        f"{prefix}_appointed": str(o.appointed_on or ""),
        f"{prefix}_company": f"{o.company_number} {company_names.get(o.company_number, '')}",
        f"{prefix}_ch_officer_id": o.source_officer_id or "",
    }


def write_sample(ds: Dataset, min_confidence: float, out_dir: Path, n: int = 100,
                 seed: int = 0) -> dict:
    pools = candidate_pairs(ds, min_confidence)
    sizes = {k: len(v) for k, v in pools.items()}
    take = _allocate(sizes, n)
    rng = random.Random(seed)
    chosen = [p for k in STRATA for p in rng.sample(pools[k], take[k])]
    rng.shuffle(chosen)  # mix strata so their order gives nothing away

    names = {c.company_number: c.name for c in ds.companies}
    out_dir.mkdir(parents=True, exist_ok=True)
    label_rows, key_rows = [], []
    for i, p in enumerate(chosen, 1):
        pid = f"P{i:03d}"
        label_rows.append({"pair_id": pid, **_record_cols("a", p.a, names),
                           **_record_cols("b", p.b, names), LABEL_COLUMN: "", "notes": ""})
        key_rows.append({"pair_id": pid, "stratum": p.stratum, "model_merged": int(p.merged),
                         "pair_score": p.score, "reasons": "; ".join(p.reasons),
                         "a_officer_id": p.a.officer_id, "b_officer_id": p.b.officer_id})
    for name, rows in (("pairs_to_label.csv", label_rows), ("pairs_key.csv", key_rows)):
        with open(out_dir / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    meta = {"stratum_sizes": sizes, "sampled": take, "seed": seed,
            "companies": len(ds.companies), "min_confidence": min_confidence}
    (out_dir / "sample_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


DRAWS = 20000


def _interval(values: list[float]) -> tuple[float, float]:
    v = sorted(values)
    return v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]


def score_labels(out_dir: Path, draws: int = DRAWS, seed: int = 0) -> dict:
    """Precision and recall from the labelled file, weighted by stratum size.

    Per stratum, the share of pairs that are the same person, with a 95% interval
    from its Jeffreys posterior, Beta(y + 0.5, n + 0.5). For merged strata that
    share is the precision of the merges; for near misses it is the share of real
    matches the resolver missed.

    Weighted over strata (N = pool size of each stratum):
      precision = (N_conf p_conf + N_border p_border) / (N_conf + N_border)
      recall    = TP / (TP + N_near p_near), TP = the numerator above
    with 95% intervals from `draws` joint posterior draws (fixed seed). Recall only
    covers pairs inside the sampled strata.
    """
    meta = json.loads((out_dir / "sample_meta.json").read_text(encoding="utf-8"))
    with open(out_dir / "pairs_key.csv", encoding="utf-8") as fh:
        key = {r["pair_id"]: r for r in csv.DictReader(fh)}
    with open(out_dir / "pairs_to_label.csv", encoding="utf-8") as fh:
        labels = {r["pair_id"]: r[LABEL_COLUMN].strip().lower()[:1] for r in csv.DictReader(fh)}

    per: dict[str, dict[str, int]] = {k: {"y": 0, "n": 0, "unsure": 0} for k in STRATA}
    for pid, lab in labels.items():
        per[key[pid]["stratum"]][lab if lab in ("y", "n") else "unsure"] += 1

    def rate(k: str) -> float | None:
        done = per[k]["y"] + per[k]["n"]
        return per[k]["y"] / done if done else None

    sizes = meta["stratum_sizes"]
    merged_strata = [k for k in ("confident_merge", "borderline_merge") if rate(k) is not None]

    def estimate(p: dict[str, float]) -> tuple[float | None, float | None]:
        tp = sum(sizes[k] * p[k] for k in merged_strata)
        n_merged = sum(sizes[k] for k in merged_strata)
        fn = sizes["near_miss"] * p.get("near_miss", 0.0)
        return (tp / n_merged if n_merged else None,
                tp / (tp + fn) if tp + fn else None)

    point = {k: rate(k) for k in STRATA if rate(k) is not None}
    precision, recall = estimate(point)

    rng = random.Random(seed)
    draws_p: dict[str, list[float]] = {}
    for k in point:
        y, n = per[k]["y"], per[k]["y"] + per[k]["n"]
        draws_p[k] = [rng.betavariate(y + 0.5, n - y + 0.5) for _ in range(draws)]
    sims = [estimate({k: draws_p[k][i] for k in draws_p}) for i in range(draws)] if point else []
    prec_ci = _interval([s[0] for s in sims if s[0] is not None]) if precision is not None else None
    rec_ci = _interval([s[1] for s in sims if s[1] is not None]) if recall is not None else None

    labelled = sum(per[k]["y"] + per[k]["n"] for k in STRATA)
    return {
        "labelled": labelled,
        "unsure_or_blank": sum(per[k]["unsure"] for k in STRATA),
        "per_stratum": {k: {**per[k], "pool_size": sizes[k], "same_person_rate": rate(k),
                            "interval_95": _interval(draws_p[k]) if k in draws_p else None}
                        for k in STRATA},
        "precision": precision,
        "precision_interval_95": prec_ci,
        "recall_within_strata": recall,
        "recall_interval_95": rec_ci,
    }
