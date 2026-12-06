"""Synthetic ground truth, kept out of the detection data model.

synth/ writes data/synthetic/labels.json; only ringdetect.evaluate reads it.
tests/test_no_label_leakage.py enforces that detect/, features/ and normalize/
never touch it.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

LABELS_FILE = "labels.json"

# Planted features a ring can carry. They map onto signals; corporate_psc is a
# shared corporate owner and is detected by the shared_officers signal.
FEATURES = (
    "incorporation_burst",
    "shared_officers",
    "corporate_psc",
    "name_theme",
    "birth_pattern",
    "shared_address",
    "sic_homogeneity",
)


class RingLabel(BaseModel):
    ring_id: str
    difficulty: str  # easy | medium | hard
    features: list[str]
    company_numbers: list[str]
    notes: dict = Field(default_factory=dict)  # e.g. theme, birth pattern type


class Labels(BaseModel):
    seed: int
    rings: list[RingLabel] = Field(default_factory=list)
    # officer_id -> id of the true person or entity behind the record
    officer_entity: dict[str, str] = Field(default_factory=dict)
    # Benign look-alikes planted on purpose (corporate groups); never counted as rings.
    benign_groups: list[list[str]] = Field(default_factory=list)
    # Pairs of different people (true entity ids) planted with the same surname,
    # first forename and month/year of birth. Resolution must keep them apart.
    namesake_pairs: list[list[str]] = Field(default_factory=list)

    def company_ring(self) -> dict[str, str]:
        return {cn: r.ring_id for r in self.rings for cn in r.company_numbers}


def save_labels(labels: Labels, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LABELS_FILE
    path.write_text(labels.model_dump_json(indent=1), encoding="utf-8")
    return path


def labels_json_schema() -> str:
    return json.dumps(Labels.model_json_schema(), indent=2)
