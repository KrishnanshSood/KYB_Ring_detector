"""Ground truth must never reach detection code."""

import re
from pathlib import Path

from ringdetect.models import Company, Officer

SRC = Path(__file__).resolve().parents[1] / "src" / "ringdetect"
GUARDED = ("detect", "features", "normalize")
FORBIDDEN = re.compile(r"ring_id|true_person_id|officer_entity|labels\.json|synth\.labels|"
                       r"evaluate\.labels|load_labels|\bLabels\b")


def test_detection_packages_never_reference_labels():
    offenders = []
    for pkg in GUARDED:
        for path in (SRC / pkg).rglob("*.py"):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if FORBIDDEN.search(line):
                    offenders.append(f"{path.relative_to(SRC)}:{n}: {line.strip()}")
    assert not offenders, "label leakage:\n" + "\n".join(offenders)


def test_models_carry_no_ground_truth():
    for model in (Company, Officer):
        assert not {"ring_id", "true_person_id"} & set(model.model_fields)


def test_guard_catches_a_reference(tmp_path):
    assert FORBIDDEN.search("x = company.ring_id")
    assert FORBIDDEN.search("from ringdetect.evaluate.labels import load_labels")
    assert not FORBIDDEN.search("ring = build_ring(cluster)")
