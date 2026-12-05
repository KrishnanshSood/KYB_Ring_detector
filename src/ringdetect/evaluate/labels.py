"""The only reader of synthetic ground truth."""

from __future__ import annotations

from pathlib import Path

from ringdetect.synth.labels import LABELS_FILE, Labels


def load_labels(directory: Path) -> Labels:
    return Labels.model_validate_json((directory / LABELS_FILE).read_text(encoding="utf-8"))
