"""Read and write a Dataset (companies plus officers) as JSON."""

from __future__ import annotations

from pathlib import Path

from ringdetect.models import Dataset

DATASET_FILE = "dataset.json"


def save_dataset(dataset: Dataset, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / DATASET_FILE
    path.write_text(dataset.model_dump_json(), encoding="utf-8")
    return path


def load_dataset(directory: Path) -> Dataset:
    return Dataset.model_validate_json((directory / DATASET_FILE).read_text(encoding="utf-8"))
