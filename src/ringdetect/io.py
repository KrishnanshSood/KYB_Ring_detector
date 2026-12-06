"""Read and write a Dataset (companies plus officers) as JSON."""

from __future__ import annotations

import json
from pathlib import Path

from ringdetect.models import Appointment, CompanyProfile, Dataset

DATASET_FILE = "dataset.json"
HISTORY_FILE = "histories.json"  # real pools: written by `ringdetect fetch-history`


def save_dataset(dataset: Dataset, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / DATASET_FILE
    path.write_text(dataset.model_dump_json(), encoding="utf-8")
    return path


def load_dataset(directory: Path) -> Dataset:
    ds = Dataset.model_validate_json((directory / DATASET_FILE).read_text(encoding="utf-8"))
    hist = directory / HISTORY_FILE
    if hist.exists():
        h = json.loads(hist.read_text(encoding="utf-8"))
        ds.appointments.update({k: [Appointment.model_validate(a) for a in v]
                                for k, v in h.get("appointments", {}).items()})
        ds.profiles.update({k: CompanyProfile.model_validate(v)
                            for k, v in h.get("profiles", {}).items()})
    return ds


def save_histories(ds: Dataset, directory: Path) -> Path:
    path = directory / HISTORY_FILE
    payload = {"appointments": {k: [a.model_dump(mode="json") for a in v]
                                for k, v in sorted(ds.appointments.items())},
               "profiles": {k: v.model_dump(mode="json") for k, v in sorted(ds.profiles.items())}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path
