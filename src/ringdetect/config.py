"""Load and validate configs/default.yaml."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG = Path("configs/default.yaml")

SIGNALS = (
    "incorporation_burst",
    "shared_officers",
    "name_theme",
    "birth_pattern",
    "shared_address",
    "sic_homogeneity",
    "legitimate_group",
)


class Paths(BaseModel):
    synthetic_dir: Path = Path("data/synthetic")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    reports_dir: Path = Path("reports")
    theme_lexicon: Path = Path("configs/themes.yaml")


class Thresholds(BaseModel):
    flag_score: float = 2.5
    link_cap: float = 1.8
    min_cluster_size: int = 3
    max_cluster_size: int = 200
    burst_window_days: int = 3
    burst_min_appointments: float = 5.0
    burst_full_appointments: float = 10.0
    legit_older_company_days: int = 365
    person_match_min_confidence: float = 0.85
    name_fuzzy_min_ratio: int = 90
    formation_agent_top_n: int = 25
    formation_agent_min_companies: int = 50
    formation_agent_weight: float = 0.2
    service_provider_min_companies: int = 60
    edge_min_weight: float = 0.5
    shared_address_max_people: int = 10
    name_min_lift: float = 5.0
    name_full_lift: float = 50.0
    name_template_factor: float = 0.25  # generic templates count this much of a theme
    theme_blocks: bool = True          # theme-in-a-date-window candidate blocks
    theme_block_min_lift: float = 1.5  # concentration lift where theme-block evidence starts
    theme_block_full_lift: float = 6.0


class SizeRange(BaseModel):
    min: int = 4
    max: int = 12


class SynthConfig(BaseModel):
    n_companies: int = Field(10000, ge=100)
    n_rings: int = Field(20, ge=0)
    difficulty_mix: dict[str, float] = {"easy": 0.35, "medium": 0.35, "hard": 0.30}
    ring_size: SizeRange = SizeRange()
    start_date: date = date(2026, 11, 1)
    days: int = 30
    formation_agents: int = 15
    formation_agent_share: float = 0.35
    multi_director_share: float = 0.03
    benign_groups: int = 10
    # Share of benign names that use a theme word ("THAMES PLUMBING LTD").
    benign_theme_rate: float = Field(0.04, ge=0, le=1)
    # Share of new people created as a namesake of an existing person.
    namesake_share: float = Field(0.02, ge=0, le=1)
    # A few large batch rings, to test big clusters and hub splitting.
    long_tail_rings: int = Field(2, ge=0)
    long_tail_size: SizeRange = SizeRange(min=20, max=40)

    @model_validator(mode="after")
    def _check_mix(self) -> SynthConfig:
        if abs(sum(self.difficulty_mix.values()) - 1.0) > 1e-6:
            raise ValueError("synth.difficulty_mix must sum to 1")
        return self


class EvaluationConfig(BaseModel):
    # Held-out seeds: never used while developing the detector (see configs/default.yaml).
    seeds: list[int] = [901, 902, 903, 904, 905, 906]
    benign_only_seed: int = 1001
    curve_thresholds: list[float] = [round(0.5 * i, 1) for i in range(1, 15)]


class CompaniesHouseConfig(BaseModel):
    # Documented limit: 600 requests per 5 minutes. Stay under it.
    max_requests: int = 550
    window_seconds: float = 300.0
    # Company types to pull from the advanced search (most incorporations are "ltd").
    company_types: list[str] = ["ltd"]
    cache_dir: Path = Path("data/raw/cache")


class Config(BaseModel):
    seed: int = 42
    paths: Paths = Paths()
    weights: dict[str, float]
    thresholds: Thresholds = Thresholds()
    synth: SynthConfig = SynthConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    companies_house: CompaniesHouseConfig = CompaniesHouseConfig()
    # Threshold overrides for real data only (set by `ringdetect calibrate`), so the
    # synthetic evaluation keeps the values it was measured with.
    real_thresholds: dict[str, float] = Field(default_factory=dict)

    def for_real_data(self) -> Config:
        unknown = set(self.real_thresholds) - set(Thresholds.model_fields)
        if unknown:
            raise ValueError(f"real_thresholds has unknown keys: {sorted(unknown)}")
        return self.model_copy(update={
            "thresholds": self.thresholds.model_copy(update=self.real_thresholds)})
    # Named overrides of the synth section, e.g. "realistic" for UK-like daily density.
    presets: dict[str, dict] = Field(default_factory=lambda: {"default": {}})

    def synth_preset(self, name: str) -> SynthConfig:
        if name not in self.presets:
            raise ValueError(f"unknown preset {name!r}; choose from {sorted(self.presets)}")
        return SynthConfig.model_validate({**self.synth.model_dump(), **self.presets[name]})

    @model_validator(mode="after")
    def _check_weights(self) -> Config:
        missing = set(SIGNALS) - set(self.weights)
        unknown = set(self.weights) - set(SIGNALS)
        if missing or unknown:
            raise ValueError(
                f"weights mismatch: missing={sorted(missing)} unknown={sorted(unknown)}"
            )
        return self


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    with open(path, encoding="utf-8") as fh:
        return Config.model_validate(yaml.safe_load(fh))
