"""Core data model.

Shapes follow what the Companies House API returns so that real and synthetic
data share one pipeline. Fields marked "evaluation only" carry synthetic ground
truth and must never be read by detection code.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Address(BaseModel):
    model_config = ConfigDict(frozen=True)

    premises: str | None = None
    address_line_1: str | None = None
    address_line_2: str | None = None
    locality: str | None = None
    region: str | None = None
    postal_code: str | None = None
    country: str | None = None

    def one_line(self) -> str:
        parts = [
            self.premises,
            self.address_line_1,
            self.address_line_2,
            self.locality,
            self.region,
            self.postal_code,
            self.country,
        ]
        return ", ".join(p.strip() for p in parts if p and p.strip())


class Company(BaseModel):
    company_number: str
    name: str
    incorporation_date: date
    company_type: str = "ltd"
    status: str = "active"
    sic_codes: list[str] = Field(default_factory=list)
    registered_office_address: Address = Field(default_factory=Address)

    # Evaluation only: id of the planted ring, None for benign companies.
    ring_id: str | None = Field(default=None, exclude=False, repr=False)


class OfficerRole(StrEnum):
    DIRECTOR = "director"
    SECRETARY = "secretary"
    PSC = "psc"  # person with significant control
    OTHER = "other"


class Officer(BaseModel):
    name: str
    role: OfficerRole = OfficerRole.DIRECTOR
    # UK public data exposes month and year of birth only, never the day.
    dob_month: int | None = Field(default=None, ge=1, le=12)
    dob_year: int | None = Field(default=None, ge=1900, le=2100)
    nationality: str | None = None
    country_of_residence: str | None = None
    correspondence_address: Address = Field(default_factory=Address)
    appointed_on: date | None = None
    company_number: str

    # Evaluation only: true identity of a synthetic person, used to test entity resolution.
    true_person_id: str | None = Field(default=None, repr=False)


class Evidence(BaseModel):
    """What one signal saw in one cluster."""

    signal: str
    score: float = Field(ge=0.0, le=1.0)
    messages: list[str] = Field(default_factory=list)
    details: dict = Field(default_factory=dict)

    @field_validator("messages")
    @classmethod
    def _messages_not_blank(cls, v: list[str]) -> list[str]:
        if any(not m.strip() for m in v):
            raise ValueError("evidence messages must not be blank")
        return v


class Cluster(BaseModel):
    cluster_id: str
    company_numbers: list[str]
    score: float = 0.0
    evidence: list[Evidence] = Field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.company_numbers)

    @property
    def signals_fired(self) -> list[str]:
        return [e.signal for e in self.evidence if e.score > 0]


class Dataset(BaseModel):
    """A pool of companies and their officers, synthetic or real."""

    companies: list[Company] = Field(default_factory=list)
    officers: list[Officer] = Field(default_factory=list)
    source: str = "synthetic"
