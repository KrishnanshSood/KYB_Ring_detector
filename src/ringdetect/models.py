"""Core data model.

Shapes follow what the Companies House API returns so that real and synthetic
data share one pipeline. Synthetic ground truth (which ring a company belongs to,
which real person an officer record is) is deliberately NOT on these models: it
lives in data/synthetic/labels.json and only ringdetect.evaluate reads it.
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


class OfficerRole(StrEnum):
    DIRECTOR = "director"
    SECRETARY = "secretary"
    PSC = "psc"  # person with significant control
    OTHER = "other"


class OfficerKind(StrEnum):
    INDIVIDUAL = "individual"
    CORPORATE = "corporate"        # a company acting as officer or PSC
    LEGAL_PERSON = "legal_person"  # e.g. a government body or trust with no company number


class Officer(BaseModel):
    """One appointment record: a person or entity in one role at one company.

    officer_id identifies the record, not the human or entity behind it. Linking
    records that belong to the same person is entity resolution's job
    (normalize/people.py).

    name follows Companies House: individuals are "SURNAME, Forename Middle";
    corporate and legal-person officers carry their registered name.
    """

    officer_id: str
    name: str
    role: OfficerRole = OfficerRole.DIRECTOR
    officer_kind: OfficerKind = OfficerKind.INDIVIDUAL
    # UK public data exposes month and year of birth only, never the day.
    dob_month: int | None = Field(default=None, ge=1, le=12)
    dob_year: int | None = Field(default=None, ge=1900, le=2100)
    nationality: str | None = None
    country_of_residence: str | None = None
    correspondence_address: Address = Field(default_factory=Address)
    appointed_on: date | None = None
    resigned_on: date | None = None
    company_number: str
    # Corporate officers only.
    registration_number: str | None = None
    place_registered: str | None = None
    # The id in Companies House's /officers/{id}/appointments link (synthetic data
    # draws one per person). Resolution never reads it: matching records must stand
    # on its own. It is used only to look up the officer's appointment history.
    source_officer_id: str | None = None

    @property
    def is_active(self) -> bool:
        return self.resigned_on is None


class Evidence(BaseModel):
    """What one signal saw in one cluster."""

    signal: str
    score: float = Field(ge=0.0, le=1.0)
    messages: list[str] = Field(default_factory=list)
    details: dict = Field(default_factory=dict)
    weight: float = 0.0        # from configs/default.yaml
    contribution: float = 0.0  # weight * score, after scoring rules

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
    flagged: bool = False
    sources: list[str] = Field(default_factory=list)  # which candidate generators found it
    evidence: list[Evidence] = Field(default_factory=list)
    # Companies removed after flagging because no fired signal involved them.
    trimmed: list[str] = Field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.company_numbers)

    @property
    def signals_fired(self) -> list[str]:
        return [e.signal for e in self.evidence if e.score > 0]


class Appointment(BaseModel):
    """One entry of an officer's full appointment history, inside or outside the pool."""

    company_number: str
    company_name: str = ""
    role: str = "director"
    appointed_on: date | None = None
    resigned_on: date | None = None
    company_status: str | None = None


class CompanyProfile(BaseModel):
    """A company outside the pool, looked up for the legitimate-group signal."""

    company_number: str
    name: str = ""
    incorporation_date: date | None = None
    status: str | None = None
    last_accounts_made_up_to: date | None = None
    last_accounts_type: str | None = None

    @property
    def has_filed_accounts(self) -> bool:
        """Accounts on file that report trading: dormant accounts do not count, since
        a dormant shell with an old name is exactly what a ring could hold."""
        return (self.last_accounts_made_up_to is not None
                and (self.last_accounts_type or "").lower() not in ("dormant", "null", ""))


class Dataset(BaseModel):
    """A pool of companies and their officers, synthetic or real.

    appointments: full appointment history by source_officer_id, only for officers
    who link companies in a candidate group. profiles: older companies from those
    histories that share a brand word with the group.
    """

    companies: list[Company] = Field(default_factory=list)
    officers: list[Officer] = Field(default_factory=list)
    source: str = "synthetic"
    appointments: dict[str, list[Appointment]] = Field(default_factory=dict)
    profiles: dict[str, CompanyProfile] = Field(default_factory=dict)
