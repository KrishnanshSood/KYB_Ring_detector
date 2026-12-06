"""Companies House public data API client: rate limited, retried, cached.

Verified against the official documentation (developer.company-information.
service.gov.uk and developer-specs...), December 2026:

- Base URL https://api.company-information.service.gov.uk, TLS only.
- Auth: HTTP Basic with the API key as the username and an empty password.
- Rate limit: 600 requests per 5 minutes per key. Past it, every request gets
  429 Too Many Requests until the 5-minute window ends. The docs mention no
  rate-limit headers, so the client keeps its own count (default 550 per window,
  to leave headroom) and, on a 429, waits out a full window.
- GET /advanced-search/companies: incorporated_from / incorporated_to,
  company_type, size (1 to 5000), start_index. Items carry company_name,
  company_number, company_type, company_status, date_of_creation, sic_codes and
  registered_office_address (no premises field). No total-results cap is
  documented, so the client pages until a short page and checks against `hits`.
- GET /company/{n}/officers: items_per_page, start_index; date_of_birth is
  month and year only; corporate officers carry `identification`.
- GET /company/{n}/persons-with-significant-control: items_per_page,
  start_index and register_view are all marked required. 404 when none filed.
  Kinds: individual-, corporate-entity-, legal-person-, super-secure-person-with-
  significant-control, and the *-beneficial-owner kinds for overseas entities.
- GET /officers/{officer_id}/appointments: items_per_page (up to 50), start_index;
  items carry appointed_on, resigned_on, officer_role and appointed_to
  (company_number, company_name, company_status). The officer id comes from the
  officer's links.officer.appointments. PSC records have no such link.
- GET /company/{n}: date_of_creation, company_status and accounts.last_accounts
  (made_up_to, type) once accounts have been filed.
"""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import httpx

from ringdetect.fetch.cache import JsonCache
from ringdetect.models import (
    Address,
    Appointment,
    Company,
    CompanyProfile,
    Dataset,
    Officer,
    OfficerKind,
    OfficerRole,
)
from ringdetect.normalize.people import format_ch_name

BASE_URL = "https://api.company-information.service.gov.uk"
SEARCH_PATH = "/advanced-search/companies"
SEARCH_PAGE = 5000
LIST_PAGE = 100
APPOINTMENTS_PAGE = 50     # the documented maximum for /officers/{id}/appointments
APPOINTMENTS_MAX = 500     # people past this are formation agents; they never link


class ApiKeyMissing(RuntimeError):
    pass


def read_api_key(env_file: Path = Path(".env")) -> str:
    """COMPANIES_HOUSE_API_KEY from the environment, else from .env. Never logged."""
    key = os.environ.get("COMPANIES_HOUSE_API_KEY", "").strip()
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "COMPANIES_HOUSE_API_KEY":
                key = value.strip().strip('"').strip("'")
    if not key:
        raise ApiKeyMissing("COMPANIES_HOUSE_API_KEY is not set: add it to .env "
                            "(see .env.example)")
    return key


class RateLimiter:
    """At most `max_requests` in any sliding `window` seconds."""

    def __init__(self, max_requests: int = 550, window: float = 300.0,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.max_requests, self.window = max_requests, window
        self.clock, self.sleep = clock, sleep
        self.sent: deque[float] = deque()

    def acquire(self) -> None:
        now = self.clock()
        while self.sent and now - self.sent[0] >= self.window:
            self.sent.popleft()
        if len(self.sent) >= self.max_requests:
            self.sleep(self.window - (now - self.sent[0]) + 0.5)
            return self.acquire()
        self.sent.append(self.clock())

    def penalty(self) -> None:
        """After a 429: the server blocks us until its window ends; wait one out."""
        self.sleep(self.window)
        self.sent.clear()


@dataclass
class Stats:
    requests: int = 0
    cache_hits: int = 0
    status: dict[int, int] = field(default_factory=dict)


class CompaniesHouseClient:
    def __init__(self, api_key: str, cache: JsonCache, limiter: RateLimiter | None = None,
                 transport: httpx.BaseTransport | None = None, base_url: str = BASE_URL,
                 max_retries: int = 4, sleep: Callable[[float], None] = time.sleep):
        self.cache = cache
        self.limiter = limiter or RateLimiter()
        self.max_retries = max_retries
        self.sleep = sleep
        self.stats = Stats()
        self.http = httpx.Client(base_url=base_url, auth=(api_key, ""), timeout=30.0,
                                 transport=transport,
                                 headers={"User-Agent": "kyb-ring-detector"})

    def close(self) -> None:
        self.http.close()

    def get(self, path: str, params: dict | None = None) -> tuple[int, dict | None]:
        hit = self.cache.get(path, params)
        if hit is not None:
            self.stats.cache_hits += 1
            return hit.status, hit.body
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire()
            self.stats.requests += 1
            try:
                resp = self.http.get(path, params=params)
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
                self.sleep(2 ** attempt)
                continue
            self.stats.status[resp.status_code] = self.stats.status.get(resp.status_code, 0) + 1
            if resp.status_code == 429:
                self.limiter.penalty()
                continue
            if resp.status_code >= 500:
                if attempt == self.max_retries:
                    resp.raise_for_status()
                self.sleep(2 ** attempt)
                continue
            if resp.status_code == 401:
                raise PermissionError("Companies House rejected the API key (401)")
            body = resp.json() if resp.status_code == 200 and resp.content else None
            if resp.status_code in (200, 404):
                self.cache.put(path, params, resp.status_code, body)
            return resp.status_code, body
        raise RuntimeError(f"gave up on {path} after {self.max_retries + 1} attempts")

    # ---- endpoints

    @staticmethod
    def search_params(day: date, company_types: list[str], start: int) -> dict:
        return {"incorporated_from": day.isoformat(), "incorporated_to": day.isoformat(),
                "company_type": ",".join(company_types), "size": SEARCH_PAGE,
                "start_index": start}

    def incorporated_on(self, day: date, company_types: list[str]) -> list[dict]:
        items: list[dict] = []
        while True:
            status, body = self.get(SEARCH_PATH, self.search_params(day, company_types,
                                                                    len(items)))
            if status == 404 or not body:
                return items
            page = body.get("items", [])
            items += page
            hits = int(body.get("hits", 0) or 0)
            if len(page) < SEARCH_PAGE or len(items) >= hits:
                if hits and len(items) < hits:
                    raise RuntimeError(f"{day}: search returned {len(items)} of {hits} hits")
                return items

    def _paged(self, path: str, extra: dict | None = None) -> list[dict]:
        items: list[dict] = []
        while True:
            params = {"items_per_page": LIST_PAGE, "start_index": len(items), **(extra or {})}
            status, body = self.get(path, params)
            if status == 404 or not body:
                return items
            page = body.get("items", [])
            items += page
            if not page or len(items) >= int(body.get("total_results", len(items)) or 0):
                return items

    def officers(self, company_number: str) -> list[dict]:
        return self._paged(f"/company/{company_number}/officers")

    def pscs(self, company_number: str) -> list[dict]:
        return self._paged(f"/company/{company_number}/persons-with-significant-control",
                           {"register_view": "false"})

    def officer_appointments(self, officer_id: str, max_items: int = APPOINTMENTS_MAX
                             ) -> list[dict]:
        """Every appointment of one officer, in any company, current or past."""
        items: list[dict] = []
        path = f"/officers/{officer_id}/appointments"
        while True:
            status, body = self.get(path, {"items_per_page": APPOINTMENTS_PAGE,
                                           "start_index": len(items)})
            if status == 404 or not body:
                return items
            page = body.get("items", [])
            items += page
            total = int(body.get("total_results", len(items)) or 0)
            if not page or len(items) >= min(total, max_items):
                return items

    def appointments_cached(self, officer_id: str) -> bool:
        return self.cache.has(f"/officers/{officer_id}/appointments",
                              {"items_per_page": APPOINTMENTS_PAGE, "start_index": 0})

    def company_profile(self, company_number: str) -> dict | None:
        status, body = self.get(f"/company/{company_number}")
        return body if status == 200 else None

    def profile_cached(self, company_number: str) -> bool:
        return self.cache.has(f"/company/{company_number}", None)

    def first_page_cached(self, company_number: str) -> tuple[bool, bool]:
        off = self.cache.has(f"/company/{company_number}/officers",
                             {"items_per_page": LIST_PAGE, "start_index": 0})
        psc = self.cache.has(f"/company/{company_number}/persons-with-significant-control",
                             {"items_per_page": LIST_PAGE, "start_index": 0,
                              "register_view": "false"})
        return off, psc


# --------------------------------------------------------------------------- planning


@dataclass
class FetchPlan:
    days: list[date]
    companies: int
    search_requests: int
    detail_requests: int          # officers + PSC first pages still to fetch
    cached_details: int
    max_requests: int
    window: float

    @property
    def total_requests(self) -> int:
        return self.search_requests + self.detail_requests

    @property
    def minutes(self) -> float:
        return self.total_requests / self.max_requests * self.window / 60


def days_between(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def plan_fetch(client: CompaniesHouseClient, start: date, end: date,
               company_types: list[str]) -> tuple[FetchPlan, list[dict]]:
    """Run the search (cheap: one request per day per 5,000 companies) and count the
    officer and PSC requests the full fetch would need. Extra pages for companies
    with over 100 officers are rare and not counted."""
    before = client.stats.requests
    items = [it for d in days_between(start, end)
             for it in client.incorporated_on(d, company_types)]
    search_requests = client.stats.requests - before
    todo = cached = 0
    for it in items:
        for done in client.first_page_cached(it["company_number"]):
            if done:
                cached += 1
            else:
                todo += 1
    return FetchPlan(days_between(start, end), len(items), search_requests, todo, cached,
                     client.limiter.max_requests, client.limiter.window), items


# --------------------------------------------------------------------------- mapping


def _address(a: dict | None) -> Address:
    a = a or {}
    return Address(premises=a.get("premises"), address_line_1=a.get("address_line_1"),
                   address_line_2=a.get("address_line_2"), locality=a.get("locality"),
                   region=a.get("region"), postal_code=a.get("postal_code"),
                   country=a.get("country"))


def _date(v: str | None) -> date | None:
    return date.fromisoformat(v) if v else None


def _tail(link: str | None) -> str | None:
    return link.rstrip("/").split("/")[-1] if link else None


def appointment_from_item(it: dict) -> Appointment | None:
    to = it.get("appointed_to") or {}
    if not to.get("company_number"):
        return None
    return Appointment(company_number=to["company_number"],
                       company_name=to.get("company_name") or "",
                       role=it.get("officer_role") or "",
                       appointed_on=_date(it.get("appointed_on")),
                       resigned_on=_date(it.get("resigned_on")),
                       company_status=to.get("company_status"))


def profile_from_body(body: dict) -> CompanyProfile:
    last = (body.get("accounts") or {}).get("last_accounts") or {}
    return CompanyProfile(company_number=body["company_number"],
                          name=body.get("company_name") or "",
                          incorporation_date=_date(body.get("date_of_creation")),
                          status=body.get("company_status"),
                          last_accounts_made_up_to=_date(last.get("made_up_to")),
                          last_accounts_type=last.get("type"))


def company_from_search(it: dict) -> Company:
    return Company(company_number=it["company_number"], name=it["company_name"],
                   incorporation_date=date.fromisoformat(it["date_of_creation"]),
                   company_type=it.get("company_type", ""),
                   status=it.get("company_status", ""),
                   sic_codes=list(it.get("sic_codes") or []),
                   registered_office_address=_address(it.get("registered_office_address")))


SECRETARY_ROLES = {"secretary", "nominee-secretary", "corporate-secretary",
                   "corporate-nominee-secretary"}
DIRECTOR_ROLES = {"director", "nominee-director", "corporate-director",
                  "corporate-nominee-director", "llp-member", "llp-designated-member",
                  "corporate-llp-member", "corporate-llp-designated-member"}


def officer_from_item(company_number: str, it: dict, i: int) -> Officer:
    role_raw = it.get("officer_role", "")
    role = (OfficerRole.SECRETARY if role_raw in SECRETARY_ROLES
            else OfficerRole.DIRECTOR if role_raw in DIRECTOR_ROLES else OfficerRole.OTHER)
    kind = OfficerKind.CORPORATE if role_raw.startswith("corporate-") else OfficerKind.INDIVIDUAL
    dob = it.get("date_of_birth") or {}
    ident = it.get("identification") or {}
    links = it.get("links") or {}
    officer_link = (links.get("officer") or {}).get("appointments")
    return Officer(
        officer_id=f"{company_number}:off:{_tail(links.get('self')) or i}",
        name=it["name"], role=role, officer_kind=kind,
        dob_month=dob.get("month"), dob_year=dob.get("year"),
        nationality=it.get("nationality"), country_of_residence=it.get("country_of_residence"),
        correspondence_address=_address(it.get("address")),
        appointed_on=_date(it.get("appointed_on")), resigned_on=_date(it.get("resigned_on")),
        company_number=company_number,
        registration_number=ident.get("registration_number"),
        place_registered=ident.get("place_registered") or ident.get("country_registered"),
        source_officer_id=officer_link.split("/")[2] if officer_link
        and officer_link.count("/") >= 3 else None,
    )


PSC_KINDS = {
    "individual-person-with-significant-control": OfficerKind.INDIVIDUAL,
    "individual-beneficial-owner": OfficerKind.INDIVIDUAL,
    "corporate-entity-person-with-significant-control": OfficerKind.CORPORATE,
    "corporate-entity-beneficial-owner": OfficerKind.CORPORATE,
    "legal-person-with-significant-control": OfficerKind.LEGAL_PERSON,
    "legal-person-beneficial-owner": OfficerKind.LEGAL_PERSON,
}


def psc_from_item(company_number: str, it: dict, i: int) -> Officer | None:
    """None for super-secure PSCs, whose identity is withheld by law."""
    kind = PSC_KINDS.get(it.get("kind", ""))
    if kind is None:
        return None
    if kind == OfficerKind.INDIVIDUAL and it.get("name_elements", {}).get("surname"):
        ne = it["name_elements"]
        forenames = [p for p in (ne.get("forename"), ne.get("middle_name")) if p]
        name = format_ch_name(ne["surname"], forenames)
    else:
        name = it.get("name", "")
    if not name:
        return None
    dob = it.get("date_of_birth") or {}
    ident = it.get("identification") or {}
    return Officer(
        officer_id=f"{company_number}:psc:{_tail((it.get('links') or {}).get('self')) or i}",
        name=name, role=OfficerRole.PSC, officer_kind=kind,
        dob_month=dob.get("month"), dob_year=dob.get("year"),
        nationality=it.get("nationality"), country_of_residence=it.get("country_of_residence"),
        correspondence_address=_address(it.get("address")),
        appointed_on=_date(it.get("notified_on")), resigned_on=_date(it.get("ceased_on")),
        company_number=company_number,
        registration_number=ident.get("registration_number"),
        place_registered=ident.get("place_registered") or ident.get("country_registered"),
    )


def fetch_pool(client: CompaniesHouseClient, items: list[dict],
               progress: Callable[[int, int], None] | None = None) -> tuple[Dataset, dict]:
    """Officers and PSCs for every company found by the search."""
    companies, officers = [], []
    skipped = {"super_secure_or_unnamed_psc": 0}
    for n, it in enumerate(items, 1):
        c = company_from_search(it)
        companies.append(c)
        for i, o in enumerate(client.officers(c.company_number)):
            officers.append(officer_from_item(c.company_number, o, i))
        for i, p in enumerate(client.pscs(c.company_number)):
            rec = psc_from_item(c.company_number, p, i)
            if rec is None:
                skipped["super_secure_or_unnamed_psc"] += 1
            else:
                officers.append(rec)
        if progress:
            progress(n, len(items))
    return Dataset(companies=companies, officers=officers, source="companies_house"), skipped
