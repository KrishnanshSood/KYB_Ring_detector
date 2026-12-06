"""Pool context and the company graph.

PoolContext computes everything the signals need once per pool: resolved people
and entities, normalised address groups, name themes and templates, and the pool
base rates that signals compare a cluster against. The graph links companies
through shared resolved officers and shared low-volume addresses; name similarity
is not a graph edge, because themes and templates are too common to link on.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date

import networkx as nx

from ringdetect.config import Thresholds
from ringdetect.models import (
    Appointment,
    Company,
    CompanyProfile,
    Dataset,
    Officer,
    OfficerKind,
    OfficerRole,
)
from ringdetect.normalize.addresses import NormalizedAddress, group_addresses, normalize_address
from ringdetect.normalize.names import ThemeIndex, name_template, theme_hits
from ringdetect.normalize.people import Resolution, resolve_officers

LINK_ROLES = {OfficerRole.DIRECTOR, OfficerRole.PSC}
# Appointment-history roles that are not a director-type role.
NON_DIRECTOR_ROLES = {"secretary", "nominee-secretary", "corporate-secretary",
                      "corporate-nominee-secretary", "judicial-factor", "receiver-and-manager",
                      "cic-manager", "manager-appointed-under-the-caice-act"}


@dataclass
class EntityInfo:
    """A resolved person or corporate/legal entity."""

    entity_id: str
    kind: OfficerKind
    names: Counter = field(default_factory=Counter)      # raw name spellings
    companies: dict[str, set[str]] = field(default_factory=dict)  # company -> roles
    dob: tuple[int, int] | None = None                   # (month, year)
    nationality: str | None = None
    registration_number: str | None = None
    place_registered: str | None = None
    confidence: float = 1.0
    service_provider: bool = False
    source_ids: set[str] = field(default_factory=set)    # appointment-history ids

    @property
    def display_name(self) -> str:
        return self.names.most_common(1)[0][0]

    def link_companies(self) -> set[str]:
        """Companies where this entity is a director or PSC."""
        return {c for c, roles in self.companies.items() if roles & {r.value for r in LINK_ROLES}}


@dataclass
class AddressGroup:
    group_id: str
    display: str
    companies: set[str] = field(default_factory=set)
    spellings: set[str] = field(default_factory=set)
    high_volume: bool = False


class PoolContext:
    def __init__(self, ds: Dataset, th: Thresholds, theme_index: ThemeIndex,
                 resolution: Resolution | None = None):
        self.th = th
        self.companies: dict[str, Company] = {c.company_number: c for c in ds.companies}
        self.n = len(ds.companies)
        self.officers_by_company: dict[str, list[Officer]] = defaultdict(list)
        for o in ds.officers:
            self.officers_by_company[o.company_number].append(o)

        self.resolution = resolution or resolve_officers(ds.officers,
                                                         th.person_match_min_confidence)
        self.appointments: dict[str, list[Appointment]] = ds.appointments
        self.profiles: dict[str, CompanyProfile] = ds.profiles
        self._build_entities(ds)
        self._build_addresses(ds)
        self._build_names(ds, theme_index)
        self._build_dates_and_sic(ds)

    # ---- entities

    def _build_entities(self, ds: Dataset) -> None:
        self.entities: dict[str, EntityInfo] = {}
        for o in ds.officers:
            eid = self.resolution.entity_of.get(o.officer_id)
            if eid is None:
                continue
            e = self.entities.get(eid)
            if e is None:
                e = self.entities[eid] = EntityInfo(
                    entity_id=eid, kind=o.officer_kind,
                    confidence=self.resolution.confidence.get(eid, 1.0))
            e.names[o.name] += 1
            if o.source_officer_id:
                e.source_ids.add(o.source_officer_id)
            e.companies.setdefault(o.company_number, set()).add(o.role.value)
            if o.dob_month and o.dob_year:
                e.dob = (o.dob_month, o.dob_year)
            e.nationality = e.nationality or o.nationality
            e.registration_number = e.registration_number or o.registration_number
            e.place_registered = e.place_registered or o.place_registered
        # Birth months of distinct individuals, for birth-pattern base rates.
        self.dob_month_counts: Counter[int] = Counter(
            e.dob[1] * 12 + e.dob[0] - 1 for e in self.entities.values()
            if e.kind == OfficerKind.INDIVIDUAL and e.dob)
        self.n_people = sum(self.dob_month_counts.values())
        for e in self.entities.values():
            roles = set().union(*e.companies.values())
            secretary_only = roles == {OfficerRole.SECRETARY.value}
            e.service_provider = (secretary_only or
                                  len(e.companies) >= self.th.service_provider_min_companies)

    def company_entities(self, cn: str, link_only: bool = True) -> set[str]:
        out = set()
        for o in self.officers_by_company.get(cn, []):
            if link_only and o.role not in LINK_ROLES:
                continue
            eid = self.resolution.entity_of.get(o.officer_id)
            if eid and not self.entities[eid].service_provider:
                out.add(eid)
        return out

    def linking_entities(self, members) -> list[str]:
        """Entities (people or corporate owners) on two or more of these companies."""
        ms = set(members)
        return [eid for eid in sorted({e for c in ms for e in self.company_entities(c)})
                if len(self.entities[eid].link_companies() & ms) >= 2]

    def appointment_history(self, eid: str) -> tuple[dict[str, Appointment], bool]:
        """Company -> this entity's earliest director-type appointment there, from its
        full appointment history when one was fetched (second value True), plus its
        appointments in the pool. Without a history only the pool is known."""
        e = self.entities[eid]
        out: dict[str, Appointment] = {}
        fetched = False
        for sid in sorted(e.source_ids):
            hist = self.appointments.get(sid)
            if hist is None:
                continue
            fetched = True
            for a in hist:
                if a.appointed_on is None or a.role in NON_DIRECTOR_ROLES:
                    continue
                old = out.get(a.company_number)
                if old is None or a.appointed_on < old.appointed_on:
                    out[a.company_number] = a
        for cn in e.link_companies():
            if cn not in out:
                c = self.companies[cn]
                out[cn] = Appointment(company_number=cn, company_name=c.name,
                                      appointed_on=c.incorporation_date)
        return out, fetched

    # ---- addresses

    def _build_addresses(self, ds: Dataset) -> None:
        numbers = [c.company_number for c in ds.companies]
        normalized = [normalize_address(c.registered_office_address) for c in ds.companies]
        group_ids = group_addresses(normalized)
        self.address_of: dict[str, NormalizedAddress] = dict(zip(numbers, normalized, strict=True))
        self.group_of: dict[str, str] = dict(zip(numbers, group_ids, strict=True))
        self.address_groups: dict[str, AddressGroup] = {}
        for c, addr, gid in zip(ds.companies, normalized, group_ids, strict=True):
            g = self.address_groups.get(gid)
            if g is None:
                g = self.address_groups[gid] = AddressGroup(group_id=gid, display=addr.display())
            g.companies.add(c.company_number)
            g.spellings.add(c.registered_office_address.one_line())
        ranked = sorted(self.address_groups.values(), key=lambda g: (-len(g.companies), g.group_id))
        for g in ranked[: self.th.formation_agent_top_n]:
            g.high_volume = len(g.companies) >= self.th.formation_agent_min_companies
        self.address_rank = {g.group_id: i + 1 for i, g in enumerate(ranked)}

        # Correspondence addresses: building -> distinct entities using it.
        self.corr_entities: dict[str, set[str]] = defaultdict(set)
        self.corr_companies: dict[str, set[str]] = defaultdict(set)
        # building -> entity -> companies where that entity gives this address
        self.corr_usage: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.corr_display: dict[str, str] = {}
        for o in ds.officers:
            norm = normalize_address(o.correspondence_address)
            key = norm.building_key
            if key.endswith("|"):
                continue
            self.corr_companies[key].add(o.company_number)
            self.corr_display.setdefault(key, norm.display())
            eid = self.resolution.entity_of.get(o.officer_id)
            if eid:
                self.corr_entities[key].add(eid)
                self.corr_usage[key][eid].add(o.company_number)

    # ---- names

    def _build_names(self, ds: Dataset, theme_index: ThemeIndex) -> None:
        self.themes_of: dict[str, list[tuple[str, str]]] = {}
        self.template_of: dict[str, str | None] = {}
        theme_count: Counter = Counter()
        template_count: Counter = Counter()
        for c in ds.companies:
            hits = theme_hits(c.name, theme_index)
            self.themes_of[c.company_number] = hits
            for theme in {t for t, _ in hits}:
                theme_count[theme] += 1
            tpl = name_template(c.name)
            self.template_of[c.company_number] = tpl
            if tpl:
                template_count[tpl] += 1
        self.theme_base = {t: n / self.n for t, n in theme_count.items()}
        self.template_base = {t: n / self.n for t, n in template_count.items()}

    # ---- dates, SIC

    def _build_dates_and_sic(self, ds: Dataset) -> None:
        self.day_count: Counter[date] = Counter(c.incorporation_date for c in ds.companies)
        days = sorted(self.day_count)
        self.first_day, self.last_day = days[0], days[-1]
        self.pool_days = (self.last_day - self.first_day).days + 1
        self.ref_year = self.last_day.year
        self.sic_count: Counter[tuple[str, ...]] = Counter(
            tuple(sorted(c.sic_codes)) for c in ds.companies)

    def window_share(self, start: date, days: int) -> float:
        """Share of the pool incorporated in [start, start + days)."""
        total = sum(n for d, n in self.day_count.items() if 0 <= (d - start).days < days)
        return total / self.n


# --------------------------------------------------------------------------- graph


def build_graph(ctx: PoolContext) -> nx.Graph:
    """Companies linked by shared resolved officers and shared low-volume addresses.

    Edge attribute `weight` is the strongest link between two companies, `kinds`
    lists every link type. Formation-agent addresses and service-provider
    officers add no edges.
    """
    g = nx.Graph()
    g.add_nodes_from(ctx.companies)

    def link(members: list[str], weight: float, kind: str) -> None:
        if weight < ctx.th.edge_min_weight:
            return
        members = sorted(members)
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if g.has_edge(a, b):
                    data = g[a][b]
                    data["weight"] = max(data["weight"], weight)
                    data["kinds"].add(kind)
                else:
                    g.add_edge(a, b, weight=weight, kinds={kind})

    for e in ctx.entities.values():
        if e.service_provider:
            continue
        companies = e.link_companies()
        if len(companies) >= 2:
            link(list(companies), e.confidence, "officer")

    for grp in ctx.address_groups.values():
        if len(grp.companies) >= 2:
            weight = 0.8 * (ctx.th.formation_agent_weight if grp.high_volume else 1.0)
            link(list(grp.companies), weight, "registered_address")

    for key, usage in ctx.corr_usage.items():
        if len(ctx.corr_entities[key]) > ctx.th.shared_address_max_people:
            continue  # busy address (agent, accountant): not evidence of a link
        people = {e: cs for e, cs in usage.items() if not ctx.entities[e].service_provider}
        companies = set().union(set(), *people.values())
        if len(people) >= 2 and len(companies) >= 2:
            link(list(companies), 0.6, "correspondence_address")
    return g
