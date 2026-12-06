"""Appointment histories for the officers who link companies in candidate groups.

The incorporation-burst signal reads each linking officer's full appointment
history (every company they were ever appointed to, with dates), so its baseline
does not depend on how many days the fetched pool covers. The legitimate-group
signal reads the same histories for an older company that shares the group's
brand word, and that company's profile for its age and accounts.

Only officers who link two or more companies inside some candidate group are
looked up, and only history companies that share a brand word with a member of
that group get a profile request. Everything is cached under data/raw/cache.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ringdetect.features.graph import PoolContext
from ringdetect.features.signals import brand_stem
from ringdetect.fetch.companies_house import (
    CompaniesHouseClient,
    appointment_from_item,
    profile_from_body,
)


def history_targets(ctx: PoolContext, groups: Iterable[Iterable[str]]) -> list[str]:
    ids: set[str] = set()
    for members in groups:
        for eid in ctx.linking_entities(members):
            ids |= ctx.entities[eid].source_ids
    return sorted(ids)


def profile_targets(ctx: PoolContext, groups: Iterable[Iterable[str]]) -> list[str]:
    """Companies outside the pool, in a linking officer's history, whose brand word
    matches a member of the group."""
    out: set[str] = set()
    for members in groups:
        members = list(members)
        stems = {brand_stem(ctx.companies[c].name) for c in members} - {""}
        if not stems:
            continue
        for eid in ctx.linking_entities(members):
            hist, fetched = ctx.appointment_history(eid)
            if not fetched:
                continue
            for cn, a in hist.items():
                if cn not in ctx.companies and brand_stem(a.company_name) in stems:
                    out.add(cn)
    return sorted(out)


@dataclass
class HistoryPlan:
    officers: int
    officers_cached: int
    window: int
    rate: int

    @property
    def requests(self) -> int:
        """First pages still to fetch; a few busy officers need more than one page."""
        return self.officers - self.officers_cached

    @property
    def minutes(self) -> float:
        return self.requests / self.rate * self.window / 60


def plan_histories(client: CompaniesHouseClient, ids: list[str]) -> HistoryPlan:
    cached = sum(1 for i in ids if client.appointments_cached(i))
    return HistoryPlan(officers=len(ids), officers_cached=cached,
                       window=int(client.limiter.window),
                       rate=client.limiter.max_requests)


def fetch_histories(client: CompaniesHouseClient, ctx: PoolContext,
                    groups: list[list[str]],
                    progress: Callable[[str, int, int], None] | None = None) -> dict:
    """Fill ctx.appointments and ctx.profiles in place (they are the dataset's own
    dicts). Returns counts for the log."""
    ids = history_targets(ctx, groups)
    for n, sid in enumerate(ids, 1):
        items = client.officer_appointments(sid)
        ctx.appointments[sid] = [a for a in map(appointment_from_item, items) if a]
        if progress:
            progress("appointments", n, len(ids))
    numbers = profile_targets(ctx, groups)
    for n, cn in enumerate(numbers, 1):
        body = client.company_profile(cn)
        if body:
            ctx.profiles[cn] = profile_from_body(body)
        if progress:
            progress("profiles", n, len(numbers))
    return {"officers": len(ids), "profiles": len(numbers),
            "appointments": sum(len(ctx.appointments[i]) for i in ids)}
