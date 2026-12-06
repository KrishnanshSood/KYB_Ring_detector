"""Appointment histories for synthetic officers, shaped like Companies House's.

Real detection reads each linking officer's full appointment history (fetched
from /officers/{id}/appointments) and, for older companies that share a brand
word, their profile. Synthetic pools carry the same data so that one pipeline
scores both:

- every individual gets a source_officer_id and a history holding their director
  appointments in the pool plus earlier ones outside it;
- ordinary people: 40% have 1 to 5 earlier appointments over the past 20 years
  (on the 1 to 4 December 2026 real pools, 41 of 96 linking officers had an
  appointment more than a year earlier); serial directors have 3 to 12;
- directors of legitimate groups: 70% also run an older company with the group's
  brand word, incorporated 2 to 20 years earlier, with trading accounts filed;
- ring controllers are mostly fresh; 30% were used before, in a burst of 4 to 8
  companies one to three years earlier that have since been dissolved;
- ring nominees are fresh.

Profiles are written for every older company. Histories use their own random
stream, so adding them leaves the pool's companies and officers unchanged.
"""

from __future__ import annotations

import random
import string
from collections import defaultdict
from datetime import date, timedelta

from ringdetect.models import Appointment, CompanyProfile, Dataset, OfficerKind, OfficerRole
from ringdetect.synth import vocab

_ID_ALPHABET = string.ascii_letters + string.digits + "_-"
TRADING_ACCOUNTS = [("total-exemption-full", 55), ("micro-entity", 30), ("full", 5),
                    ("small", 10)]


def _older_company(rng: random.Random, number: str, name: str, incorporated: date,
                   ref: date, accounts: str | None, status: str) -> CompanyProfile:
    made_up = None
    if accounts and (ref - incorporated).days > 400:
        made_up = date(ref.year - 1, incorporated.month, min(incorporated.day, 28))
    return CompanyProfile(company_number=number, name=name, incorporation_date=incorporated,
                          status=status, last_accounts_made_up_to=made_up,
                          last_accounts_type=accounts if made_up else None)


def add_histories(b, ds: Dataset, officer_entity: dict[str, str], rng: random.Random) -> None:
    """Fill ds.appointments and ds.profiles, and set source_officer_id on individuals.

    b is the PoolBuilder (its people and the roles recorded while planting)."""
    ref = b.cfg.start_date
    used: set[str] = {c.company_number for c in ds.companies}

    def number() -> str:
        while True:
            n = f"{rng.randint(1_000_000, 15_999_999):08d}"
            if n not in used:
                used.add(n)
                return n

    def accounts() -> str:
        names, weights = zip(*TRADING_ACCOUNTS, strict=True)
        return rng.choices(names, weights=weights)[0]

    def older(name: str, days_back: tuple[int, int], status: str = "active",
              dormant_share: float = 0.1) -> CompanyProfile:
        inc = ref - timedelta(days=rng.randint(*days_back))
        kind = "dormant" if rng.random() < dormant_share else accounts()
        prof = _older_company(rng, number(), name, inc, ref, kind, status)
        ds.profiles[prof.company_number] = prof
        return prof

    def random_name() -> str:
        return (f"{rng.choice(vocab.NOUNS)} {rng.choice(list(vocab.INDUSTRIES))} "
                f"{rng.choice(['LTD', 'LIMITED'])}")

    in_pool: dict[str, list[Appointment]] = defaultdict(list)
    names = {c.company_number: c.name for c in ds.companies}
    sid_of: dict[str, str] = {}
    for o in ds.officers:
        pid = officer_entity[o.officer_id]
        if o.officer_kind != OfficerKind.INDIVIDUAL:
            continue
        if pid not in sid_of:
            sid_of[pid] = "".join(rng.choices(_ID_ALPHABET, k=27))
        if o.role == OfficerRole.DIRECTOR:  # as on the register: PSC records carry no link
            o.source_officer_id = sid_of[pid]
            in_pool[pid].append(Appointment(
                company_number=o.company_number, company_name=names[o.company_number],
                role="director", appointed_on=o.appointed_on, resigned_on=o.resigned_on,
                company_status="active"))

    serial = {p.pid for p in b.serial_people}
    for pid in sorted(sid_of):
        role = b.history_role.get(pid)
        earlier: list[Appointment] = []

        def add(prof: CompanyProfile, status: str = "active",
                earlier: list[Appointment] = earlier) -> None:
            earlier.append(Appointment(company_number=prof.company_number,
                                       company_name=prof.name, role="director",
                                       appointed_on=prof.incorporation_date,
                                       company_status=status))

        if role == "ring_nominee":
            pass
        elif role == "ring_controller":
            if rng.random() < 0.3:
                start = rng.randint(365, 3 * 365)
                for _ in range(rng.randint(4, 8)):
                    prof = older(random_name(), (start, start + 2), status="dissolved",
                                 dormant_share=0.6)
                    add(prof, "dissolved")
        else:
            if role == "group" and rng.random() < 0.7:
                sfx = rng.choice(["LIMITED", "HOLDINGS LIMITED", "(UK) LTD", "SERVICES LTD"])
                add(older(f"{b.group_brand[pid]} {sfx}", (2 * 365, 20 * 365),
                          dormant_share=0.0))
            if pid in serial:
                k = rng.randint(3, 12)
            elif rng.random() < 0.4:
                k = min(5, 1 + int(rng.expovariate(0.8)))
            else:
                k = 0
            for _ in range(k):
                status = "active" if rng.random() < 0.7 else "dissolved"
                add(older(random_name(), (60, 20 * 365), status=status), status)
        ds.appointments[sid_of[pid]] = sorted(in_pool[pid] + earlier,
                                              key=lambda a: (a.appointed_on, a.company_number))
