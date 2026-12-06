"""Signals as pure functions: (cluster members, pool context) -> Evidence.

Every signal returns a score in [0, 1] plus messages that say what it saw, in
words a compliance analyst can check against the register. Pool base rates come
from the pool being scored, never from labels.

Design note for name_theme (from the milestone 2 review): theme words such as
LONDON, WINDSOR, THAMES, AVON and MERCURY are common in ordinary UK company names,
so raw presence of a theme word means little. A theme is scored as LIFT over the
pool's base rate for that theme:

    lift = (share of cluster names hitting theme T) / (share of pool names hitting T)

and only fires when at least 3 members hit it and the lift clears
thresholds.name_min_lift, reaching full strength at thresholds.name_full_lift.
The evidence string reports the base rate and the lift. Name templates
("<x> HOLDINGS") get the same treatment, because they are common too.
CALIBRATE name_min_lift / name_full_lift ON REAL COMPANIES HOUSE DATA IN MILESTONE 6:
the synthetic pool's theme base rate is a configured guess (synth.benign_theme_rate).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import timedelta

from ringdetect.features.graph import PoolContext
from ringdetect.models import Evidence, OfficerKind
from ringdetect.normalize.names import GENERIC_TOKENS, name_tokens

BIRTH_SPAN_MONTHS = 6

# SIC codes that say almost nothing about the business.
GENERIC_SIC = frozenset({"82990", "96090", "70229", "64209", "99999", "74909", "46900", "47910"})


def _pct(x: float) -> str:
    if x >= 0.095:
        return f"{x:.0%}"
    return f"{x:.1%}" if x >= 0.0095 else f"{x:.2%}"


def _lift_score(lift: float, lo: float, hi: float) -> float:
    if lift <= lo:
        return 0.0
    return min(1.0, math.log(lift / lo) / math.log(hi / lo))


def _binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    log_p, log_q = math.log(p), math.log1p(-p)

    def log_pmf(i: int) -> float:
        return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                + i * log_p + (n - i) * log_q)

    # Sum in log space from k upwards; terms past the mode shrink fast.
    first = log_pmf(k)
    total = 0.0
    for i in range(k, n + 1):
        term = math.exp(log_pmf(i) - first)
        total += term
        if i > n * p and term < 1e-12:
            break
    return min(1.0, math.exp(first) * total)


def _significance(k: int, n: int, p: float, tests: int) -> float:
    """1.0 when k of n landing in a slot holding share p is very unlikely by chance
    (corrected for the number of slots checked), 0.0 when it is ordinary."""
    p_adj = min(1.0, _binom_tail(k, n, p) * max(1, tests))
    return min(1.0, max(0.0, -math.log10(max(p_adj, 1e-300)) / 3))


def _excess(observed: float, expected: float) -> float:
    """How far a share exceeds what chance gives, scaled to [0, 1]."""
    if expected >= 1.0:
        return 0.0
    return max(0.0, (observed - expected) / (1.0 - expected))


# --------------------------------------------------------------------------- 1 burst


def incorporation_burst(members: list[str], ctx: PoolContext) -> Evidence:
    """A person (or corporate officer) linking the group was appointed to an unusual
    number of companies within a few days, counted from their FULL appointment
    history at Companies House, not from the fetched pool. The baseline is therefore
    the same whether the pool covers one day or thirty.

    k = the officer's appointments, in any company, in the busiest
    burst_window_days window that contains a member of the group. The score rises
    from 0 at burst_min_appointments to 1 at burst_full_appointments (chosen on the
    1 to 4 December 2026 design pools, where 3 in 4 linking officers had at most 5
    appointments in such a window and 9 in 10 at most 9), times the share of the
    group inside that window. Founding a holding and two trading companies on one
    day is common and scores 0.

    Officers without an appointments link (corporate PSCs) fall back to their
    appointments in the pool, and the evidence says so.
    """
    th = ctx.th
    w, lo, hi = th.burst_window_days, th.burst_min_appointments, th.burst_full_appointments
    n = len(members)
    ms = set(members)
    best: tuple | None = None
    for eid in ctx.linking_entities(members):
        hist, fetched = ctx.appointment_history(eid)
        dates = sorted(a.appointed_on for a in hist.values())
        on = sorted(ctx.entities[eid].link_companies() & ms)
        for start in sorted({hist[c].appointed_on for c in on}):
            k = sum(1 for d in dates if 0 <= (d - start).days < w)
            group = [c for c in on if 0 <= (hist[c].appointed_on - start).days < w]
            s = min(1.0, max(0.0, (k - lo) / (hi - lo))) * len(group) / n
            key = (s, k, len(group))
            if best is None or key > best[0]:
                prior = sum(1 for d in dates if (start - d).days > 365)
                best = (key, eid, k, group, start, prior, len(dates), fetched)
    if best is None:
        return Evidence(signal="incorporation_burst", score=0.0)
    (score, _, _), eid, k, group, start, prior, total, fetched = best
    details = {"members": sorted(group) if score > 0 else [], "entity": eid,
               "appointments_in_window": k, "window_start": str(start),
               "earlier_appointments": prior, "history_fetched": fetched}
    if score <= 0:
        return Evidence(signal="incorporation_burst", score=0.0, details=details)
    end = start + timedelta(days=w - 1)
    source = (f"full appointment history: {total} appointments, {prior} of them more than "
              f"a year earlier" if fetched else
              "appointment history not available, counted from the pool only")
    msg = (f"{ctx.entities[eid].display_name} was appointed to {k} companies between {start} "
           f"and {end}, {len(group)} of them in this group of {n} ({source}); "
           f"counting starts above {lo:g} in {w} days")
    return Evidence(signal="incorporation_burst", score=round(score, 3), messages=[msg],
                    details=details)


# --------------------------------------------------------------------------- 2 officers


def shared_officers(members: list[str], ctx: PoolContext) -> Evidence:
    """Resolved people or corporate owners on several member companies."""
    member_set = set(members)
    shared: list[tuple[str, set[str]]] = []
    for eid in sorted({e for c in members for e in ctx.company_entities(c)}):
        on = ctx.entities[eid].link_companies() & member_set
        if len(on) >= 2:
            shared.append((eid, on))
    if not shared:
        return Evidence(signal="shared_officers", score=0.0)

    covered = set().union(*(on for _, on in shared))
    coverage = len(covered) / len(members)
    confidence = min(ctx.entities[eid].confidence for eid, _ in shared)
    score = coverage * confidence

    msgs = []
    shared.sort(key=lambda x: (-len(x[1]), x[0]))
    for eid, on in shared[:4]:
        e = ctx.entities[eid]
        variants = len(e.names)
        if e.kind == OfficerKind.INDIVIDUAL:
            dob = f", born {e.dob[1]}-{e.dob[0]:02d}" if e.dob else ""
            spell = (f"; {variants} spellings resolved to one person, confidence "
                     f"{e.confidence:.2f}" if variants > 1 else "")
            roles = sorted(set().union(*(e.companies[c] for c in on)))
            msgs.append(f"{e.display_name}{dob} is {'/'.join(roles)} of {len(on)} of "
                        f"{len(members)} companies{spell}")
        else:
            where = f", registered in {e.place_registered}" if e.place_registered else ""
            reg = f", no. {e.registration_number}" if e.registration_number else ""
            spell = f"; {variants} spellings" if variants > 1 else ""
            msgs.append(f"Corporate owner {e.display_name}{where}{reg} is PSC of {len(on)} of "
                        f"{len(members)} companies{spell}")
    if len(shared) > 4:
        msgs.append(f"{len(shared) - 4} more shared officers")
    return Evidence(signal="shared_officers", score=round(score, 3), messages=msgs,
                    details={"members": sorted(covered),
                             "entities": [eid for eid, _ in shared], "coverage": coverage,
                             "min_confidence": confidence,
                             "corporate": any(ctx.entities[e].kind != OfficerKind.INDIVIDUAL
                                              for e, _ in shared)})


# --------------------------------------------------------------------------- 3 names


def name_theme(members: list[str], ctx: PoolContext) -> Evidence:
    """Names sharing a semantic theme or a token template, scored by lift over the
    pool base rate (see module docstring)."""
    n = len(members)
    lo, hi = ctx.th.name_min_lift, ctx.th.name_full_lift
    best = (0.0, [], {})

    theme_members: dict[str, list[str]] = defaultdict(list)
    words: dict[str, list[str]] = defaultdict(list)
    for c in members:
        for theme in sorted({t for t, _ in ctx.themes_of[c]}):
            theme_members[theme].append(c)
            words[theme].extend(w for t, w in ctx.themes_of[c] if t == theme)
    if theme_members:
        hit_count = len({c for cs in theme_members.values() for c in cs})
        top = max(theme_members, key=lambda t: (len(theme_members[t]), t))
        themes_used = sorted(t for t, cs in theme_members.items() if len(cs) >= 2)
        share = hit_count / n
        # base rate of "any of these themes" in the pool
        base = min(1.0, sum(ctx.theme_base.get(t, 0) for t in themes_used or [top]))
        lift = share / base if base else float("inf")
        if hit_count >= 3:
            s = share * _lift_score(lift, lo, hi)
            if s > best[0]:
                sample = ", ".join(sorted({w.upper() for t in themes_used or [top]
                                           for w in words[t]})[:6])
                label = " and ".join(themes_used or [top])
                best = (s, [f"{hit_count} of {n} names use {label} words ({sample}); "
                            f"pool base rate {_pct(base)}, lift {lift:.0f}x"],
                        {"themes": themes_used or [top], "share": share, "base": base,
                         "lift": lift,
                         "members": sorted({c for t in themes_used or [top]
                                            for c in theme_members[t]})})

    tpl_counts = Counter(ctx.template_of[c] for c in members if ctx.template_of[c])
    for tpl, k in tpl_counts.most_common(2):
        if k < 3:
            break
        share, base = k / n, ctx.template_base.get(tpl, 0)
        lift = share / base if base else float("inf")
        # A template is a generic business word (HOLDINGS, MANAGEMENT, SERVICES): on
        # real data it is ordinary group naming, so it counts far below a theme.
        s = share * _lift_score(lift, lo, hi) * ctx.th.name_template_factor
        if s > best[0]:
            best = (s, [f'{k} of {n} names follow the template "{tpl.upper()}"; '
                        f"pool base rate {_pct(base)}, lift {lift:.0f}x; a generic "
                        f"business word, so counted at {ctx.th.name_template_factor:.0%} of "
                        f"a theme"],
                    {"template": tpl, "share": share, "base": base, "lift": lift,
                     "members": sorted(c for c in members if ctx.template_of[c] == tpl)})
    return Evidence(signal="name_theme", score=round(best[0], 3), messages=best[1],
                    details=best[2])


def theme_concentration(members: list[str], ctx: PoolContext) -> Evidence:
    """Name evidence for a cluster that was FOUND by its theme (a theme block).

    Every member hits the theme by construction, so the share of themed names says
    nothing. What matters is whether more themed names were incorporated in the
    period than the pool's base rate predicts. Reported as signal "name_theme".
    """
    themes = Counter(t for c in members for t in {t for t, _ in ctx.themes_of[c]})
    if not themes:
        return Evidence(signal="name_theme", score=0.0)
    theme, k = max(themes.items(), key=lambda kv: (kv[1], kv[0]))
    dates = [ctx.companies[c].incorporation_date for c in members]
    start, days = min(dates), (max(dates) - min(dates)).days + 1
    in_period = ctx.window_share(start, days) * ctx.n
    base = ctx.theme_base.get(theme, 0.0)
    expected = base * in_period
    lift = k / expected if expected else float("inf")
    tests = ctx.pool_days * max(1, len(ctx.theme_base))
    sig = _significance(k, round(in_period), base, tests=tests)
    score = (k / len(members)) * _lift_score(lift, ctx.th.theme_block_min_lift,
                                              ctx.th.theme_block_full_lift) * sig
    period = f"on {start}" if days == 1 else f"in the {days} days from {start}"
    words = sorted({w.upper() for c in members for t, w in ctx.themes_of[c] if t == theme})
    msg = (f"{k} names using {theme} words ({', '.join(words[:6])}) were incorporated "
           f"{period}; the pool base rate ({_pct(base)}) predicts {expected:.1f} "
           f"(lift {lift:.1f}x). Found by theme, so judged on concentration in time")
    return Evidence(signal="name_theme", score=round(min(1.0, score), 3), messages=[msg],
                    details={"theme": theme, "count": k, "expected": expected, "lift": lift,
                             "mode": "theme_block",
                             "members": sorted(c for c in members
                                               if any(t == theme for t, _ in ctx.themes_of[c]))})


# --------------------------------------------------------------------------- 4 births


def _longest_run(values: list[int]) -> list[int]:
    vals = sorted(set(values))
    best, cur = vals[:1], vals[:1]
    for v in vals[1:]:
        cur = cur + [v] if v == cur[-1] + 1 else [v]
        if len(cur) > len(best):
            best = cur
    return best


def birth_pattern(members: list[str], ctx: PoolContext) -> Evidence:
    """Suspicious regularity in the birth data of DIFFERENT people in the cluster."""
    people = {}
    for c in members:
        for eid in ctx.company_entities(c):
            e = ctx.entities[eid]
            if e.kind == OfficerKind.INDIVIDUAL and e.dob:
                people[eid] = e
    n = len(people)
    if n < 3:
        return Evidence(signal="birth_pattern", score=0.0)
    dobs = {eid: e.dob for eid, e in people.items()}
    found: list[tuple[float, str, dict]] = []

    same = Counter(dobs.values())
    (month, year), k = max(same.items(), key=lambda kv: (kv[1], kv[0][1], kv[0][0]))
    if k >= 3:
        found.append((k / n, f"{k} of {n} different people were born in {year}-{month:02d}",
                      {"pattern": "identical", "count": k,
                       "people": [e for e, d in dobs.items() if d == (month, year)]}))

    run = _longest_run([y * 12 + (m - 1) for m, y in dobs.values()])
    if len(run) >= 3:
        k = sum(1 for m, y in dobs.values() if y * 12 + m - 1 in run)
        a, b = run[0], run[-1]
        found.append((k / n, f"{k} of {n} people born in consecutive months, "
                             f"{a // 12}-{a % 12 + 1:02d} to {b // 12}-{b % 12 + 1:02d}",
                      {"pattern": "sequential_months", "count": k,
                       "people": [e for e, (m, y) in dobs.items() if y * 12 + m - 1 in run]}))

    by_month: dict[int, list[int]] = defaultdict(list)
    for m, y in dobs.values():
        by_month[m].append(y)
    for m, years in sorted(by_month.items()):
        yrun = _longest_run(years)
        if len(yrun) >= 3:
            k = sum(1 for y in years if y in yrun)
            found.append((k / n, f"{k} of {n} people born in month {m:02d} of consecutive "
                                 f"years {yrun[0]} to {yrun[-1]}",
                          {"pattern": "sequential_years", "count": k,
                           "people": [e for e, (mm, y) in dobs.items()
                                      if mm == m and y in yrun]}))

    # Births packed into a short span, compared with the pool's own birth-date spread.
    span = BIRTH_SPAN_MONTHS
    months = sorted(y * 12 + m - 1 for m, y in dobs.values())
    best_k, best_start = 0, months[0]
    for start in months:
        k = sum(1 for v in months if start <= v < start + span)
        if k > best_k:
            best_k, best_start = k, start
    if best_k >= 3 and ctx.n_people:
        in_span = range(best_start, best_start + span)
        p = sum(ctx.dob_month_counts[v] for v in in_span) / ctx.n_people
        sig = _significance(best_k, n, p, tests=n)
        if sig > 0:
            end = best_start + span - 1
            found.append(((best_k / n) * sig,
                          f"{best_k} of {n} people born within {span} months "
                          f"({best_start // 12}-{best_start % 12 + 1:02d} to "
                          f"{end // 12}-{end % 12 + 1:02d}); that span holds {_pct(p)} of "
                          f"people in the pool",
                          {"pattern": "birth_span", "count": best_k, "pool_share": p,
                           "people": [e for e, (m, y) in dobs.items()
                                      if y * 12 + m - 1 in in_span]}))

    ages = {e: ctx.ref_year - y for e, (_, y) in dobs.items()}
    odd = sorted(a for a in ages.values() if a >= 90 or a < 18)
    if len(odd) >= 2:
        found.append((len(odd) / n, f"{len(odd)} of {n} people have implausible ages "
                                    f"({', '.join(str(a) for a in odd[:5])})",
                      {"pattern": "implausible_age", "count": len(odd),
                       "people": [e for e, a in ages.items() if a >= 90 or a < 18]}))
    if not found:
        return Evidence(signal="birth_pattern", score=0.0)
    # The span pattern is a catch-all; drop it when a specific pattern explains as many.
    specific = max((f[2]["count"] for f in found if f[2]["pattern"] != "birth_span"), default=0)
    found = [f for f in found if f[2]["pattern"] != "birth_span" or f[2]["count"] > specific]
    found.sort(key=lambda f: -f[0])
    score, _, details = found[0]
    # Companies backed by the people in the reported patterns.
    pattern_people = {e for f in found[:2] for e in f[2]["people"]}
    support = sorted(c for c in members if ctx.company_entities(c) & pattern_people)
    details = {k: v for k, v in details.items() if k != "people"}
    return Evidence(signal="birth_pattern", score=round(min(1.0, score), 3),
                    messages=[f[1] for f in found[:2]],
                    details={**details, "people": n, "members": support})


# --------------------------------------------------------------------------- 5 address


def shared_address(members: list[str], ctx: PoolContext) -> Evidence:
    """Shared registered office or correspondence address. Formation-agent and
    virtual-office addresses (the busiest in the pool) are down-weighted."""
    n = len(members)
    groups = Counter(ctx.group_of[c] for c in members)
    msgs, score, details = [], 0.0, {}
    support: set[str] = set()
    for gid, k in groups.most_common(2):
        if k < 2:
            break
        g = ctx.address_groups[gid]
        share = k / n
        s = share * (ctx.th.formation_agent_weight if g.high_volume else 1.0)
        spellings = len({ctx.companies[c].registered_office_address.one_line() for c in members
                         if ctx.group_of[c] == gid})
        msg = f"{k} of {n} companies share registered office {g.display}"
        if spellings > 1:
            msg += f" (written {spellings} different ways, normalised)"
        if g.high_volume:
            msg += (f"; this address hosts {len(g.companies)} companies in the pool "
                    f"(rank {ctx.address_rank[gid]}), likely a formation agent, so it counts "
                    f"for little")
        msgs.append(msg)
        score = max(score, s)
        details.setdefault("addresses", []).append(
            {"address": g.display, "count": k, "high_volume": g.high_volume})
        if not g.high_volume:  # an agent address does not tie a company to the cluster
            support.update(c for c in members if ctx.group_of[c] == gid)
    # Two addresses that together cover the cluster (a ring spread over two offices).
    pair = [(g, k) for g, k in groups.most_common(2)
            if k >= 2 and not ctx.address_groups[g].high_volume]
    if len(pair) == 2:
        score = max(score, 0.9 * (pair[0][1] + pair[1][1]) / n)

    member_set = set(members)
    for key, companies in sorted(ctx.corr_companies.items(), key=lambda kv: -len(kv[1])):
        on = companies & member_set
        if len(on) < 3 or len(ctx.corr_entities[key]) > ctx.th.shared_address_max_people:
            continue
        # Different people sharing an address: ignore the companies explained by the one
        # person who uses it most (their own home is not a shared address).
        usage = {e: cs & member_set for e, cs in ctx.corr_usage[key].items() if cs & member_set}
        top = max(usage, key=lambda e: (len(usage[e]), e))
        # People sharing the top person's surname at one address are a household.
        household = _surname(ctx.entities[top].display_name)
        others = set().union(set(), *(cs for e, cs in usage.items()
                                      if e != top
                                      and _surname(ctx.entities[e].display_name) != household))
        if len(others) < 3:
            continue
        if any(ctx.address_of[c].building_key == key for c in on):
            continue  # already reported as the registered office
        msgs.append(f"officers of {len(on)} of {n} companies give the correspondence address "
                    f"{ctx.corr_display[key]}")
        score = max(score, 0.8 * len(on) / n)
        support |= on
        break
    details["members"] = sorted(support) if score > 0 else []
    return Evidence(signal="shared_address", score=round(min(1.0, score), 3), messages=msgs,
                    details=details)


def _surname(name: str) -> str:
    return name.split(",")[0].strip().lower()


# --------------------------------------------------------------------------- 6 SIC


def sic_homogeneity(members: list[str], ctx: PoolContext) -> Evidence:
    """Identical SIC codes across the cluster. Weak: keep its weight low."""
    codes = Counter(tuple(sorted(ctx.companies[c].sic_codes)) for c in members)
    key, k = codes.most_common(1)[0]
    n = len(members)
    if k < 3 or not key:
        return Evidence(signal="sic_homogeneity", score=0.0)
    share, base = k / n, ctx.sic_count[key] / ctx.n
    generic = all(code in GENERIC_SIC for code in key)
    score = _excess(share, base) * (1.0 if generic else 0.6)
    label = "generic " if generic else ""
    return Evidence(signal="sic_homogeneity", score=round(score, 3),
                    messages=[f"{k} of {n} companies have the identical {label}SIC code "
                              f"{'+'.join(key)} (pool share {_pct(base)})"],
                    details={"sic": list(key), "share": share, "base": base,
                             "members": sorted(c for c in members
                                               if tuple(sorted(ctx.companies[c].sic_codes))
                                               == key)})


# --------------------------------------------------------------------------- 7 legit group

UK_REGISTRIES = frozenset({"england and wales", "england", "wales", "scotland",
                           "northern ireland", "united kingdom", "uk", "great britain", "gb",
                           "companies house", "uk register of companies",
                           "uk companies house", "registrar of companies for england and wales",
                           "registrar of companies for scotland",
                           "registrar of companies for northern ireland"})
_UK_WORDS = re.compile(r"\b(england|wales|scotland|northern ireland|united kingdom|"
                       r"companies house)\b")


def _norm_place(place: str) -> str:
    p = place.lower().replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", p).split())


def _stem_key(token: str) -> str:
    """Brand stem for matching: QUENBERRYS, QUENBERRY'S and QUENBERRY agree."""
    t = token.lower().replace("’", "'")
    if t.endswith("'s"):
        t = t[:-2]
    elif t.endswith("s") and not t.endswith("ss") and len(t) > 4:
        t = t[:-1]
    return t


def brand_stem(name: str) -> str:
    """The first word of a company name as a brand stem, or "" when it is a generic
    business word (HOLDINGS, UK, GLOBAL) that cannot identify a brand."""
    stem = _stem_key((name_tokens(name) or [""])[0])
    if not stem or stem in GENERIC_TOKENS or f"{stem}s" in GENERIC_TOKENS:
        return ""
    return stem


def _uk_registered(place: str | None, reg: str | None) -> bool:
    """Real filings spell the UK registry many ways ("Uk Register Of Companies",
    "Companies House", "England & Wales"). A bare "Register of Companies" is
    ambiguous (other countries use it), so there the registration number decides."""
    if place:
        p = _norm_place(place)
        if p in UK_REGISTRIES or (_UK_WORDS.search(p) and "new south wales" not in p):
            return True
    return bool(reg) and (reg.isdigit() and len(reg) == 8 or reg[:2] in {"SC", "NI", "OC"})


def _older_brand_company(members: list[str], stem: str, ctx: PoolContext) -> list[str]:
    """Older companies in a linking officer's appointment history that carry the
    brand word, were incorporated more than legit_older_company_days before the
    newest member, and have filed accounts that are not dormant."""
    newest = max(ctx.companies[c].incorporation_date for c in members)
    found: list[str] = []
    for eid in ctx.linking_entities(members):
        hist, fetched = ctx.appointment_history(eid)
        if not fetched:
            continue
        for cn in sorted(hist):
            prof = ctx.profiles.get(cn)
            if (cn in ctx.companies or prof is None or prof.incorporation_date is None
                    or brand_stem(prof.name or hist[cn].company_name) != stem):
                continue
            if ((newest - prof.incorporation_date).days > ctx.th.legit_older_company_days
                    and prof.has_filed_accounts):
                who = ("person" if ctx.entities[eid].kind == OfficerKind.INDIVIDUAL
                       else "owner")
                text = (f"older company {prof.name} (incorporated in "
                        f"{prof.incorporation_date.year}, {prof.last_accounts_type} accounts "
                        f"filed) under the same {who}")
                if text not in found:
                    found.append(text)
    return found


def legitimate_group(members: list[str], ctx: PoolContext) -> Evidence:
    """Signs of an ordinary family or corporate group. Carries a NEGATIVE weight: it
    lowers the score and never clears a cluster, because a ring can mimic a group.

    Fires when most names share a brand stem that matches a director's surname, a
    UK-registered corporate parent that is PSC of the members, or an older company
    with filed accounts in a linking officer's appointment history (more than a
    year older than the newest member). A shared brand word on its own never
    counts: a ring can name its companies alike. It is stronger when
    the same few real people direct the members (rather than one fresh nominee per
    company) and when SIC codes are specific rather than generic.
    """
    n = len(members)
    stems = Counter(_stem_key((name_tokens(ctx.companies[c].name) or [""])[0])
                    for c in members)
    stem, k = stems.most_common(1)[0]
    if not stem or k / n < 0.6 or stem in GENERIC_TOKENS or f"{stem}s" in GENERIC_TOKENS:
        return Evidence(signal="legitimate_group", score=0.0)

    member_set = set(members)
    directors: dict[str, set[str]] = defaultdict(set)   # person -> companies directed
    surname_match: list[str] = []
    parent_match: list[str] = []
    for c in members:
        for eid in ctx.company_entities(c):
            e = ctx.entities[eid]
            if e.kind == OfficerKind.INDIVIDUAL:
                if "director" in e.companies.get(c, set()):
                    directors[eid].add(c)
                surname = _stem_key(_surname(e.display_name).split()[0])
                if surname == stem and e.display_name not in surname_match:
                    surname_match.append(e.display_name)
            elif ("psc" in e.companies.get(c, set())
                  and _stem_key((name_tokens(e.display_name) or [""])[0]) == stem
                  and _uk_registered(e.place_registered, e.registration_number)
                  and len(e.link_companies() & member_set) >= 2
                  and e.display_name not in parent_match):
                parent_match.append(e.display_name)
    older_match = _older_brand_company(members, stem, ctx)
    if not surname_match and not parent_match and not older_match:
        return Evidence(signal="legitimate_group", score=0.0)

    matched = []
    if surname_match:
        matched.append(f"director {surname_match[0]}")
    if parent_match:
        matched.append(f"UK-registered parent {parent_match[0]}")
    if older_match:
        matched.append(older_match[0])
    msgs = [f"{k} of {n} names share the stem {stem.upper()}, which matches "
            + " and ".join(matched)]
    score = 0.4

    top = sorted(directors.values(), key=len, reverse=True)[:3]
    covered = set().union(set(), *top)
    one_off = sum(1 for cs in directors.values() if len(cs) == 1)
    few_people = (top and len(covered) / n >= 0.8 and len(top[0]) / n >= 0.6
                  and one_off <= 0.3 * n)
    if few_people:
        score += 0.35
        who = "person directs" if len(top) == 1 else f"{len(top)} people direct"
        msgs.append(f"the same {who} {len(covered)} of {n} companies "
                    f"(not a fresh nominee per company)")
    elif directors:
        msgs.append(f"{one_off} of {len(directors)} directors appear on only one company, "
                    f"which looks less like a family group")

    specific = sum(1 for c in members
                   if ctx.companies[c].sic_codes
                   and not any(code in GENERIC_SIC for code in ctx.companies[c].sic_codes))
    if specific / n >= 0.6:
        score += 0.25
        codes = Counter(code for c in members for code in ctx.companies[c].sic_codes)
        msgs.append(f"{specific} of {n} have specific SIC codes "
                    f"({', '.join(code for code, _ in codes.most_common(2))})")
    msgs.append("looks like a legitimate group, so the score is lowered; not cleared, "
                "because a ring can imitate a group")
    return Evidence(signal="legitimate_group", score=round(min(1.0, score), 3), messages=msgs,
                    details={"stem": stem, "surname_match": surname_match,
                             "parent_match": parent_match, "few_people": bool(few_people),
                             "specific_sic_share": specific / n})


SIGNAL_FUNCTIONS = {
    "incorporation_burst": incorporation_burst,
    "shared_officers": shared_officers,
    "name_theme": name_theme,
    "birth_pattern": birth_pattern,
    "shared_address": shared_address,
    "sic_homogeneity": sic_homogeneity,
    "legitimate_group": legitimate_group,
}
