"""Planted fraud ring patterns at three difficulty levels.

easy    same day, one exact address, landmark names on one template,
        patterned nominee birth data, one generic SIC code.
medium  spread over 2 to 3 days, two addresses written inconsistently, names
        mixing two themes, a shared controller whose name is abbreviated in
        some filings, sometimes a shared corporate owner.
hard    exactly two planted features, with noise: abbreviated names, address
        variants, features present on only most of the members.

Whatever a ring does not plant is generated the way benign companies are, so
that nothing except the planted features separates ring members from the pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from ringdetect.models import Address, OfficerRole
from ringdetect.synth import vocab
from ringdetect.synth.generator import DraftCompany, FormationAgent, Person, PoolBuilder

HARD_FEATURE_POOL = ["shared_address", "shared_officers", "corporate_psc", "name_theme",
                     "birth_pattern", "incorporation_burst"]
EASY_TEMPLATES = ["HOLDINGS", "TRADING", "VENTURES", "GLOBAL", "CAPITAL"]
MEDIUM_TEMPLATES = ["HOLDINGS", "TRADING", "VENTURES", "GLOBAL", "CAPITAL", "SOLUTIONS",
                    "ENTERPRISES", "INTERNATIONAL", "CONSULTING", "LOGISTICS"]


@dataclass
class RingDraft:
    ring_id: str
    difficulty: str
    features: list[str]
    keys: list[str] = field(default_factory=list)
    notes: dict = field(default_factory=dict)


def _difficulty_counts(n: int, mix: dict[str, float]) -> dict[str, int]:
    """Largest-remainder rounding so counts sum to n."""
    raw = {k: n * v for k, v in mix.items()}
    counts = {k: int(v) for k, v in raw.items()}
    shortfall = n - sum(counts.values())
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[:shortfall]:
        counts[k] += 1
    return counts


def plant_rings(b: PoolBuilder, lexicon: dict[str, list[str]],
                agents: list[FormationAgent]) -> list[RingDraft]:
    counts = _difficulty_counts(b.cfg.n_rings, b.cfg.difficulty_mix)
    plan = [d for d in ("easy", "medium", "hard") for _ in range(counts.get(d, 0))]
    big = set(b.rng.sample(range(len(plan)), k=min(b.cfg.long_tail_rings, len(plan))))
    rings = []
    for i, difficulty in enumerate(plan):
        sizes = b.cfg.long_tail_size if i in big else b.cfg.ring_size
        size = b.rng.randint(sizes.min, sizes.max)
        rings.append(_plant(b, f"R{i + 1:02d}", difficulty, size, lexicon, agents))
    return rings


def _features_for(b: PoolBuilder, difficulty: str) -> list[str]:
    rng = b.rng
    if difficulty == "easy":
        f = ["incorporation_burst", "shared_address", "name_theme", "birth_pattern",
             "sic_homogeneity"]
        if rng.random() < 0.5:
            f.append("corporate_psc")
        if rng.random() < 0.5:
            f.append("shared_officers")
        return f
    if difficulty == "medium":
        f = ["incorporation_burst", "shared_address", "name_theme", "shared_officers"]
        for feat, p in (("birth_pattern", 0.5), ("corporate_psc", 0.4), ("sic_homogeneity", 0.5)):
            if rng.random() < p:
                f.append(feat)
        return f
    return rng.sample(HARD_FEATURE_POOL, k=2)


def _theme_words(b: PoolBuilder, theme: str, lexicon: dict[str, list[str]], n: int,
                 heldout_share: float) -> list[str]:
    """Draw n theme words, a share of them from the held-out list; refill when exhausted."""
    sources = {"known": list(lexicon.get(theme, [])),
               "held": list(vocab.HELDOUT_THEME_WORDS.get(theme, []))}
    pools: dict[str, list[str]] = {"known": [], "held": []}
    words = []
    for _ in range(n):
        kind = "held" if b.rng.random() < heldout_share else "known"
        if not sources[kind]:
            kind = "known" if kind == "held" else "held"
        if not pools[kind]:
            pools[kind] = list(sources[kind])
            b.rng.shuffle(pools[kind])
        words.append(pools[kind].pop())
    return words


def _ring_names(b: PoolBuilder, difficulty: str, size: int, lexicon: dict[str, list[str]],
                notes: dict) -> tuple[list[str], list[str | None]]:
    """Themed names plus the industry word each name implies (for a plausible SIC code)."""
    rng = b.rng
    if difficulty == "easy":
        themes, templates, heldout = ["landmarks"], [rng.choice(EASY_TEMPLATES)], 0.15
    elif difficulty == "medium":
        themes = rng.sample(sorted(lexicon), k=2)
        templates, heldout = rng.sample(MEDIUM_TEMPLATES, k=2), 0.25
    else:
        themes, templates, heldout = [rng.choice(sorted(lexicon))], [], 0.4
    notes["themes"] = themes

    names: list[str] = []
    industries: list[str | None] = []
    pools = {t: _theme_words(b, t, lexicon, size * 2, heldout) for t in themes}
    attempts = 0
    while len(names) < size:
        attempts += 1
        if attempts > 500:
            raise RuntimeError("could not name ring companies")
        theme = themes[len(names) % len(themes)]
        if not pools[theme]:
            pools[theme] = _theme_words(b, theme, lexicon, size, 1.0)
        word = pools[theme].pop()
        if templates:
            tail = rng.choice(templates)
            stem = f"{word} {tail}"
        else:  # hard: theme only, varied benign-looking templates
            tail = rng.choice([rng.choice(list(vocab.INDUSTRIES)), rng.choice(vocab.GENERIC_WORDS),
                               None])
            stem = f"{word} {tail}" if tail else f"{rng.choice(vocab.ADJECTIVES)} {word}"
        name = f"{stem} {b.legal_suffix()}"
        if b.claim_name(name):
            names.append(name)
            industries.append(tail if tail in vocab.INDUSTRIES else None)
    return names, industries


def _birth_dates(b: PoolBuilder, n: int, difficulty: str, notes: dict) -> list[tuple[int, int]]:
    rng = b.rng
    kinds = {"easy": ["identical", "sequential_months"],
             "medium": ["sequential_months", "sequential_years", "identical"],
             "hard": ["identical", "sequential_months", "sequential_years", "implausible_age"]}
    kind = rng.choice(kinds[difficulty])
    notes["birth_pattern"] = kind
    base_year = b.ref_year - rng.randint(25, 55)
    if kind == "identical":
        month = rng.randint(1, 12)
        dobs = [(month, base_year)] * n
    elif kind == "sequential_months":
        start = rng.randint(1, max(1, 13 - n))
        dobs = [((start + i - 1) % 12 + 1, base_year + (start + i - 1) // 12) for i in range(n)]
    elif kind == "sequential_years":
        month = rng.randint(1, 12)
        dobs = [(month, base_year - i) for i in range(n)]
    else:  # ages over 92, several of them in one small cluster
        dobs = [(rng.randint(1, 12), b.ref_year - rng.randint(93, 101)) for _ in range(n)]
    if difficulty == "hard" and n >= 5:  # noise: one or two members off-pattern
        for idx in rng.sample(range(n), k=rng.choice([1, 2])):
            dobs[idx] = b.dob()
    return dobs


def _plant(b: PoolBuilder, ring_id: str, difficulty: str, size: int,
           lexicon: dict[str, list[str]], agents: list[FormationAgent]) -> RingDraft:
    rng = b.rng
    features = _features_for(b, difficulty)
    ring = RingDraft(ring_id=ring_id, difficulty=difficulty, features=features)
    has = set(features).__contains__
    noisy = difficulty != "easy"
    # On hard rings each feature covers only most members.
    coverage = {"easy": 1.0, "medium": 0.85, "hard": 0.75}[difficulty]

    def covers(i: int) -> bool:
        return i < 2 or rng.random() < coverage  # the first two always carry it

    # --- dates
    if has("incorporation_burst"):
        span = {"easy": 1, "medium": rng.choice([2, 3]), "hard": rng.choice([1, 2])}[difficulty]
        span = min(span, len(b.days))
        start = rng.choice(b.days[: len(b.days) - span + 1])
        days = [start + timedelta(days=d) for d in range(span)]
        dates = [rng.choice(days) for _ in range(size)]
        dates[0] = start
    else:
        dates = [b.random_day() for _ in range(size)]

    # --- names
    if has("name_theme"):
        names, industries = _ring_names(b, difficulty, size, lexicon, ring.notes)
    else:
        pairs = [b.benign_name() for _ in range(size)]
        names, industries = [p[0] for p in pairs], [p[1] for p in pairs]

    # --- addresses
    ring_addresses: list[Address] = []
    if has("shared_address"):
        n_addr = 2 if difficulty == "medium" else 1
        ring_addresses = [b.new_address(rng.choice(["residential", "office"]))
                          for _ in range(n_addr)]
        ring.notes["addresses"] = [a.one_line() for a in ring_addresses]

    def address_for(i: int) -> Address:
        if ring_addresses and covers(i):
            base = ring_addresses[i % len(ring_addresses)]
            return b.address_variant(base) if noisy and rng.random() < 0.5 else base
        if rng.random() < b.cfg.formation_agent_share:
            return rng.choices(agents, weights=[a.weight for a in agents])[0].address
        return b.new_address("office" if rng.random() < 0.3 else "residential")

    # --- SIC
    ring_sic = [b.weighted(vocab.GENERIC_SIC)]

    def sic_for(i: int) -> list[str]:
        if has("sic_homogeneity") and (difficulty == "easy" or rng.random() < 0.8):
            return list(ring_sic)
        return b.sic_for(industries[i])

    # --- people
    controllers: list[Person] = []
    if has("shared_officers"):
        controllers = [b.new_person() for _ in range(1 if difficulty != "medium"
                                                     else rng.choice([1, 2]))]
        for ctrl in controllers:
            b.history_role[ctrl.pid] = "ring_controller"
    nominee_dobs = _birth_dates(b, size, difficulty, ring.notes) if has("birth_pattern") else []
    shared_nationality = b.weighted(vocab.NATIONALITIES) if difficulty == "easy" else None

    shell = None
    if has("corporate_psc"):
        if rng.random() < 0.7:
            place = rng.choice(vocab.FOREIGN_REGISTRIES)
            stem = f"{rng.choice(vocab.ADJECTIVES)} {rng.choice(vocab.NOUNS)}"
            name = f"{stem} {rng.choice(['HOLDINGS LTD', 'INVESTMENTS LIMITED', 'GROUP INC'])}"
        else:
            place = "England and Wales"
            name = f"{rng.choice(vocab.NOUNS)} {rng.choice(vocab.GENERIC_WORDS)} LIMITED"
        shell = b.new_entity(name, place=place)
        ring.notes["corporate_psc"] = name

    variant_prob = {"easy": 0.0, "medium": 0.4, "hard": 0.5}[difficulty]

    for i in range(size):
        address = address_for(i)
        c: DraftCompany = b.new_company(names[i], dates[i], sic_for(i), address)
        ring.keys.append(c.key)
        directors: list[Person] = []

        for ctrl in controllers:
            if covers(i):
                corr = ctrl.home if not noisy or rng.random() < 0.6 else address
                b.appoint_person(c, ctrl, OfficerRole.DIRECTOR, corr=corr,
                                 variant_prob=variant_prob)
                directors.append(ctrl)
        if nominee_dobs:
            month, year = nominee_dobs[i]
            overrides = {"dob_month": month, "dob_year": year}
            if shared_nationality:
                overrides["nationality"] = shared_nationality
            nominee = b.new_person(**overrides)
            b.history_role[nominee.pid] = "ring_nominee"
            b.appoint_person(c, nominee, OfficerRole.DIRECTOR, corr=address)
            directors.append(nominee)
        if not directors:  # nothing planted on people: look like a benign company
            p = b.pick_person()
            b.appoint_person(c, p, OfficerRole.DIRECTOR,
                             corr=address if rng.random() < 0.5 else p.home)
            directors.append(p)

        if shell and covers(i):
            shell_name = shell.name
            if noisy and rng.random() < 0.3:  # filings disagree on the legal suffix
                shell_name = (shell_name.replace("LIMITED", "LTD") if "LIMITED" in shell_name
                              else shell_name.replace("LTD", "LIMITED"))
            b.appoint_entity(c, shell, OfficerRole.PSC, name=shell_name,
                             drop_reg=noisy and rng.random() < 0.2)
        else:
            for j, p in enumerate(directors):
                if j == 0 or rng.random() < 0.6:
                    b.appoint_person(c, p, OfficerRole.PSC, corr=p.home, variant_prob=0.05)

    return ring
