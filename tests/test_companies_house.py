"""Companies House client against a mocked transport: no network, no API key."""

import base64
from datetime import date

import httpx
import pytest

from ringdetect.fetch.cache import JsonCache
from ringdetect.fetch.companies_house import (
    ApiKeyMissing,
    CompaniesHouseClient,
    RateLimiter,
    fetch_pool,
    officer_from_item,
    plan_fetch,
    psc_from_item,
    read_api_key,
)
from ringdetect.models import OfficerKind, OfficerRole

SEARCH_ITEM = {
    "company_name": "NILE TRADING LTD", "company_number": "16000001",
    "company_status": "active", "company_type": "ltd", "date_of_creation": "2026-11-03",
    "sic_codes": ["82990"], "kind": "search-results#company",
    "registered_office_address": {"address_line_1": "22 Station Street", "locality": "Leeds",
                                  "postal_code": "LS1 4AB", "country": "England"},
}
OFFICER = {
    "name": "STONE, Hao", "officer_role": "director", "appointed_on": "2026-11-03",
    "date_of_birth": {"month": 6, "year": 1979}, "nationality": "British",
    "country_of_residence": "England",
    "address": {"premises": "4", "address_line_1": "Elm Road", "postal_code": "LS1 4AB"},
    "links": {"self": "/company/16000001/appointments/AbC123",
              "officer": {"appointments": "/officers/XyZ987/appointments"}},
}
CORP_OFFICER = {
    "name": "AGENT SECRETARIES LIMITED", "officer_role": "corporate-secretary",
    "appointed_on": "2026-11-03",
    "identification": {"identification_type": "uk-limited-company",
                       "registration_number": "01234567", "place_registered": "England"},
    "address": {"address_line_1": "1 Agent Way", "postal_code": "N1 1AA"},
    "links": {"self": "/company/16000001/appointments/Def456"},
}
PSC_IND = {
    "kind": "individual-person-with-significant-control", "name": "Mr Hao Stone",
    "name_elements": {"title": "Mr", "forename": "Hao", "surname": "STONE"},
    "date_of_birth": {"month": 6, "year": 1979}, "notified_on": "2026-11-03",
    "nationality": "British", "address": {"address_line_1": "Elm Road"},
    "natures_of_control": ["ownership-of-shares-75-to-100-percent"],
    "links": {"self": "/company/16000001/persons-with-significant-control/individual/P1"},
}
PSC_CORP = {
    "kind": "corporate-entity-person-with-significant-control",
    "name": "SOUTHERN HARBOUR INVESTMENTS LIMITED", "notified_on": "2026-11-03",
    "identification": {"registration_number": "9E56LLX",
                       "country_registered": "United Arab Emirates"},
    "links": {"self": "/company/16000001/persons-with-significant-control/corporate-entity/P2"},
}
PSC_SECRET = {"kind": "super-secure-person-with-significant-control",
              "description": "super-secure-persons-with-significant-control"}


def _appt(number, name, day):
    return {"appointed_on": day, "officer_role": "director", "name": "STONE, Hao",
            "appointed_to": {"company_number": number, "company_name": name,
                             "company_status": "active"}}


APPOINTMENTS = [_appt(f"{16000001 + i}", "NILE TRADING LTD", "2026-11-03") for i in range(3)] + [
    _appt("01111111", "NILE HOLDINGS LIMITED", "2010-02-01"),
    _appt("02222222", "UNRELATED BAKERY LTD", "2015-06-01")]
OLD_PROFILE = {"company_number": "01111111", "company_name": "NILE HOLDINGS LIMITED",
               "company_status": "active", "date_of_creation": "2010-02-01",
               "accounts": {"last_accounts": {"made_up_to": "2025-12-31", "type": "full"}}}


class FakeApi:
    """Serves documented response shapes and records every request."""

    def __init__(self, companies=1, psc_status=200, fail_first=None):
        self.calls: list[httpx.Request] = []
        self.companies = companies
        self.psc_status = psc_status
        self.fail_first = list(fail_first or [])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.fail_first:
            return httpx.Response(self.fail_first.pop(0))
        path = request.url.path
        if path == "/advanced-search/companies":
            items = [{**SEARCH_ITEM, "company_number": f"{16000001 + i}"}
                     for i in range(self.companies)]
            return httpx.Response(200, json={"hits": str(len(items)), "items": items,
                                             "kind": "search#advanced-search"})
        if path.endswith("/officers"):
            return httpx.Response(200, json={"items": [OFFICER, CORP_OFFICER],
                                             "total_results": 2, "kind": "officer-list"})
        if path == "/officers/XyZ987/appointments":
            return httpx.Response(200, json={"items": APPOINTMENTS, "total_results": 5,
                                             "items_per_page": 50, "start_index": 0})
        if path == "/company/01111111":
            return httpx.Response(200, json=OLD_PROFILE)
        if path.endswith("/persons-with-significant-control"):
            if self.psc_status == 404:
                return httpx.Response(404, json={"errors": []})
            return httpx.Response(200, json={"items": [PSC_IND, PSC_CORP, PSC_SECRET],
                                             "total_results": 3})
        return httpx.Response(404)


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def client(tmp_path, api, limiter=None, clock=None):
    clock = clock or FakeClock()
    limiter = limiter or RateLimiter(550, 300, clock=clock, sleep=clock.sleep)
    return CompaniesHouseClient("test-key", JsonCache(tmp_path / "cache"), limiter,
                                transport=httpx.MockTransport(api), sleep=clock.sleep)


def test_auth_is_basic_with_key_as_username_and_empty_password(tmp_path):
    api = FakeApi()
    c = client(tmp_path, api)
    c.officers("16000001")
    expected = "Basic " + base64.b64encode(b"test-key:").decode()
    assert api.calls[0].headers["authorization"] == expected


def test_search_params_and_plan(tmp_path):
    api = FakeApi(companies=3)
    c = client(tmp_path, api)
    plan, items = plan_fetch(c, date(2026, 11, 3), date(2026, 11, 3), ["ltd"])
    q = api.calls[0].url.params
    assert (q["incorporated_from"], q["incorporated_to"]) == ("2026-11-03", "2026-11-03")
    assert q["company_type"] == "ltd" and q["size"] == "5000" and q["start_index"] == "0"
    assert plan.companies == 3 and plan.search_requests == 1
    assert plan.detail_requests == 6 and plan.cached_details == 0   # officers + PSC each
    assert len(api.calls) == 1                                      # planning fetched nothing else


def test_fetch_maps_records_and_caches_everything(tmp_path):
    api = FakeApi(companies=2)
    c = client(tmp_path, api)
    _, items = plan_fetch(c, date(2026, 11, 3), date(2026, 11, 3), ["ltd"])
    ds, skipped = fetch_pool(c, items)
    assert len(ds.companies) == 2 and ds.source == "companies_house"
    assert len(ds.officers) == 2 * 4 and skipped["super_secure_or_unnamed_psc"] == 2
    psc_q = next(r for r in api.calls if "significant" in r.url.path).url.params
    assert psc_q["register_view"] == "false" and psc_q["items_per_page"] == "100"
    n = len(api.calls)
    plan, _ = plan_fetch(c, date(2026, 11, 3), date(2026, 11, 3), ["ltd"])
    fetch_pool(c, items)
    assert len(api.calls) == n                     # second run is served from the cache
    assert plan.detail_requests == 0 and plan.cached_details == 4


def test_psc_404_is_cached_as_empty(tmp_path):
    api = FakeApi(psc_status=404)
    c = client(tmp_path, api)
    assert c.pscs("16000001") == []
    assert c.pscs("16000001") == [] and len(api.calls) == 1


def test_429_waits_out_the_window_then_retries(tmp_path):
    clock = FakeClock()
    api = FakeApi(fail_first=[429])
    c = client(tmp_path, api, clock=clock)
    assert len(c.officers("16000001")) == 2
    assert 300 in clock.slept and c.stats.status == {429: 1, 200: 1}


def test_server_errors_are_retried_and_401_is_fatal(tmp_path):
    api = FakeApi(fail_first=[503, 502])
    c = client(tmp_path, api)
    assert len(c.officers("16000001")) == 2 and len(api.calls) == 3
    with pytest.raises(PermissionError):
        client(tmp_path / "b", FakeApi(fail_first=[401])).officers("16000002")


def test_rate_limiter_never_exceeds_the_window():
    clock = FakeClock()
    lim = RateLimiter(3, 300, clock=clock, sleep=clock.sleep)
    for _ in range(7):
        lim.acquire()
    stamps = list(lim.sent)
    assert all(b - a >= 300 for a, b in zip(stamps, stamps[3:], strict=False))
    assert clock.slept  # had to wait


def test_officer_and_psc_mapping():
    o = officer_from_item("16000001", OFFICER, 0)
    assert (o.name, o.role, o.officer_kind) == ("STONE, Hao", OfficerRole.DIRECTOR,
                                                OfficerKind.INDIVIDUAL)
    assert (o.dob_month, o.dob_year, o.source_officer_id) == (6, 1979, "XyZ987")
    assert o.officer_id == "16000001:off:AbC123"
    sec = officer_from_item("16000001", CORP_OFFICER, 1)
    assert sec.role == OfficerRole.SECRETARY and sec.officer_kind == OfficerKind.CORPORATE
    assert sec.registration_number == "01234567"
    p = psc_from_item("16000001", PSC_IND, 0)
    assert p.name == "STONE, Hao" and p.role == OfficerRole.PSC   # same format as officers
    corp = psc_from_item("16000001", PSC_CORP, 1)
    assert corp.officer_kind == OfficerKind.CORPORATE
    assert corp.place_registered == "United Arab Emirates"
    assert psc_from_item("16000001", PSC_SECRET, 2) is None


def test_api_key_from_env_file_and_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("COMPANIES_HOUSE_API_KEY", raising=False)
    env = tmp_path / ".env"
    with pytest.raises(ApiKeyMissing):
        read_api_key(env)
    env.write_text('COMPANIES_HOUSE_API_KEY="abc-123"\nANTHROPIC_API_KEY=\n')
    assert read_api_key(env) == "abc-123"


def test_calibration_separates_planted_names_from_chance():
    from ringdetect.calibrate import name_lift_null
    from ringdetect.config import load_config
    from ringdetect.normalize.names import build_theme_index, load_lexicon
    from ringdetect.synth.generator import generate

    cfg = load_config()
    lex = load_lexicon(cfg.paths.theme_lexicon)
    synth = cfg.synth.model_copy(update={"n_companies": 2000, "n_rings": 8,
                                         "long_tail_rings": 0})
    ds, _ = generate(synth, 5, lex)
    r = name_lift_null(ds, cfg, build_theme_index(lex))
    at = r["share_firing_at"][5]
    assert at["observed"] > at["chance"]              # planted themes beat shuffled names
    assert r["proposed"]["name_min_lift"] >= cfg.thresholds.name_min_lift
    assert r["proposed"]["name_full_lift"] >= 2 * r["proposed"]["name_min_lift"]


def test_real_thresholds_apply_to_real_data_only():
    from ringdetect.config import load_config

    cfg = load_config()
    cfg.real_thresholds = {"name_min_lift": 13.0}
    assert cfg.for_real_data().thresholds.name_min_lift == 13.0
    assert cfg.thresholds.name_min_lift == 5.0
    cfg.real_thresholds = {"no_such_threshold": 1.0}
    with pytest.raises(ValueError):
        cfg.for_real_data()


def test_histories_for_linking_officers_and_brand_profiles(tmp_path):
    from ringdetect.config import load_config
    from ringdetect.detect.pipeline import candidate_groups
    from ringdetect.features.graph import PoolContext
    from ringdetect.fetch.history import fetch_histories, history_targets
    from ringdetect.io import load_dataset, save_dataset, save_histories
    from ringdetect.normalize.names import build_theme_index, load_lexicon

    api = FakeApi(companies=3)
    c = client(tmp_path, api)
    _, items = plan_fetch(c, date(2026, 11, 3), date(2026, 11, 3), ["ltd"])
    ds, _ = fetch_pool(c, items)
    cfg = load_config().for_real_data()
    ctx = PoolContext(ds, cfg.thresholds, build_theme_index(load_lexicon(
        cfg.paths.theme_lexicon)))
    groups = [list(m) for m in candidate_groups(ctx, cfg)]
    assert history_targets(ctx, groups) == ["XyZ987"]   # the one officer who links them
    counts = fetch_histories(c, ctx, groups)
    assert counts == {"officers": 1, "profiles": 1, "appointments": 5}
    q = next(r for r in api.calls if "appointments" in r.url.path).url.params
    assert q["items_per_page"] == "50"
    assert set(ds.profiles) == {"01111111"}             # only the brand-sharing company
    assert ds.profiles["01111111"].has_filed_accounts
    save_dataset(ds, tmp_path / "pool")
    save_histories(ds, tmp_path / "pool")
    back = load_dataset(tmp_path / "pool")
    assert back.appointments == ds.appointments and back.profiles == ds.profiles
