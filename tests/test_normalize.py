import pytest

from ringdetect.models import Address
from ringdetect.normalize.addresses import (
    address_similarity,
    group_addresses,
    normalize_address,
    normalize_postcode,
)
from ringdetect.normalize.names import (
    build_theme_index,
    clean_company_name,
    load_lexicon,
    name_template,
    theme_hits,
)

# --------------------------------------------------------------------------- names


@pytest.mark.parametrize(
    "raw, clean",
    [
        ("ACME LTD", "acme"),
        ("ACME LIMITED", "acme"),
        ("Acme Ltd.", "acme"),
        ("ACME L.T.D.", "acme"),
        ("THE ACME COMPANY LIMITED", "acme"),
        ("ACME (UK) LIMITED", "acme"),
        ("ACME UK LTD", "acme"),
        ("ACME & CO LTD", "acme"),
        ("ACME PUBLIC LIMITED COMPANY", "acme"),
        ("ACME PLC", "acme"),
        ("ACME LLP", "acme"),
        ("ACME COMMUNITY INTEREST COMPANY", "acme"),
        ("SOLID BEACON GROUP INC", "solid beacon group"),
        ("O'NEILL & SONS LTD", "oneill and sons"),
        ("CAFÉ NÉRO LTD", "cafe nero"),
        ("LIMITED EDITIONS LTD", "limited editions"),  # legal word as part of the name
        ("THE LTD", "ltd"),  # degenerate: never returns an empty name
    ],
)
def test_clean_company_name(raw, clean):
    assert clean_company_name(raw) == clean


@pytest.mark.parametrize(
    "raw, template",
    [
        ("EIFFEL HOLDINGS LTD", "<x> holdings"),
        ("EIFFEL HOLDINGS LIMITED", "<x> holdings"),
        ("NOTRE DAME TRADING LTD", "<x> trading"),
        ("PATEL PLUMBING LTD", "<x> plumbing"),
        ("GLOBAL EIFFEL HOLDINGS LTD", "global <x> holdings"),
        ("BRIGHT OAK LTD", None),          # no generic word: no template
        ("GLOBAL HOLDINGS LTD", None),     # nothing distinctive
    ],
)
def test_name_template(raw, template):
    assert name_template(raw) == template


@pytest.fixture(scope="module")
def theme_index():
    return build_theme_index(load_lexicon("configs/themes.yaml"))


def test_theme_hits(theme_index):
    assert theme_hits("EIFFEL HOLDINGS LTD", theme_index) == [("landmarks", "eiffel")]
    assert theme_hits("THAMES PLUMBING LTD", theme_index) == [("rivers", "thames")]
    assert theme_hits("BRIGHT OAK LTD", theme_index) == []
    # multi-word entry matched as a unit when the lexicon has it
    idx = build_theme_index({"landmarks": ["NOTRE DAME", "TOWER BRIDGE"]})
    assert theme_hits("NOTRE DAME TRADING LTD", idx) == [("landmarks", "notre dame")]
    assert theme_hits("TOWER BRIDGE CAPITAL LTD", idx) == [("landmarks", "tower bridge")]
    assert theme_hits("TOWER CAPITAL LTD", idx) == []


def test_heldout_synth_words_are_not_in_the_lexicon(theme_index):
    from ringdetect.synth.vocab import HELDOUT_THEME_WORDS

    for words in HELDOUT_THEME_WORDS.values():
        for w in words:
            assert theme_hits(f"{w} HOLDINGS LTD", theme_index) == [], w


# --------------------------------------------------------------------------- addresses


@pytest.mark.parametrize(
    "raw, norm",
    [("ng178zl", "NG17 8ZL"), ("NG17 8ZL", "NG17 8ZL"), (" ec1a  1bb ", "EC1A 1BB"),
     ("W1A 0AX", "W1A 0AX"), ("not a postcode", None), ("", None), (None, None)],
)
def test_normalize_postcode(raw, norm):
    assert normalize_postcode(raw) == norm


def A(**kw):
    return normalize_address(Address(**kw))


def test_same_place_written_differently_matches():
    a = A(premises="12", address_line_1="Oak Street", locality="Leeds", postal_code="LS1 4AB",
          country="England")
    variants = [
        A(premises=None, address_line_1="12 Oak St.", locality="LEEDS", postal_code="ls14ab"),
        A(premises="12", address_line_1="OAK ST", locality="Leeds", postal_code="LS1 4AB",
          country="UK"),
        A(address_line_1="12, Oak Street, Leeds", locality="Leeds", postal_code="LS1 4AB",
          country="United Kingdom"),
    ]
    for v in variants:
        assert v.building_key == a.building_key, v
        assert address_similarity(a, v) == 1.0


def test_saint_versus_street():
    assert A(address_line_1="1 St Johns Road", postal_code="LS1 4AB").building_tokens == (
        "1", "saint", "johns", "road")
    assert A(address_line_1="1 Johns St", postal_code="LS1 4AB").building_tokens == (
        "1", "johns", "street")


def test_units_split_from_building():
    a = A(premises="Flat 3", address_line_1="12 Oak Road", postal_code="LS1 4AB")
    b = A(premises="Flat 7", address_line_1="12 Oak Rd", postal_code="LS1 4AB")
    c = A(premises="Suite 20, Dalton Exchange", address_line_1="Hampton Road",
          postal_code="RG5 5WS")
    assert a.unit == "flat 3" and b.unit == "flat 7"
    assert a.building_key == b.building_key and a.unit_key != b.unit_key
    assert c.unit == "suite 20" and c.building_tokens == ("dalton", "exchange", "hampton", "road")


def test_different_house_number_or_postcode_does_not_match():
    a = A(premises="12", address_line_1="Oak Road", postal_code="LS1 4AB")
    assert address_similarity(a, A(premises="21", address_line_1="Oak Road",
                                   postal_code="LS1 4AB")) == 0.0
    assert address_similarity(a, A(premises="12", address_line_1="Oak Road",
                                   postal_code="LS2 4AB")) == 0.0


def test_group_addresses_fuzzy_within_postcode():
    addrs = [
        A(premises="12", address_line_1="Greenhill Road", postal_code="LS1 4AB"),
        A(premises="12", address_line_1="Greenhil Road", postal_code="LS1 4AB"),  # typo
        A(premises="12", address_line_1="Greenhill Road", postal_code="M1 1AA"),
        A(premises="14", address_line_1="Greenhill Road", postal_code="LS1 4AB"),
    ]
    g = group_addresses(addrs)
    assert g[0] == g[1]
    assert len({g[0], g[2], g[3]}) == 3
