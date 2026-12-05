"""Companies House officer-name format. Entity resolution tests arrive in milestone 3."""

import pytest

from ringdetect.normalize.people import format_ch_name, parse_ch_name


@pytest.mark.parametrize(
    "raw, surname, forenames, title",
    [
        ("SMITH, John Paul", "smith", ("john", "paul"), None),
        ("SMITH, John P", "smith", ("john", "p"), None),
        ("SMITH, J. P.", "smith", ("j", "p"), None),
        ("O'BRIEN, Mary-Jane", "o'brien", ("mary-jane",), None),
        ("O’BRIEN, Mary-Jane", "o'brien", ("mary-jane",), None),
        ("VAN DER BERG, Anna", "van der berg", ("anna",), None),
        ("SMITH-JONES, Dr Rhys", "smith-jones", ("rhys",), "dr"),
        ("MÜLLER, Jürgen", "muller", ("jurgen",), None),
        ("  KHAN ,  Omar   Ali ", "khan", ("omar", "ali"), None),
        ("SMITH, John Jnr", "smith", ("john",), None),
        # PSC endpoint style ("Mr Forename Surname"), no comma
        ("Mr John Paul Smith", "smith", ("john", "paul"), "mr"),
        ("ALI", "ali", (), None),
    ],
)
def test_parse_ch_name(raw, surname, forenames, title):
    p = parse_ch_name(raw)
    assert (p.surname, p.forenames, p.title) == (surname, forenames, title)


def test_parse_rejects_empty():
    with pytest.raises(ValueError):
        parse_ch_name("   ")


def test_format_round_trip():
    raw = format_ch_name("O'Brien", ["Mary-Jane", "Ann"])
    assert raw == "O'BRIEN, Mary-Jane Ann"
    p = parse_ch_name(raw)
    assert p.surname == "o'brien" and p.forenames == ("mary-jane", "ann")
    assert p.initials == "ma"
