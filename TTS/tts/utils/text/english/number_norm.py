"""from https://github.com/keithito/tacotron"""

import re
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import inflect

_inflect = None


def _get_inflect() -> "inflect.engine":
    global _inflect
    if _inflect is None:
        import inflect

        _inflect = inflect.engine()
    return _inflect


def _expand_num(n: int) -> str:
    return cast(str, _get_inflect().number_to_words(n))  # ty: ignore[invalid-argument-type]


# Thousands separators in western (1,000,000) or Indian (1,23,456) grouping. Commas
# in lists of digits (3,4 or 1,2,345) are kept.
_comma_number_re = re.compile(r"(?<![0-9])(?<![0-9],)([0-9]{1,3}(?:,[0-9]{2,3})*,[0-9]{3})(?![0-9])")
_decimal_number_re = re.compile(r"(-?[0-9]+)\.([0-9]+)")
_currency_re = re.compile(r"(£|\$|€|¥)([0-9\,\.]*[0-9]+)")
_ordinal_re = re.compile(r"[0-9]+(st|nd|rd|th)")
# A leading "-" is a minus sign only when it does not follow a word character,
# so "COVID-19" and "pages 10-20" keep the hyphen as a separator
_number_re = re.compile(r"(?:(?<!\w)-)?[0-9]+")


def _remove_commas(m: re.Match) -> str:
    return m.group(1).replace(",", "")


def _expand_decimal_point(m: re.Match) -> str:
    # Leave each digit separate for _expand_number, including fractional zeros.
    integer, fraction = m.groups()
    if integer.startswith("-"):
        integer = "minus " + integer[1:]
    return f"{integer} point {' '.join(fraction)}"


def __expand_currency(value: str, inflection: dict[float, str]) -> str:
    parts = value.replace(",", "").split(".")
    if len(parts) > 2:
        return f"{value} {inflection[2]}"  # Unexpected format
    if len(parts) == 2 and len(parts[1]) > 2:
        # More than two decimals ($3.999) can't be read as cents: read as a decimal number
        return f"{parts[0] or '0'}.{parts[1]} {inflection[2]}"
    text = []
    integer = int(parts[0]) if parts[0] else 0
    if integer > 0:
        integer_unit = inflection.get(integer, inflection[2])
        text.append(f"{integer} {integer_unit}")
    fraction = int(parts[1].ljust(2, "0")) if len(parts) > 1 and parts[1] else 0
    if fraction > 0:
        fraction_unit = inflection.get(fraction / 100, inflection[0.02])
        text.append(f"{fraction} {fraction_unit}")
    if len(text) == 0:
        return f"zero {inflection[2]}"
    return " ".join(text)


def _expand_currency(m: re.Match) -> str:
    currencies = {
        "$": {
            0.01: "cent",
            0.02: "cents",
            1: "dollar",
            2: "dollars",
        },
        "€": {
            0.01: "cent",
            0.02: "cents",
            1: "euro",
            2: "euros",
        },
        "£": {
            0.01: "penny",
            0.02: "pence",
            1: "pound sterling",
            2: "pounds sterling",
        },
        "¥": {
            # TODO rin
            0.02: "sen",
            2: "yen",
        },
    }
    unit = m.group(1)
    currency = currencies[unit]
    value = m.group(2)
    return __expand_currency(value, currency)


def _expand_ordinal(m: re.Match) -> str:
    return cast(str, _get_inflect().number_to_words(m.group(0)))


def _expand_number(m: re.Match) -> str:
    import inflect

    _inf = _get_inflect()
    num = int(m.group(0))
    if 1000 < num < 3000:
        if num == 2000:
            return "two thousand"
        if 2000 < num < 2010:
            return "two thousand " + cast(str, _inf.number_to_words(num % 100))  # ty: ignore[invalid-argument-type]
        if num % 100 == 0:
            return cast(str, _inf.number_to_words(num // 100)) + " hundred"  # ty: ignore[invalid-argument-type]
        return cast(str, _inf.number_to_words(num, andword="", zero="oh", group=2)).replace(", ", " ")  # ty: ignore[invalid-argument-type]
    try:
        text = _inf.number_to_words(num, andword="")  # ty: ignore[invalid-argument-type]
    except inflect.NumOutOfRangeError:
        text = cast(str, _inf.number_to_words(num, group=1)).replace(", ", " ")  # ty: ignore[invalid-argument-type]
    return cast(str, text)


def normalize_numbers(text: str) -> str:
    text = re.sub(_comma_number_re, _remove_commas, text)
    text = re.sub(_currency_re, _expand_currency, text)
    text = re.sub(_decimal_number_re, _expand_decimal_point, text)
    text = re.sub(_ordinal_re, _expand_ordinal, text)
    text = re.sub(_number_re, _expand_number, text)
    return text
