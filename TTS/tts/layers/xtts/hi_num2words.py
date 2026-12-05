"""Hindi number words, for numbers that num2words cannot write in Hindi.

The words and the rules (Indian scales, "दशमलव" before the digits of a fraction, ordinals) follow
the Hindi spellout rules in CLDR: https://github.com/unicode-org/cldr/blob/main/common/rbnf/hi.xml
"""

# 0-99 are irregular, so they are listed
# fmt: off
_UNITS = (
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पन्द्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरेसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानबे", "बानबे", "तिरानबे", "चौरानबे", "पंचानबे", "छियानबे", "सत्तानबे", "अट्ठानबे", "निन्यानबे",
)
# fmt: on
_SCALES = ((10**11, "खरब"), (10**9, "अरब"), (10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ"))
# the irregular ordinals, masculine, feminine and oblique; the others are the cardinal + "वाँ"
# ("पाँचवाँ", "पाँचवीं", "पाँचवें")
_ORDINALS = {
    1: ("पहला", "पहली", "पहले"),
    2: ("दूसरा", "दूसरी", "दूसरे"),
    3: ("तीसरा", "तीसरी", "तीसरे"),
    4: ("चौथा", "चौथी", "चौथे"),
    6: ("छठा", "छठी", "छठे"),
}
# the vowel sign of a Hindi ordinal suffix ("1ला", "1ली", "6वीं") gives the form
_FORM_BY_VOWEL = {"ा": 0, "ी": 1, "े": 2}


def hi_cardinal(n: int) -> str:
    """Hindi words for a non-negative integer below 10**18 (from there on, the digits)."""
    if n >= 10**18:
        return str(n)
    if n < 100:
        return _UNITS[n]
    for value, word in _SCALES:
        if n >= value:
            q, r = divmod(n, value)
            return f"{hi_cardinal(q)} {word}" + (f" {hi_cardinal(r)}" if r else "")
    raise AssertionError(n)


def hi_decimal(text: str) -> str:
    """Hindi words for "12.5": the whole part, "दशमलव", then the digits of the fraction one by one."""
    whole, _, fraction = text.partition(".")
    return " ".join([hi_cardinal(int(whole)), "दशमलव", *(_UNITS[int(d)] for d in fraction)])


def hi_ordinal(n: int, suffix: str = "") -> str:
    """Hindi ordinal for "1st" (पहला), "1ली" (पहली) or "6वीं" (छठी).

    An English suffix gives the masculine form. A Hindi suffix gives the form by its vowel sign
    and is kept after a regular number ("5वीं", "5 वीं" -> "पाँचवीं").
    """
    hindi = not suffix.isascii()
    if n in _ORDINALS:
        return _ORDINALS[n][_FORM_BY_VOWEL.get(suffix.rstrip("ंँ")[-1:], 0) if hindi else 0]
    return hi_cardinal(n) + (suffix.lstrip() if hindi else "वाँ")
