import re

# 1.234.567 -> 1234567  (Italian thousands separator)
_THOUSANDS_DOT_RE = re.compile(r"\b(\d{1,3})(\.\d{3})+\b")

# decimal comma: 3,14 -> 3 virgola 14
_DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")

# decimal dot (only when it doesn't look like thousands groups): 3.14 -> 3 virgola 14
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")


# Words after which a number with a degree sign is an ordinal (il 1° maggio).
_ORDINAL_PREFIX_RE = re.compile(
    r"\b(?:il|lo|la|i|gli|le|l'|(?:a|da)l(?:lo|la|le)?|(?:a|da)i|(?:a|da)gli|del(?:lo|la|le)?|dei|degli"
    r"|nel(?:lo|la|le)?|nei|negli|sul(?:lo|la|le)?|sui|sugli)\s*$",
    re.IGNORECASE,
)
_DEGREE_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*°")


def _expand_degree(m: re.Match) -> str:
    if not re.search(r"[.,]", m.group(1)) and _ORDINAL_PREFIX_RE.search(m.string, 0, m.start()):
        return m.group(0)
    return f"{m.group(1)} gradi"


def normalize_numbers(text: str) -> str:
    # Remove thousands separators like 1.234.567
    def _rm_thousands(m: re.Match) -> str:
        return m.group(0).replace(".", "")

    text = _THOUSANDS_DOT_RE.sub(_rm_thousands, text)

    # Percent / currency / degree signs (simple, robust)
    text = re.sub(r"(\d)\s*%", r"\1 percento", text)
    text = re.sub(r"€\s*(\d+(?:[.,]\d+)?)", r"\1 euro", text)
    text = re.sub(r"(\d+(?:[.,]\d+)?)\s*€", r"\1 euro", text)
    text = re.sub(r"(\d+(?:[.,]\d+)?)\s*°C\b", r"\1 gradi celsius", text, flags=re.IGNORECASE)
    text = _DEGREE_RE.sub(_expand_degree, text)

    # Convert decimal separators between digits to spoken form.
    # Order matters: after removing thousands dots, remaining dot between digits is likely decimal.
    text = _DECIMAL_COMMA_RE.sub(" virgola ", text)
    text = _DECIMAL_DOT_RE.sub(" virgola ", text)

    return text
