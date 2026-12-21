import pytest

from TTS.tts.utils.text.characters import Graphemes
from TTS.tts.utils.text.cleaners import (
    basic_turkish_cleaners,
    english_cleaners,
    french_cleaners,
    italian_cleaners,
    multilingual_cleaners,
    multilingual_phoneme_cleaners,
    normalize_unicode,
    phoneme_cleaners,
    replace_symbols,
    romanize,
)
from TTS.tts.utils.text.tokenizer import TTSTokenizer


def test_time() -> None:
    assert english_cleaners("It's 11:00") == "it's eleven a m"
    assert english_cleaners("It's 9:01") == "it's nine oh one a m"
    assert english_cleaners("It's 16:00") == "it's four p m"
    assert english_cleaners("It's 00:00 am") == "it's twelve a m"
    assert english_cleaners("It's 00:00") == "it's twelve a m"
    assert english_cleaners("It's 00:30") == "it's twelve thirty a m"
    assert english_cleaners("It's 12:00") == "it's twelve p m"
    assert english_cleaners("At 9:30 a.m. tomorrow") == "at nine thirty a m tomorrow"
    assert english_cleaners("At 9:30 p.m., then") == "at nine thirty p m, then"
    assert english_cleaners("It starts at 9:30 a.m.") == "it starts at nine thirty a m."
    assert english_cleaners("It starts at 9:30 a.m") == "it starts at nine thirty a m"
    assert english_cleaners("At 8:00am. Then") == "at eight a m. then"
    assert english_cleaners("At 8:00 PM") == "at eight p m"
    assert english_cleaners("At 8:00 amazing") == "at eight a m amazing"


def test_currency() -> None:
    assert phoneme_cleaners("It's $10.50") == "It's ten dollars fifty cents"
    assert phoneme_cleaners("£1.1") == "one pound sterling ten pence"
    assert phoneme_cleaners("£1.01") == "one pound sterling one penny"
    assert phoneme_cleaners("It's $2.5") == "It's two dollars fifty cents"
    assert phoneme_cleaners("$0.5") == "fifty cents"
    assert phoneme_cleaners("$1.05") == "one dollar five cents"
    assert phoneme_cleaners("¥1") == "one yen"
    assert phoneme_cleaners("It's €10.50") == "It's ten euros fifty cents"


def test_decimal_digits() -> None:
    assert phoneme_cleaners("0.05") == "zero point zero five"
    assert english_cleaners("1.250") == "one point two five zero"
    assert english_cleaners("-0.5") == "minus zero point five"


def test_expand_numbers() -> None:
    assert phoneme_cleaners("-1") == "minus one"
    assert phoneme_cleaners("1") == "one"
    assert phoneme_cleaners("1" + "0" * 35) == "one hundred decillion"
    assert phoneme_cleaners("1" + "0" * 36) == "one" + " zero" * 36


def test_expand_numbers_commas() -> None:
    assert phoneme_cleaners("1,000,000") == "one million"
    assert phoneme_cleaners("1,23,456") == "one hundred twenty three thousand, four hundred fifty six"
    assert phoneme_cleaners("pages 3,4") == "pages three,four"
    assert phoneme_cleaners("1,2,3") == "one,two,three"
    assert phoneme_cleaners("1,2,345") == "one,two,three hundred forty five"
    # A grouping right after a comma that doesn't follow a digit is still a number
    assert phoneme_cleaners("a,1,000") == "a,one thousand"
    # The first group can't have more than three digits
    assert phoneme_cleaners("12345,678") == "twelve thousand, three hundred forty five,six hundred seventy eight"


def test_hyphen_is_not_minus() -> None:
    assert english_cleaners("COVID-19 cases") == "covid nineteen cases"
    assert english_cleaners("Pages 10-20") == "pages ten twenty"
    assert english_cleaners("F-16 jets") == "f sixteen jets"
    assert english_cleaners("It was -5 outside") == "it was minus five outside"
    assert english_cleaners("(-5)") == "minus five"


def test_multilingual_phoneme_cleaners() -> None:
    assert multilingual_phoneme_cleaners("(Hello)") == "Hello"
    assert multilingual_phoneme_cleaners("1:") == "1,"


def test_normalize_unicode() -> None:
    test_cases = [
        ("Häagen-Dazs", "Häagen-Dazs"),
        ("你好!", "你好!"),
        ("𝔄𝔅ℭ⓵⓶⓷︷,︸,i⁹,i₉,㌀,¼", "𝔄𝔅ℭ⓵⓶⓷︷,︸,i⁹,i₉,㌀,¼"),
        ("é", "é"),
        ("e\u0301", "é"),
        ("a\u0300", "à"),
        ("a\u0327", "a̧"),
        ("na\u0303", "nã"),
        ("o\u0302u", "ôu"),
        ("n\u0303", "ñ"),
        ("\u4e2d\u56fd", "中国"),
        ("niño", "niño"),
        ("a\u0308", "ä"),
        ("\u3053\u3093\u306b\u3061\u306f", "こんにちは"),
        ("\u03b1\u03b2", "αβ"),
    ]
    for arg, expect in test_cases:
        assert normalize_unicode(arg) == expect


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("Игорь Стравинский", None, "Igor Stravinsky"),
        ("Игорь Стравинский", "ukr", "Yhor Stravynsky"),
        ("안녕하세요.", None, "annyeonghaseyo."),
    ],
)
def test_romanize(text, language, expected) -> None:
    assert romanize(text, language) == expected


def test_italian_cleaners_numbers_and_abbreviations() -> None:
    text = "Alle 09:05 il Sig. Bianchi ha pagato €1.234,50 per 50%"
    expected = "alle 9 e cinque il signor bianchi ha pagato 1234 virgola 50 euro per 50 percento"
    assert italian_cleaners(text) == expected


def test_french_plural_abbreviations() -> None:
    assert french_cleaners("Mmes Durand et Mlles Petit") == "mesdames durand et mesdemoiselles petit"
    assert french_cleaners("Mme Durand et Mlle Petit") == "madame durand et mademoiselle petit"
    assert french_cleaners("MmeX") == "mmex"


def test_french_dotted_abbreviations() -> None:
    assert french_cleaners("En 52 av. J.-C. et 14 apr. J.-C.") == "en 52 avant jésus christ et 14 après jésus christ"
    assert french_cleaners("12 av. Foch") == "12 avenue foch"
    # "." in the abbreviation must only match a literal dot
    assert french_cleaners("NxB.") == "nxb."
    assert french_cleaners("N.B. ceci") == "nota bene ceci"


def test_italian_cleaners_temperature_and_time() -> None:
    text = "Temperatura: 3.5\N{DEGREE SIGN}C alle 14.00"
    expected = "temperatura, 3 virgola 5 gradi celsius alle 14"
    assert italian_cleaners(text) == expected


def test_italian_cleaners_degrees_without_unit() -> None:
    text = "Fuori ci sono 30\N{DEGREE SIGN} all'ombra, ieri 25\N{DEGREE SIGN}."
    expected = "fuori ci sono 30 gradi all'ombra, ieri 25 gradi."
    assert italian_cleaners(text) == expected


def test_italian_cleaners_degree_sign_as_ordinal() -> None:
    text = "Il 1\N{DEGREE SIGN} maggio sono al 3\N{DEGREE SIGN} piano, con 30\N{DEGREE SIGN} fuori."
    expected = "il 1\N{DEGREE SIGN} maggio sono al 3\N{DEGREE SIGN} piano, con 30 gradi fuori."
    assert italian_cleaners(text) == expected


@pytest.mark.parametrize(
    ("text", "lang", "expected"),
    [
        # Semicolon is replaced with comma for most languages
        ("Hello; world", "en", "Hello, world"),
        ("Bonjour; monde", "fr", "Bonjour, monde"),
        # Greek semicolon (;) functions as question mark, so it's preserved
        ("Πού είναι;", "el", "Πού είναι;"),
        # Hyphen handling varies by language
        ("well-known", "en", "well known"),
        ("well-known", "ca", "wellknown"),
        # Ampersand expansion
        ("Tom & Jerry", "en", "Tom  and  Jerry"),
        ("Tom & Jerry", "fr", "Tom  et  Jerry"),
        ("Tom & Jerry", "it", "Tom  e  Jerry"),
        ("Tom & Jerry", "pt", "Tom  e  Jerry"),
        ("Tom & Jerry", "ca", "Tom  i  Jerry"),
    ],
)
def test_replace_symbols(text: str, lang: str, expected: str) -> None:
    assert replace_symbols(text, lang) == expected


@pytest.fixture(scope="module")
def tokenizer_with_cleaner():
    """TTSTokenizer with multilingual_phoneme_cleaners for integrated testing."""
    return TTSTokenizer(
        use_phonemes=False,
        text_cleaner=multilingual_cleaners,
        characters=Graphemes(),
    )


@pytest.mark.parametrize(
    ("text", "lang", "expected"),
    [
        # Greek: semicolon preserved (it functions as question mark)
        ("Hello; world", "el", "hello; world"),
        # English: semicolon converted to comma
        ("Hello; world", "en", "hello, world"),
        # Region codes are stripped before cleaning, so Greek rules still apply
        ("Hello; world", "el-gr", "hello; world"),
    ],
)
def test_tokenizer_language_dependent_cleaning(
    tokenizer_with_cleaner: TTSTokenizer, text: str, lang: str, expected: str
) -> None:
    """Test that language-dependent cleaning works through the tokenizer pipeline."""
    token_ids = tokenizer_with_cleaner.text_to_ids(text, language=lang)
    result = tokenizer_with_cleaner.ids_to_text(token_ids)
    assert result == expected


def test_basic_turkish_cleaners() -> None:
    assert basic_turkish_cleaners("İZMİR IĞDIR") == "izmir ığdır"
    assert basic_turkish_cleaners("I\u0307stanbul") == "istanbul"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Feminine titles must not be swallowed by the shorter masculine prefix
        ("La Sig.ra Rossi", "la signora rossi"),
        ("La Sig.na Rossi", "la signorina rossi"),
        ("La Dott.ssa Bianchi", "la dottoressa bianchi"),
        ("La Dott. ssa Bianchi", "la dottoressa bianchi"),
        ("La dott.ssa, Bianchi", "la dottoressa, bianchi"),
        ("La Prof.ssa Verdi", "la professoressa verdi"),
        # The abbreviation's period is consumed, not left behind as a sentence break
        ("Il Sig. Rossi", "il signor rossi"),
        ("I Sigg. Rossi", "i signori rossi"),
        ("Il Dott. Rossi", "il dottore rossi"),
        ("Il Prof. Verdi", "il professore verdi"),
        ("Spett.le Ditta", "spettabile ditta"),
        ("Vedi fig. 3", "vedi figura 3"),
        # Multi-token abbreviations take precedence over their prefixes
        ("Il dott. comm. Neri", "il dottore commercialista neri"),
        ("Frutta, p. es. mele", "frutta, per esempio mele"),
        ("Frutta, ad es. mele", "frutta, ad esempio mele"),
        ("Frutta, es. mele", "frutta, per esempio mele"),
    ],
)
def test_italian_abbreviations(text: str, expected: str) -> None:
    assert italian_cleaners(text) == expected
