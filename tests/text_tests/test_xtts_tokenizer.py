import pytest

from TTS.tts.layers.xtts.tokenizer import multilingual_cleaners


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It is 11:08.", "it is eleven oh eight."),
        ("Meet at 14:30.", "meet at two thirty p m."),
        ("It is 12:00.", "it is twelve o'clock."),
        ("Alarm at 8:00 AM.", "alarm at eight a m."),
        ("At 7:05pm.", "at seven oh five p m."),
        ("At 9:30 a.m. tomorrow", "at nine thirty a m tomorrow"),
        ("At 9:30 a.m., then", "at nine thirty a m, then"),
        ("It starts at 9:30 a.m.", "it starts at nine thirty a m."),
        ("It starts at 9:30 a.m", "it starts at nine thirty a m"),
        ("At 8:00am. Then", "at eight a m. then"),
        ("It is 00:00.", "it is twelve a m."),
        ("It is 0:05.", "it is twelve oh five a m."),
        ("It is 13:00.", "it is one p m."),
        ("It is 23:45.", "it is eleven forty-five p m."),
        ("It is 24:00.", "it is twelve a m."),
        ("It is 24:30.", "it is twenty-four:thirty."),
        ("It is 13:00 pm.", "it is one p m."),
        ("Low of -5 degrees.", "low of minus five degrees."),
        ("From -2.5 to 3", "from minus two point five to three"),
        ("covid-19", "covid-nineteen"),
    ],
)
def test_english_times_and_negative_numbers(text: str, expected: str) -> None:
    assert multilingual_cleaners(text, "en") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # "I" is the capital of dotless "ı"
        ("Işık yandı.", "ışık yandı."),
        ("Iğdır ve Isparta.", "ığdır ve ısparta."),
        ("IŞIK YANDI.", "ışık yandı."),
        ("KIRMIZI IŞIKTA DUR.", "kırmızı ışıkta dur."),
        ("İstanbul'a geldim.", "istanbul'a geldim."),
        # in mixed-case text, all-caps words without a Turkish letter keep "i"
        ("IBAN numaranız hazır.", "iban numaranız hazır."),
        ("IBAN'ınızı aldım.", "iban'ınızı aldım."),
        ("ACIL durum hattı.", "acil durum hattı."),
        # known costs: acronyms in text that is all upper case, and foreign words in
        # title case, get "ı" too
        ("IBAN NUMARANIZI SÖYLER MİSİNİZ?", "ıban numaranızı söyler misiniz?"),
        ("Instagram hesabınızdan yazın.", "ınstagram hesabınızdan yazın."),
    ],
)
def test_turkish_capital_i(text: str, expected: str) -> None:
    assert multilingual_cleaners(text, "tr") == expected


@pytest.mark.parametrize(
    "lang",
    # no "hi": num2words cannot write Hindi numbers and raises on the digits here
    ["ar", "cs", "de", "en", "es", "fr", "hu", "it", "nl", "pl", "pt", "ru", "zh", "ko"],
)
def test_cleaners_do_not_depend_on_case_except_turkish(lang: str) -> None:
    # Xtts.inference passes text to the tokenizer without lowercasing it first, so the
    # cleaners must give the same result for any casing (only Turkish needs the case)
    text = "Dr. Smith paid $20 for the 1ST and 2ND ticket at 8:00 AM. NASA, EU, İSTANBUL."
    assert multilingual_cleaners(text, lang) == multilingual_cleaners(text.lower(), lang)


def test_turkish_cleaner_needs_the_case() -> None:
    assert multilingual_cleaners("IRMAK", "tr") == "ırmak"
    assert multilingual_cleaners("IRMAK".lower(), "tr") == "irmak"
