import pytest

from TTS.tts.layers.xtts.tokenizer import multilingual_cleaners, split_sentence


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("मेरे पास 8 सेब हैं।", "मेरे पास आठ सेब हैं।"),
        ("कीमत 1,500 रुपये है।", "कीमत एक हज़ार पाँच सौ रुपये है।"),
        # Indian digit grouping
        ("आबादी 2,47,35,000 है।", "आबादी दो करोड़ सैंतालीस लाख पैंतीस हज़ार है।"),
        ("यह 12.50 सेकंड में हुआ।", "यह बारह दशमलव पाँच शून्य सेकंड में हुआ।"),
        ("वह 21st आया।", "वह इक्कीसवाँ आया।"),
        # Hindi ordinal suffixes give the form; a word that starts like one is not a suffix
        ("1ली बार, 2रे दिन, 6ठा, 6वीं कक्षा, 5वीं", "पहली बार, दूसरे दिन, छठा, छठी कक्षा, पाँचवीं"),
        ("10 वीं कक्षा, 2री।", "दसवीं कक्षा, दूसरी।"),
        ("2लीटर", "दोलीटर"),
        # Devanagari digits
        ("१,००,०००", "एक लाख"),
        # a number glued to a word
        ("1,500रुपये", "एक हज़ार पाँच सौरुपये"),
        # a comma between single digits is a list, and more points make a date, not a decimal
        ("1,2,3", "एक,दो,तीन"),
        ("15.08.2024", "पन्द्रह.आठ.दो हज़ार चौबीस"),
        ("सुबह 9.30 बजे", "सुबह नौ.तीस बजे"),
        # an abbreviation's point does not stop a decimal
        ("रु.2.5 लाख", "रु.दो दशमलव पाँच लाख"),
    ],
)
def test_hindi_numbers(text: str, expected: str) -> None:
    # num2words has no Hindi, so these raised NotImplementedError before
    assert multilingual_cleaners(text, "hi") == expected


def test_czech_ordinal_reads_as_cardinal() -> None:
    # num2words has no Czech ordinals: a cardinal instead of NotImplementedError
    assert multilingual_cleaners("Je to 3. den.", "cs") == "je to tři den."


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
        # "I" is the capital of dotless "ı", "İ" the capital of "i"
        ("Işık yandı.", "ışık yandı."),
        ("Iğdır ve Isparta.", "ığdır ve ısparta."),
        ("IŞIK YANDI.", "ışık yandı."),
        ("KIRMIZI IŞIKTA DUR.", "kırmızı ışıkta dur."),
        ("Dikkat: KIRMIZI ışık.", "dikkat: kırmızı ışık."),
        ("KIRMIZI IŞIK. Dikkat edin.", "kırmızı ışık. dikkat edin."),
        ("İstanbul'a geldim.", "istanbul'a geldim."),
        ("İSTANBUL", "istanbul"),
        # decomposed "İ" ("I" + combining dot above) is treated like "İ"
        ("I\u0307stanbul'a geldim.", "istanbul'a geldim."),
        ("I\u0307STANBUL", "istanbul"),
        # known costs: acronyms, foreign words and Turkish typed without Turkish letters
        # ("ACIL" for "ACİL") get "ı" too
        ("IBAN numaranız hazır.", "ıban numaranız hazır."),
        ("Instagram hesabınızdan yazın.", "ınstagram hesabınızdan yazın."),
        ("ACIL durum hattı.", "acıl durum hattı."),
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


def test_split_sentence_keeps_short_text() -> None:
    text = "Short text. It has two sentences."
    assert split_sentence(text, "en", 250) == [text]


def test_split_sentence_respects_sentence_boundaries() -> None:
    text = "Am 3. Oktober ist Feiertag. Dr. Weber kommt auch."
    assert split_sentence(text, "de", 30) == ["Am 3. Oktober ist Feiertag.", "Dr. Weber kommt auch."]


def test_split_sentence_counts_space_between_sentences() -> None:
    # Both sentences have 10 characters, so they need 21 together
    text = "Aaaa bbbb. Cccc dddd. Eeee ffff."
    assert split_sentence(text, "en", 20) == ["Aaaa bbbb.", "Cccc dddd.", "Eeee ffff."]
    assert split_sentence(text, "en", 21) == ["Aaaa bbbb. Cccc dddd.", "Eeee ffff."]


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("en", "This is a sentence. Is this another one? "),
        ("hu", "Dr. Kovács megérkezett. Hogy vagy? "),  # not supported by yasbd
        ("ja", "こんにちは。元気ですか？はい、元気です。"),
        ("zh", "你好。今天天气很好！我们走吧？"),
        ("en", "a single sentence that is much longer than the limit and has no punctuation at all "),
        ("zh", "没有标点符号的很长的句子"),
    ],
)
def test_split_sentence_limits_length_without_losing_text(language: str, text: str) -> None:
    limit = 50
    text = text * 10
    splits = split_sentence(text, language, limit)
    assert len(splits) > 1
    assert all(0 < len(split) <= limit for split in splits)
    assert "".join("".join(splits).split()) == "".join(text.split())
