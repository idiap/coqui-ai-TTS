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
        # a number and a period before a lowercase word is an ordinal
        ("Kartınızın 3. taksiti yarın.", "kartınızın üçüncü taksiti yarın."),
        ("15. yüzyılda yapıldı.", "onbeşinci yüzyılda yapıldı."),
        ("(3.) maddeye bakın.", "(üçüncü) maddeye bakın."),
        ("3.taksit ödendi.", "üçüncütaksit ödendi."),
        # at the end of a sentence it is a cardinal, and the period stays
        ("Borcunuz 1500.", "borcunuz binbeşyüz."),
        ("Kalan tutar 250. Ödemeyi yarın yapabilirsiniz.", "kalan tutar ikiyüzelli. ödemeyi yarın yapabilirsiniz."),
        ("Kartın son 4 hanesi 1234. Doğru mu?", "kartın son dört hanesi binikiyüzotuzdört. doğru mu?"),
        ("Toplam 250. İade yarın yapılır.", "toplam ikiyüzelli. iade yarın yapılır."),
        # an ordinal before a capitalised word is read as a cardinal: a cost for names,
        # and numbered list items keep their pause
        ("2. Dünya Savaşı", "iki. dünya savaşı"),
        ("1. Uygulamayı açın. 2. Şifrenizi girin.", "bir. uygulamayı açın. iki. şifrenizi girin."),
        # decimal comma
        ("Faiz oranı 3,5 oldu.", "faiz oranı üç virgül beş oldu."),
        ("Faiz yüzde 3,5.", "faiz yüzde üç virgül beş."),
        ("Oran 2,05 oldu.", "oran iki virgül sıfır beş oldu."),
        ("Tutar 1.250,75 lira.", "tutar binikiyüzelli virgül yetmişbeş lira."),
        ("Aidat 150,00 lira.", "aidat yüzelli lira."),
        ("Seçenekler 1,2,3 şeklinde.", "seçenekler bir,iki,üç şeklinde."),
    ],
)
def test_turkish_numbers(text: str, expected: str) -> None:
    assert multilingual_cleaners(text, "tr") == expected
