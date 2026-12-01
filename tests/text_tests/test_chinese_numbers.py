from TTS.tts.utils.text.chinese_mandarin.numbers import replace_numbers_to_characters_in_text


def test_zero_groups_collapse_to_single_zero():
    assert replace_numbers_to_characters_in_text("200000002") == "二亿零二"
    assert replace_numbers_to_characters_in_text("1000000010") == "十亿零十"
    assert replace_numbers_to_characters_in_text("1001") == "一千零一"
    assert replace_numbers_to_characters_in_text("100000000") == "一亿"
