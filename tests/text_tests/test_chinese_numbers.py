from TTS.tts.utils.text.chinese_mandarin.numbers import replace_numbers_to_characters_in_text


def test_zero_groups_collapse_to_single_zero():
    assert replace_numbers_to_characters_in_text("200000002") == "二亿零二"
    assert replace_numbers_to_characters_in_text("1000000010") == "十亿零十"
    assert replace_numbers_to_characters_in_text("1001") == "一千零一"
    assert replace_numbers_to_characters_in_text("100000000") == "一亿"


def test_two_in_a_partial_group_keeps_the_zero_between_groups():
    assert replace_numbers_to_characters_in_text("100020000") == "一亿零二万"
    assert replace_numbers_to_characters_in_text("100020003") == "一亿零二万零三"
    assert replace_numbers_to_characters_in_text("1000200000000") == "一兆零二亿"
    assert replace_numbers_to_characters_in_text("20000") == "二万"
