import os
import unittest
from pathlib import Path

import pytest

from tests import get_tests_input_path
from TTS.tts.datasets.formatters import common_voice, coqui, register_formatter


class TestTTSFormatters(unittest.TestCase):
    def test_common_voice_preprocessor(self):
        root_path = get_tests_input_path()
        meta_file = "common_voice.tsv"
        items = common_voice(root_path, meta_file)
        assert items[0]["text"] == "The applicants are invited for coffee and visa is given immediately."
        assert items[0]["audio_file"] == os.path.join(get_tests_input_path(), "clips", "common_voice_en_20005954.mp3")

        assert items[-1]["text"] == "Competition for limited resources has also resulted in some local conflicts."
        assert items[-1]["audio_file"] == os.path.join(get_tests_input_path(), "clips", "common_voice_en_19737074.mp3")

    def test_custom_formatter_with_existing_name(self):
        def custom_formatter(root_path, meta_file, ignored_speakers=None):
            return []

        register_formatter("custom_formatter", custom_formatter)

        with self.assertRaises(ValueError):
            register_formatter("custom_formatter", custom_formatter)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_coqui_utf8_metadata(tmp_path: Path, encoding: str):
    audio = tmp_path / "sample.wav"
    audio.touch()
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("audio_file|text\nsample.wav|안녕하세요\n", encoding=encoding)

    items = coqui(str(tmp_path), metadata.name)

    assert len(items) == 1
    assert items[0]["audio_file"] == str(audio)
    assert items[0]["text"] == "안녕하세요"
