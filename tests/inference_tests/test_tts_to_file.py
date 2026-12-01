from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from TTS.api import TTS


def test_tts_to_file_rejects_emotion_without_synthesizing():
    tts = TTS()
    tts.synthesizer = SimpleNamespace(
        tts_model=SimpleNamespace(
            config=SimpleNamespace(supports_cloning=False),
            language_manager=SimpleNamespace(num_languages=1),
        ),
        tts=Mock(return_value=[0.0]),
        save_wav=Mock(),
    )

    with pytest.raises(ValueError, match="Coqui Studio"):
        tts.tts_to_file("Test", emotion="happy")

    tts.synthesizer.tts.assert_not_called()
    tts.synthesizer.save_wav.assert_not_called()
