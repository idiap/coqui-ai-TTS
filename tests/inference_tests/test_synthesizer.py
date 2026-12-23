import sys
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub.constants
import pytest
import torch
from trainer.io import save_checkpoint

from tests import get_tests_input_path
from TTS.config import load_config
from TTS.tts.models import get_model_class, setup_model
from TTS.utils.sentence_splitters import SENTENCE_SPLITTERS, BaseSentenceSplitter
from TTS.utils.synthesizer import PAD_SILENCE_SAMPLES, Synthesizer
from TTS.vocoder.configs import MultibandMelganConfig
from TTS.vocoder.models import setup_model as setup_vocoder_model

CURRENT_STEP = 10
TTS_CONFIG = str(Path(get_tests_input_path()) / "dummy_model_config.json")


def _create_random_model(output_path):
    config = load_config(TTS_CONFIG)
    model = setup_model(config)
    save_checkpoint(config, model, str(output_path), current_step=CURRENT_STEP, epoch=1)


class MockSynthesizer(Synthesizer):
    """Synthesizer without a real model for testing sentence splitting."""

    def __init__(self, sentence_splitter="yasbd") -> None:
        torch.nn.Module.__init__(self)
        self.tts_model = SimpleNamespace(language_manager=SimpleNamespace(language_names=["en", "el"]))
        self.sentence_splitter = sentence_splitter


@pytest.mark.parametrize(
    ("text", "expected", "language"),
    [
        ("Hello. Two sentences", ["Hello.", "Two sentences"], "en"),
        (
            "He went to meet the adviser from Scott, Waltman & Co. next morning.",
            ["He went to meet the adviser from Scott, Waltman & Co. next morning."],
            "en",
        ),
        (
            "Let's run it past Sarah and co. They'll want to see this.",
            ["Let's run it past Sarah and co.", "They'll want to see this."],
            "en",
        ),
        ("Where is Bobby Jr.'s rabbit?", ["Where is Bobby Jr.'s rabbit?"], "en"),
        ("Please inform the U.K. authorities right away.", ["Please inform the U.K. authorities right away."], "en"),
        ("Were David and co. at the event?", ["Were David and co. at the event?"], "en"),
        (
            "paging dr. green, please come to theatre four immediately.",
            ["paging dr. green, please come to theatre four immediately."],
            "en",
        ),
        (
            "The email format is Firstname.Lastname@example.com. I think you reversed them.",
            ["The email format is Firstname.Lastname@example.com.", "I think you reversed them."],
            "en",
        ),
        (
            "The demo site is: https://top100.example.com/subsection/latestnews.html. Please send us your feedback.",
            [
                "The demo site is: https://top100.example.com/subsection/latestnews.html.",
                "Please send us your feedback.",
            ],
            "en",
        ),
        # With the final lowercase "she" we see it's all one sentence
        (
            "Scowling at him, 'You are not done yet!' she yelled.",
            ["Scowling at him, 'You are not done yet!' she yelled."],
            "en",
        ),
        ("Hey!! So good to see you.", ["Hey!!", "So good to see you."], "en"),
        (
            "He went to Yahoo! but I don't know the division.",
            ["He went to Yahoo! but I don't know the division."],
            "en",
        ),
        (
            "If you can't remember a quote, \"at least make up a memorable one that's plausible...\"",
            ["If you can't remember a quote, \"at least make up a memorable one that's plausible...\""],
            "en",
        ),
        ("The address is not google.com.", ["The address is not google.com."], "en"),
        ("1.) The first item 2.) The second item", ["1.) The first item", "2.) The second item"], "en"),
        ("1) The first item 2) The second item", ["1) The first item", "2) The second item"], "en"),
        (
            "a. The first item b. The second item c. The third list item",
            ["a. The first item", "b. The second item", "c. The third list item"],
            "en",
        ),
        # Greek
        (
            "Με συγχωρείτε· πού είναι οι τουαλέτες; Τις Κυριακές δε δούλευε κανένας. το κόστος του σπιτιού ήταν £260.950,00.",
            [
                "Με συγχωρείτε· πού είναι οι τουαλέτες;",
                "Τις Κυριακές δε δούλευε κανένας.",
                "το κόστος του σπιτιού ήταν £260.950,00.",
            ],
            "el",
        ),
    ],
)
def test_split_into_sentences(text, expected, language):
    """Check synthesizer sentences split as expected."""
    assert MockSynthesizer().split_into_sentences(text, language) == expected


class DummySplitter(BaseSentenceSplitter):
    def segment(self, text: str) -> list[str]:
        return [f"{self.language}:{text}"]


def test_unsupported_sentence_splitter() -> None:
    with pytest.raises(ValueError, match="Unsupported sentence splitter: 'unknown'"):
        MockSynthesizer("unknown")


def test_failed_sentence_splitter_change_keeps_previous(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sentencex", None)
    synthesizer = MockSynthesizer(DummySplitter)
    with pytest.raises(ImportError, match="pip install sentencex"):
        synthesizer.sentence_splitter = "sentencex"
    assert synthesizer.sentence_splitter is DummySplitter
    assert synthesizer.split_into_sentences("hello", "en") == ["en:hello"]


@pytest.mark.parametrize("backend", list(SENTENCE_SPLITTERS))
@pytest.mark.parametrize("language", ["en", "xx"])
def test_sentence_splitter_backends(backend, language) -> None:
    """Check that all backends work, also for unsupported languages."""
    splitter = SENTENCE_SPLITTERS[backend](language)
    assert splitter.segment("Hello there. How are you?") == ["Hello there.", "How are you?"]


@pytest.mark.parametrize("backend", list(SENTENCE_SPLITTERS))
def test_sentence_splitter_backends_remove_line_breaks(backend) -> None:
    """Check that words around line breaks stay separate, whether or not the backend splits there."""
    sentences = SENTENCE_SPLITTERS[backend]("en").segment("This is a hard\nwrapped line.")
    assert " ".join(sentences) == "This is a hard wrapped line."


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "Chapter One\nIt was a dark night.", ["Chapter One", "It was a dark night."]),
        ("zh", "第一章\n今天天气很好", ["第一章", "今天天气很好"]),
        ("en", "This is a hard\nwrapped line.", ["This is a hard wrapped line."]),
        ("en", "Dear Sam,\nthanks for the note.", ["Dear Sam, thanks for the note."]),
    ],
)
def test_yasbd_line_breaks(language, text, expected) -> None:
    assert SENTENCE_SPLITTERS["yasbd"](language).segment(text) == expected


def test_custom_splitter_subclass() -> None:
    synthesizer = MockSynthesizer(DummySplitter)
    assert synthesizer.split_into_sentences("hello", "en") == ["en:hello"]


def test_synthesizer_timestamps(tmp_path):
    """Check if timestamps are generated."""
    _create_random_model(tmp_path)
    tts_checkpoint = str(tmp_path / f"checkpoint_{CURRENT_STEP}.pth")
    synthesizer = Synthesizer(tts_checkpoint=tts_checkpoint, tts_config_path=TTS_CONFIG)
    print(synthesizer.tts_model.language_manager.language_names)
    wav = synthesizer.tts("Hello world.", return_dict=False)
    assert isinstance(wav, list)

    output = synthesizer.tts("Hello world. This is a test.", return_dict=True)
    assert isinstance(output, dict)
    assert "segments" in output
    assert "wav" in output

    segments = output["segments"]
    assert len(segments) == 2
    assert segments[0]["end"] > segments[0]["start"]

    output_no_split = synthesizer.tts("Hello world. This is a test.", split_sentences=False, return_dict=True)
    assert len(output_no_split["segments"]) == 1


def test_synthesizer_config_inferred_from_checkpoint_dir(tmp_path):
    """Without a config path, the config.json next to the checkpoint is used."""
    _create_random_model(tmp_path)
    load_config(TTS_CONFIG).save_json(str(tmp_path / "config.json"))
    synthesizer = Synthesizer(tts_checkpoint=tmp_path / f"checkpoint_{CURRENT_STEP}.pth")
    assert synthesizer.tts_config.model == "Tacotron2"


def test_synthesizer_timestamps_use_output_sample_rate(tmp_path):
    """Segment times follow the returned audio, here from a vocoder at twice the TTS sample rate."""
    tts_config = load_config(TTS_CONFIG)
    tts_config.max_decoder_steps = 50
    tts_config_path = str(tmp_path / "tts_config.json")
    tts_config.save_json(tts_config_path)
    save_checkpoint(tts_config, setup_model(tts_config), str(tmp_path), current_step=CURRENT_STEP, epoch=1)

    vocoder_config = MultibandMelganConfig()
    vocoder_config.audio = tts_config.audio.copy()
    vocoder_config.audio.sample_rate = 2 * tts_config.audio.sample_rate
    vocoder_dir = tmp_path / "vocoder"
    vocoder_dir.mkdir()
    vocoder_config_path = str(vocoder_dir / "config.json")
    vocoder_config.save_json(vocoder_config_path)
    save_checkpoint(
        vocoder_config, setup_vocoder_model(vocoder_config), str(vocoder_dir), current_step=CURRENT_STEP, epoch=1
    )

    checkpoint_name = f"checkpoint_{CURRENT_STEP}.pth"
    synth = Synthesizer(
        tts_checkpoint=str(tmp_path / checkpoint_name),
        tts_config_path=tts_config_path,
        vocoder_checkpoint=str(vocoder_dir / checkpoint_name),
        vocoder_config=vocoder_config_path,
    )
    assert synth.output_sample_rate == 2 * tts_config.audio.sample_rate

    output = synth.tts("Hello world. This is a test.", return_dict=True)
    duration = len(output["wav"]) / synth.output_sample_rate
    pad = PAD_SILENCE_SAMPLES / synth.output_sample_rate
    assert output["segments"][-1]["end"] + pad == pytest.approx(duration)


def test_synthesizer_with_loaded_model(tmp_path):
    """The Synthesizer can use an already loaded model instead of loading it from a path."""
    _create_random_model(tmp_path)
    config = load_config(TTS_CONFIG)
    model = get_model_class(config).from_pretrained(tmp_path / f"checkpoint_{CURRENT_STEP}.pth", TTS_CONFIG)
    assert not model.training

    synthesizer = Synthesizer(tts_model=model)

    assert synthesizer.tts_model is model
    assert synthesizer.voice_dir is None
    assert isinstance(synthesizer.tts("Hello world.", return_dict=False), list)


def test_synthesizer_requires_model():
    with pytest.raises(RuntimeError, match="Need to initialize a TTS or VC model"):
        Synthesizer()


@pytest.mark.parametrize("in_hf_cache", [False, True])
def test_synthesizer_default_voice_dir(tmp_path, monkeypatch, in_hf_cache):
    """Voices are cached next to the checkpoint by default, but never in the Hugging Face cache."""
    hf_cache = tmp_path / "hf_cache"
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(hf_cache))
    model_dir = hf_cache / "models--org--model" / "snapshots" / "abc" if in_hf_cache else tmp_path / "model"
    model_dir.mkdir(parents=True)
    _create_random_model(model_dir)

    synthesizer = Synthesizer(tts_checkpoint=model_dir / f"checkpoint_{CURRENT_STEP}.pth", tts_config_path=TTS_CONFIG)

    assert synthesizer.voice_dir == (None if in_hf_cache else model_dir / "voices")
