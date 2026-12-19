"""Sentence splitter backends for TTS text preprocessing."""

import logging
from abc import ABC, abstractmethod

from TTS.utils.import_utils import optional_import

logger = logging.getLogger(__name__)


def _collapse_whitespace(sentence: str) -> str:
    """Replace line breaks within a sentence, some models discard them and would join the surrounding words."""
    return " ".join(sentence.split())


class BaseSentenceSplitter(ABC):
    """Base sentence splitter interface."""

    def __init__(self, language: str) -> None:
        self.language = language

    @abstractmethod
    def segment(self, text: str) -> list[str]:
        """Split text into individual sentences."""


class YasbdSentenceSplitter(BaseSentenceSplitter):
    """Sentence splitter using yasbd."""

    def __init__(self, language: str) -> None:
        super().__init__(language)

        import yasbd
        from yasbd.utils.cleaner import StreamCleaner

        if language not in yasbd.SUPPORTED_LANGUAGES:
            logger.info("Language `%s` not supported by yasbd, using English for sentence splitting.", language)
            language = "en"
        self._segmenter = yasbd.BoundaryDetector(language)
        self._cleaner = StreamCleaner

    def segment(self, text: str) -> list[str]:
        # Line breaks usually separate headings, list items etc., so don't join lines like in OCR text
        cleaned = self._cleaner(text, steps_to_skip=["fix_ocr_text"])
        return [_collapse_whitespace(s) for s in self._segmenter.segment(cleaned)]


class PysbdSentenceSplitter(BaseSentenceSplitter):
    """Sentence splitter using pysbd (optional dependency)."""

    def __init__(self, language: str) -> None:
        super().__init__(language)
        with optional_import("Sentence splitter 'pysbd'", "pysbd"):
            import pysbd
            import pysbd.languages

        if language not in pysbd.languages.LANGUAGE_CODES:
            logger.info("Language `%s` not supported by pysbd, using English for sentence splitting.", language)
            language = "en"
        self._segmenter = pysbd.Segmenter(language=language, clean=True)

    def segment(self, text: str) -> list[str]:
        return self._segmenter.segment(text)


class SentencexSentenceSplitter(BaseSentenceSplitter):
    """Sentence splitter using sentencex (optional dependency)."""

    def __init__(self, language: str) -> None:
        super().__init__(language)
        with optional_import("Sentence splitter 'sentencex'", "sentencex"):
            import sentencex

        self._sentencex = sentencex

    def segment(self, text: str) -> list[str]:
        sentences = self._sentencex.segment(self.language, text)  # ty: ignore[missing-attribute]
        return [s for sentence in sentences if (s := _collapse_whitespace(sentence))]


class SpacySentenceSplitter(BaseSentenceSplitter):
    """Sentence splitter using spaCy's rule-based sentencizer (optional dependency)."""

    # Languages with their own punctuation or tokenization, for most others English does the job.
    # Korean is not included because its tokenizer requires a system installation of MeCab.
    _LANGUAGES = ("ar", "en", "es", "hi", "ja", "zh")

    def __init__(self, language: str) -> None:
        super().__init__(language)
        if language not in self._LANGUAGES:
            logger.info("Using English for sentence splitting with spaCy instead of language `%s`.", language)
            language = "en"
        with optional_import("Sentence splitter 'spacy'", "spacy[ja]" if language == "ja" else "spacy"):
            import spacy

            # Loads language-specific dependencies
            self._nlp = spacy.blank(language)
        self._nlp.add_pipe("sentencizer")

    def segment(self, text: str) -> list[str]:
        return [s for sentence in self._nlp(text).sents if (s := _collapse_whitespace(sentence.text))]


SENTENCE_SPLITTERS: dict[str, type[BaseSentenceSplitter]] = {
    "yasbd": YasbdSentenceSplitter,
    "pysbd": PysbdSentenceSplitter,
    "sentencex": SentencexSentenceSplitter,
    "spacy": SpacySentenceSplitter,
}
