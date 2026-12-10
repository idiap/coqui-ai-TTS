import unittest

from TTS.tts.utils.text.punctuation import _DEF_PUNCS, _PUNC_IDX, PuncPosition, Punctuation


class PunctuationTest(unittest.TestCase):
    def setUp(self):
        self.punctuation = Punctuation()
        self.test_texts = [
            ("This, is my text ... to be striped !! from text?", "This is my text to be striped from text"),
            ("This, is my text ... to be striped !! from text", "This is my text to be striped from text"),
            ("This, is my text ... to be striped  from text?", "This is my text to be striped  from text"),
            ("This, is my text to be striped from text", "This is my text to be striped from text"),
            (".", ""),
            (" . ", ""),
            ("!!! Attention !!!", "Attention"),
            ("!!! Attention !!! This is just a ... test.", "Attention This is just a test"),
            ("!!! Attention! This is just a ... test.", "Attention This is just a test"),
            ("!!! Attention", "Attention"),
            ("... And now", "And now"),
        ]

    def test_get_set_puncs(self):
        self.punctuation.puncs = "-="
        self.assertEqual(self.punctuation.puncs, "-=")

        self.punctuation.puncs = _DEF_PUNCS
        self.assertEqual(self.punctuation.puncs, _DEF_PUNCS)

    def test_strip_punc(self):
        for text, gt in self.test_texts:
            text_striped = self.punctuation.strip(text)
            self.assertEqual(text_striped, gt)

    def test_strip_restore(self):
        for text, gt in self.test_texts:
            text_striped, puncs_map = self.punctuation.strip_to_restore(text)
            text_restored = self.punctuation.restore(text_striped, puncs_map)
            self.assertEqual(" ".join(text_striped), gt)
            self.assertEqual(text_restored[0], text)

    def test_restore_long_text_avoids_recursion_error(self):
        text = "... " + ", ".join(f"w{i}" for i in range(1500)) + "!"
        stripped, puncs_map = self.punctuation.strip_to_restore(text)
        restored = self.punctuation.restore(stripped, puncs_map)
        self.assertEqual(restored, [text])

    def test_restore_edge_cases(self):
        self.assertEqual(self.punctuation.restore(["hello"], []), ["hello"])
        self.assertEqual(
            self.punctuation.restore(
                [],
                [_PUNC_IDX(".", PuncPosition.BEGIN), _PUNC_IDX("!", PuncPosition.END)],
            ),
            [".!"],
        )
        self.assertEqual(
            self.punctuation.restore(["hello"], [_PUNC_IDX(",", PuncPosition.MIDDLE)]),
            ["hello,"],
        )
        self.assertEqual(
            self.punctuation.restore(
                ["a", "b"],
                [_PUNC_IDX(".", PuncPosition.END), _PUNC_IDX("!", PuncPosition.END)],
            ),
            ["a.", "b!"],
        )
        self.assertEqual(
            self.punctuation.restore(
                ["a"],
                [_PUNC_IDX(".", PuncPosition.END), _PUNC_IDX("!", PuncPosition.END)],
            ),
            ["a.", "!"],
        )
        text_in = ["hello", "world"]
        puncs_in = [_PUNC_IDX(", ", PuncPosition.MIDDLE)]
        self.assertEqual(self.punctuation.restore(text_in, puncs_in), ["hello, world"])
        self.assertEqual(text_in, ["hello", "world"])
        self.assertEqual(puncs_in, [_PUNC_IDX(", ", PuncPosition.MIDDLE)])
