import unittest

import torch as T

from TTS.tts.configs.align_tts_config import AlignTTSConfig
from TTS.tts.configs.tacotron2_config import Tacotron2Config
from TTS.tts.layers.losses import AlignTTSLoss, BCELossMasked, L1LossMasked, MSELossMasked, SSIMLoss, TacotronLoss
from TTS.tts.utils.helpers import sequence_mask


class L1LossMaskedTests(unittest.TestCase):
    def test_in_out(self):
        # test input == target
        layer = L1LossMasked(seq_len_norm=False)
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.ones(4, 8, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 0.0

        # test input != target
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.zeros(4, 8, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 1.0, f"1.0 vs {output.item()}"

        # test if padded values of input makes any difference
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.zeros(4, 8, 128).float()
        dummy_length = (T.arange(5, 9)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 1.0, f"1.0 vs {output.item()}"

        dummy_input = T.rand(4, 8, 128).float()
        dummy_target = dummy_input.detach()
        dummy_length = (T.arange(5, 9)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 0, f"0 vs {output.item()}"

        # seq_len_norm = True
        # test input == target
        layer = L1LossMasked(seq_len_norm=True)
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.ones(4, 8, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 0.0

        # test input != target
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.zeros(4, 8, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 1.0, f"1.0 vs {output.item()}"

        # test if padded values of input makes any difference
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.zeros(4, 8, 128).float()
        dummy_length = (T.arange(5, 9)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert abs(output.item() - 1.0) < 1e-5, f"1.0 vs {output.item()}"

        dummy_input = T.rand(4, 8, 128).float()
        dummy_target = dummy_input.detach()
        dummy_length = (T.arange(5, 9)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 0, f"0 vs {output.item()}"


class MSELossMaskedTests(unittest.TestCase):
    def test_in_out(self):
        # test input == target
        layer = MSELossMasked(seq_len_norm=False)
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.ones(4, 8, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 0.0

        # test input != target
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.zeros(4, 8, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 1.0, f"1.0 vs {output.item()}"

        # test if padded values of input makes any difference
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.zeros(4, 8, 128).float()
        dummy_length = (T.arange(5, 9)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 1.0, f"1.0 vs {output.item()}"

        dummy_input = T.rand(4, 8, 128).float()
        dummy_target = dummy_input.detach()
        dummy_length = (T.arange(5, 9)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 0, f"0 vs {output.item()}"

        # seq_len_norm = True
        # test input == target
        layer = MSELossMasked(seq_len_norm=True)
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.ones(4, 8, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 0.0

        # test input != target
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.zeros(4, 8, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 1.0, f"1.0 vs {output.item()}"

        # test if padded values of input makes any difference
        dummy_input = T.ones(4, 8, 128).float()
        dummy_target = T.zeros(4, 8, 128).float()
        dummy_length = (T.arange(5, 9)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert abs(output.item() - 1.0) < 1e-5, f"1.0 vs {output.item()}"

        dummy_input = T.rand(4, 8, 128).float()
        dummy_target = dummy_input.detach()
        dummy_length = (T.arange(5, 9)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 0, f"0 vs {output.item()}"


class SSIMLossTests(unittest.TestCase):
    def test_in_out(self):
        # test input == target
        layer = SSIMLoss()
        dummy_input = T.ones(4, 57, 128).float()
        dummy_target = T.ones(4, 57, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 0.0

        # test input != target
        dummy_input = T.arange(0, 4 * 57 * 128)
        dummy_input = dummy_input.reshape(4, 57, 128).float()
        dummy_target = T.arange(-4 * 57 * 128, 0)
        dummy_target = dummy_target.reshape(4, 57, 128).float()
        dummy_target = -dummy_target

        dummy_length = (T.ones(4) * 58).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() >= 1.0, f"0 vs {output.item()}"

        # test if padded values of input makes any difference
        dummy_input = T.ones(4, 57, 128).float()
        dummy_target = T.zeros(4, 57, 128).float()
        dummy_length = (T.arange(54, 58)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 0.0

        dummy_input = T.rand(4, 57, 128).float()
        dummy_target = dummy_input.detach()
        dummy_length = (T.arange(54, 58)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 0, f"0 vs {output.item()}"

        # seq_len_norm = True
        # test input == target
        layer = L1LossMasked(seq_len_norm=True)
        dummy_input = T.ones(4, 57, 128).float()
        dummy_target = T.ones(4, 57, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 0.0

        # test input != target
        dummy_input = T.ones(4, 57, 128).float()
        dummy_target = T.zeros(4, 57, 128).float()
        dummy_length = (T.ones(4) * 8).long()
        output = layer(dummy_input, dummy_target, dummy_length)
        assert output.item() == 1.0, f"1.0 vs {output.item()}"

        # test if padded values of input makes any difference
        dummy_input = T.ones(4, 57, 128).float()
        dummy_target = T.zeros(4, 57, 128).float()
        dummy_length = (T.arange(54, 58)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert abs(output.item() - 1.0) < 1e-5, f"1.0 vs {output.item()}"

        dummy_input = T.rand(4, 57, 128).float()
        dummy_target = dummy_input.detach()
        dummy_length = (T.arange(54, 58)).long()
        mask = ((sequence_mask(dummy_length).float() - 1.0) * 100.0).unsqueeze(2)
        output = layer(dummy_input + mask, dummy_target, dummy_length)
        assert output.item() == 0, f"0 vs {output.item()}"


class BCELossTest(unittest.TestCase):
    def test_in_out(self):
        layer = BCELossMasked(pos_weight=5.0)

        length = T.tensor([95])
        target = (
            1.0 - sequence_mask(length - 1, 100).float()
        )  # [0, 0, .... 1, 1] where the first 1 is the last mel frame
        true_x = target * 200 - 100  # creates logits of [-100, -100, ... 100, 100] corresponding to target
        zero_x = T.zeros(target.shape) - 100.0  # simulate logits if it never stops decoding
        early_x = -200.0 * sequence_mask(length - 3, 100).float() + 100.0  # simulate logits on early stopping
        late_x = -200.0 * sequence_mask(length + 1, 100).float() + 100.0  # simulate logits on late stopping

        loss = layer(true_x, target, length)
        self.assertAlmostEqual(loss.item(), 0.0)

        loss = layer(early_x, target, length)
        self.assertAlmostEqual(loss.item(), 2.1053, places=4)

        loss = layer(late_x, target, length)
        self.assertAlmostEqual(loss.item(), 5.2632, places=4)

        loss = layer(zero_x, target, length)
        self.assertAlmostEqual(loss.item(), 5.2632, places=4)

        # pos_weight should be < 1 to penalize early stopping
        layer = BCELossMasked(pos_weight=0.2)
        loss = layer(true_x, target, length)
        self.assertEqual(loss.item(), 0.0)

        # when pos_weight < 1 overweight the early stopping loss

        loss_early = layer(early_x, target, length)
        loss_late = layer(late_x, target, length)
        self.assertGreater(loss_early.item(), loss_late.item())


class TacotronLossTests(unittest.TestCase):
    @staticmethod
    def _inputs():
        T.manual_seed(0)
        decoder_output = T.rand(2, 40, 24)
        mel_input = T.rand(2, 40, 24)
        output_lens = T.tensor([40, 31])
        return decoder_output, mel_input, output_lens

    @staticmethod
    def _config(**kwargs):
        return Tacotron2Config(
            decoder_loss_alpha=1.0,
            postnet_loss_alpha=1.0,
            decoder_diff_spec_alpha=0.0,
            postnet_diff_spec_alpha=0.0,
            ga_alpha=0.0,
            **kwargs,
        )

    def _forward(self, layer, decoder_output, mel_input, output_lens):
        stop = T.zeros(2, 40)
        # postnet output == target, so only the decoder terms (and the stopnet) contribute
        return layer(
            mel_input, decoder_output, mel_input, None, stop, stop, output_lens, None, output_lens, *[None] * 5
        )

    def test_decoder_ssim_alpha(self):
        decoder_output, mel_input, output_lens = self._inputs()
        config = self._config(decoder_ssim_alpha=0.5, postnet_ssim_alpha=0.25)
        output = self._forward(TacotronLoss(config), decoder_output, mel_input, output_lens)
        expected = (
            output["decoder_loss"]
            + output["postnet_loss"]
            + output["stopnet_loss"]
            + 0.5 * output["decoder_ssim_loss"]
            + 0.25 * output["postnet_ssim_loss"]
        )
        self.assertAlmostEqual(output["loss"].item(), expected.item(), places=5)

    def test_without_stopnet(self):
        decoder_output, mel_input, output_lens = self._inputs()
        config = self._config(stopnet=False, decoder_ssim_alpha=0.0, postnet_ssim_alpha=0.0)
        output = self._forward(TacotronLoss(config), decoder_output, mel_input, output_lens)
        self.assertAlmostEqual(output["loss"].item(), output["decoder_loss"].item(), places=6)


class AlignTTSLossTests(unittest.TestCase):
    def test_phase_2(self):
        T.manual_seed(0)
        decoder_output = T.rand(2, 40, 24)
        decoder_target = T.rand(2, 40, 24)
        decoder_lens = T.tensor([40, 31])
        input_lens = T.tensor([6, 4])
        logp = T.log_softmax(T.randn(2, 6, 40), dim=1)
        layer = AlignTTSLoss(AlignTTSConfig())
        output = layer(logp, decoder_output, decoder_target, decoder_lens, None, None, input_lens, phase=2)
        self.assertGreater(output["loss_l1"].item(), 0.0)
        self.assertGreater(output["mdn_loss"].item(), 0.0)
