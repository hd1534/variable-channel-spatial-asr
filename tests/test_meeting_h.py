"""The ASR encoder written out in plain torch, and the meeting model that reads its states."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy  # noqa: F401
    import torch
except ImportError:
    raise unittest.SkipTest("numpy, scipy and torch are required") from None

import modern_asr
from meeting import train as mt
from meeting import asr as ma
from meeting.config import MeetingConfig
from meeting.model import MeetingModel, VoiceEncoder, features

REPO = Path(__file__).resolve().parent.parent
SMOKE = REPO / "configs" / "meeting" / "smoke.json"


class TestEncoder(unittest.TestCase):
    def test_the_weights_are_those_of_the_shared_transcriber(self) -> None:
        self.assertEqual((ma.ASR_MODEL, ma.ASR_REVISION), (modern_asr.QWEN_MODEL, modern_asr.QWEN_REVISION))

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "transformers not installed")
    def test_log_mel_is_whispers(self) -> None:
        from transformers import WhisperFeatureExtractor

        wave = np.random.default_rng(0).normal(size=16000 * 5).astype(np.float32) * 0.1
        wave[30000:40000] = 0
        want = WhisperFeatureExtractor(feature_size=128)(wave, sampling_rate=16000, padding=True, truncation=False,
                                                         return_tensors="pt").input_features[0]
        got = ma.whisper_log_mel(torch.tensor(wave)[None])[0]
        torch.testing.assert_close(got, want[:, : got.shape[1]].float(), atol=2e-3, rtol=1e-3)

    def test_thirteen_tokens_a_second_and_the_published_names(self) -> None:
        tower = ma.AudioTower(32, 2, 64, 2, 4, 8)
        self.assertEqual(tower.embed(torch.randn(2, 128, 300)).shape, (2, 39, 32))
        full = {k: v.shape for k, v in ma.AudioTower(layers=1, conv=480).state_dict().items()}
        self.assertEqual(full["layers.0.self_attn.k_proj.weight"], (1024, 1024))
        self.assertEqual(full["conv_out.weight"], (1024, 480 * 16))
        self.assertEqual(full["proj2.weight"], (2048, 1024))
        self.assertNotIn("positions", full)
        self.assertEqual(len(ma.AudioTower(layers=24, conv=1, d=32, heads=2, ffn=8, out=8).state_dict()), 397)

    def test_states_follow_the_sound_in_time_and_the_batch_does_not_matter(self) -> None:
        enc = ma.AsrEncoder("stub", "cpu")
        a, b = torch.randn(1, 16000 * 4 + 500) * 0.1, torch.randn(1, 16000 * 4 + 500) * 0.1
        out = enc(torch.cat([a, b]), 32)
        self.assertEqual(out.shape, (2, 3, 32, 32))
        torch.testing.assert_close(out[1:], enc(b, 32), atol=2e-4, rtol=2e-4)
        self.assertFalse(any(p.requires_grad for p in enc.tower.parameters()))

    def test_time_is_read_at_token_centres(self) -> None:
        enc = ma.AsrEncoder("stub", "cpu")
        x = torch.zeros(1, 16000 * 10)
        x[:, 16000 * 6 :] = torch.randn(16000 * 4)
        enc.tower.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(6)])
        enc.tower.positions.zero_()  # the edges of every second still stand out a little (0.5 of the change)
        s = enc(x, 80)[0, 0]
        d = (s - s[8:40].mean(0)).norm(dim=-1)
        first = 8 + int((d[8:] > 0.8 * d[60:].mean()).nonzero()[0])
        self.assertAlmostEqual((first + 0.5) * 0.125, 6.0, delta=0.2)


class TestMeetingH(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cfg = MeetingConfig.load(SMOKE, {"asr": "stub"})
        self.encoder = VoiceEncoder("stub", "cpu", asr="stub")
        self.mask = torch.ones(2, 4, dtype=torch.bool)
        self.b = {**features(torch.randn(2, 4, 16000 * 6) * 0.1, self.mask, self.encoder), "mask": self.mask,
                  "mic_xy": torch.randn(2, 4, 2)}

    def test_existing_settings_keep_their_fingerprint(self) -> None:
        for name, want in (("meeting_b", "9a81bbfb83411b9d"), ("meeting_b_nolevel", "eae2427a433fc3b2"),
                           ("meeting_b12", "38d68e1ed4116500"), ("meeting_voice", "2611b02678b2708f")):
            self.assertEqual(MeetingConfig.load(REPO / "configs" / "meeting" / f"{name}.json").fingerprint(), want, name)
        self.assertNotEqual(MeetingConfig.load(REPO / "configs" / "meeting" / "meeting_h.json").fingerprint(), "9a81bbfb83411b9d")

    def test_it_starts_as_the_model_without_it_and_can_learn(self) -> None:
        model = MeetingModel(self.cfg).eval()
        a = mt.run_model(model, self.b)["layers"][-1]["activity"]
        torch.testing.assert_close(a, mt.run_without(model, self.b, "asr")["layers"][-1]["activity"])
        mt.run_model(model, self.b)["layers"][-1]["activity"].sum().backward()
        self.assertGreater(float(model.asr_in[1].weight.grad.abs().max()), 0.0)

    def test_hidden_voice_hides_the_asr_states_too(self) -> None:
        model = MeetingModel(self.cfg).eval()
        torch.nn.init.normal_(model.asr_in[1].weight)
        hidden = torch.ones(2, 48, dtype=torch.bool)
        other = {**self.b, "asr": torch.randn_like(self.b["asr"])}
        out = [mt.run_model(model, b, hidden)["layers"][-1]["activity"] for b in (self.b, other)]
        torch.testing.assert_close(*out)
        seen = [mt.run_model(model, b)["layers"][-1]["activity"] for b in (self.b, other)]
        self.assertGreater(float((seen[0] - seen[1]).abs().max()), 1e-3)

    def test_a_run_trains_and_reports_what_is_left_without_the_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = MeetingConfig.load(SMOKE, {"asr": "stub", "max_steps": 2})
            summary = mt.train(cfg, Path(tmp), Path(tmp, "run"), Path(tmp, "banks"), "cpu", log=lambda *_: None)
            self.assertIn("asr", summary["without"])
            self.assertAlmostEqual(sum(summary["asr_mix"]), 1.0, places=2)
            model, _, _ = mt.load_best(Path(tmp, "run"), "cpu")
            self.assertGreater(float(model.asr_in[1].weight.detach().abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
