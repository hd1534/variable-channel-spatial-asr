"""Separation, cutting, transcription cache and cpWER of the meeting model's answers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy  # noqa: F401
    import soundfile as sf
    import torch
except ImportError:
    raise unittest.SkipTest("numpy, scipy, soundfile and torch are required") from None

import eval_hard
import gss
import make_eval_hard as hard
import meeting_asr as ma

SR = 16000


def two_talkers(seed: int, delays: tuple[int, int] = (-3, 4)):  # noqa: ANN201
    """Two amplitude-modulated noises reaching four microphones with different delays; 2 s + 2 s overlap + 2 s."""
    rng = np.random.default_rng(seed)
    images = []
    for k, d in enumerate(delays):
        x = np.convolve(rng.normal(size=6 * SR), np.ones(4) / 2, "same") * (1 + np.sin(2 * np.pi * (3 + k) * np.arange(6 * SR) / SR))
        on = np.zeros(6 * SR)
        on[k * 2 * SR : (k * 2 + 4) * SR] = 1
        images.append(np.stack([np.roll(x * on, d * m) for m in range(4)]) * 0.05)
    images = np.stack(images)
    active = np.zeros((2, 24), dtype=bool)
    active[0, :16], active[1, 8:] = True, True
    return images, images.sum(0) + rng.normal(size=images[0].shape) * 0.002, active


def si_sdr(y, s):  # noqa: ANN001, ANN201
    a = (y @ s) / (s @ s) * s
    return 10 * np.log10((a @ a) / ((y - a) @ (y - a)))


class TestSeparation(unittest.TestCase):
    def test_overlapped_speech_is_separated_with_two_and_four_microphones(self) -> None:
        for channels in ([0, 2], [0, 1, 2, 3]):
            images, mix, active = two_talkers(0)
            ys = gss.separate(torch.tensor(mix[channels], dtype=torch.float32), torch.tensor(active), [(0, 0.0, 4.0), (1, 2.0, 6.0)])
            for k, (y, a) in enumerate(zip(ys, (0, 2))):
                both = slice(int(2.2 * SR) - a * SR, int(3.8 * SR) - a * SR)
                ref = images[k, channels[0], int(2.2 * SR) : int(3.8 * SR)]
                before = si_sdr(mix[channels[0], int(2.2 * SR) : int(3.8 * SR)], ref)
                self.assertGreater(si_sdr(y.numpy()[both], ref), before + 5, (channels, k))

    def test_silent_talkers_get_no_mask_and_posteriors_add_up(self) -> None:
        _, mix, active = two_talkers(1)
        X = gss._stft(torch.tensor(mix, dtype=torch.float32))
        prior = gss.frame_activity(torch.tensor(active), X.shape[-1])
        g = gss.masks(X, prior, 3)
        self.assertEqual(float((g[:2] * ~prior[:, None]).abs().max()), 0.0)
        torch.testing.assert_close(g.sum(0), torch.ones_like(g[0]), atol=1e-4, rtol=1e-4)

    def test_one_microphone_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            gss.separate(torch.zeros(1, SR), torch.ones(1, 4, dtype=torch.bool), [(0, 0.0, 1.0)])


class TestPieces(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.sets = hard.generate(cls.root / "hard", 2, 5, None, "fallback_ism", True, 1, pairs=["overlap"], counts=(2, 3), log=lambda *_: None)
        cls.set = cls.sets["overlap-clean"]
        cls.truth = {r["case_id"]: r for r in eval_hard.read_set(cls.set)[0]}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_perfect_transcripts_of_reference_pieces_score_by_words(self) -> None:
        work = self.root / "cut"
        n = ma.make_pieces(self.set, work, "cut", None, "cpu", 1, masks=["1000", "1111"])
        self.assertGreater(n, 0)
        rows = [json.loads(x) for x in (work / "pieces.jsonl").read_text().splitlines()]
        self.assertEqual([r["M"] for r in rows], [1, 4])
        # both masks read microphone 0: the same sound is stored once
        self.assertEqual({p["key"] for p in rows[0]["pieces"]}, {p["key"] for p in rows[1]["pieces"]})
        want = self.truth[rows[0]["case_id"]]["final_transcripts_reference"]
        said = {}
        for p in rows[0]["pieces"]:  # everything a talker says goes to that talker's first piece
            said[p["key"]] = "" if p["talker"] in {q["talker"] for q in rows[0]["pieces"] if q["start"] < p["start"]} else want[f"spk_{p['talker']}"]
        texts = self.root / "t.jsonl"
        texts.write_text("".join(json.dumps({"key": k, "text": t}) + "\n" for k, t in said.items()))
        report = ma.score(work, self.set, texts)
        self.assertEqual(report["summary"]["all"]["cpwer"], 0.0)
        self.assertEqual(set(report["summary"]["by_mask"]), {"1000", "1111"})
        self.assertIsNone(report["summary"]["all"]["spk_acc"])

    def test_separated_pieces_need_two_microphones(self) -> None:
        work = self.root / "gss"
        ma.make_pieces(self.set, work, "gss", None, "cpu", 1, masks=["1000", "1100"])
        rows = [json.loads(x) for x in (work / "pieces.jsonl").read_text().splitlines()]
        self.assertEqual([r["M"] for r in rows], [2])
        for p in rows[0]["pieces"]:
            y, sr = sf.read(work / "audio" / f"{p['key']}.wav")
            self.assertEqual(sr, SR)
            self.assertAlmostEqual(len(y) / SR, p["end"] - p["start"], delta=0.01)

    def test_only_missing_pieces_are_transcribed_and_a_torn_line_is_redone(self) -> None:
        work, texts = self.root / "again", self.root / "again.jsonl"
        ma.make_pieces(self.set, work, "cut", None, "cpu", 1, masks=["1000"])
        calls = []
        ma.transcribe([work], texts, lambda x, sr: calls.append(len(x)) or "hello", log=lambda *a, **k: None)
        n = len(calls)
        texts.write_text(texts.read_text()[:-10])
        ma.transcribe([work, work], texts, lambda x, sr: calls.append(len(x)) or "hello", log=lambda *a, **k: None)
        self.assertEqual(len(calls), n + 1)
        ma.score(work, self.set, texts)
        with self.assertRaises(SystemExit):
            ma.score(work, self.set, self.root / "none.jsonl")


if __name__ == "__main__":
    unittest.main()
