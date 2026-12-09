"""meeting_x and meeting_m: one place for two voices, the smaller ASR encoder, starting from a near model, and teachers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy  # noqa: F401
    import torch
except ImportError:
    raise unittest.SkipTest("numpy, scipy and torch are required") from None

from meeting import train as mt
from meeting.asr import asr_shape
from meeting.config import MeetingConfig
from meeting.model import MeetingModel
from meeting.scenes import TrainStream
from meeting.teacher import Teacher, affinity_loss, query_loss, talker_share

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "configs" / "meeting"
SMOKE = CONFIGS / "smoke.json"


class TestSettings(unittest.TestCase):
    def test_new_settings_leave_earlier_runs_alone(self) -> None:
        for name, want in (("meeting_b", "9a81bbfb83411b9d"), ("meeting_voice", "2611b02678b2708f"), ("meeting_h", "c9b4a919a07177fd")):
            self.assertEqual(MeetingConfig.load(CONFIGS / f"{name}.json").fingerprint(), want, name)

    def test_the_two_runs_are_what_the_designs_say(self) -> None:
        x, m = (MeetingConfig.load(CONFIGS / f"meeting_{n}.json") for n in ("x", "m"))
        for cfg in (x, m):
            self.assertEqual(cfg.m_weights, (2, 2, 1, 1))
            self.assertFalse(cfg.use_level)
            self.assertEqual(cfg.same_place_prob, 0.15)
        self.assertEqual((x.asr, x.distill, x.max_steps), ("qwen", "affinity", 20000))
        self.assertEqual((m.asr, m.distill, m.max_steps), ("qwen0.6", "queries", 10000))
        smoke = MeetingConfig.load(CONFIGS / "meeting_m_smoke.json")
        self.assertEqual((smoke.asr, smoke.distill), (m.asr, m.distill))

    def test_unknown_values_are_refused(self) -> None:
        for bad in ({"asr": "whisper"}, {"distill": "logits"}, {"same_place_prob": 2.0}):
            with self.assertRaises(ValueError):
                MeetingConfig("x", **bad)


class TestScenes(unittest.TestCase):
    def test_one_seat_for_two_voices_is_drawn_but_never_with_a_twin(self) -> None:
        import meeting.scenes as ms

        cfg = MeetingConfig("x", twin_prob=0.5, same_place_prob=0.5)
        seen = []

        def fake(rng, *args, **kw):  # noqa: ANN001, ANN002, ANN003
            seen.append(kw)
            return {"dry": np.zeros(1)}

        old = ms.draw, ms.Rooms
        ms.draw, ms.Rooms = fake, (lambda bank: None)
        try:
            items = TrainStream(cfg, None, "bank").items(0)
            for _ in range(400):
                next(items)
        finally:
            ms.draw, ms.Rooms = old
        self.assertGreater(sum(k["same_place"] for k in seen), 50)
        self.assertFalse(any(k["same_place"] and k["twin"] for k in seen))


class TestSmallEncoder(unittest.TestCase):
    def test_the_phone_encoder_is_narrower_and_read_at_six_layers(self) -> None:
        self.assertEqual(asr_shape("qwen"), (1024, 6))
        self.assertEqual(asr_shape("qwen0.6"), (896, 6))
        model = MeetingModel(MeetingConfig.load(SMOKE, {"asr": "qwen0.6"}))
        self.assertEqual(model.asr_in[1].in_features, 896)

    def test_a_near_model_gives_every_weight_it_has_in_the_same_shape(self) -> None:
        old = MeetingModel(MeetingConfig.load(SMOKE, {"asr": "qwen"}))
        new = MeetingModel(MeetingConfig.load(SMOKE, {"asr": "qwen0.6", "use_level": False}))
        left = mt.load_matching(new, old.state_dict())
        self.assertEqual(left, ["asr_in.0.bias", "asr_in.0.weight", "asr_in.1.weight"])  # the bias is 64 wide either way
        torch.testing.assert_close(new.queries, old.queries)
        self.assertNotIn("raw_in.level.0.weight", new.state_dict())


def answer(order: list[int], T: int = 40, sharp: float = 8.0) -> dict[str, torch.Tensor]:
    """Queries ``order`` speak in turn (query k in the k-th quarter of the time); the others stay silent."""
    act = torch.full((1, 6, T), -sharp)
    for k, q in enumerate(order):
        act[0, q, k * T // len(order) : (k + 1) * T // len(order)] = sharp
    exist = torch.full((1, 6), -sharp)
    exist[0, order] = sharp
    return {"activity": act, "exist": exist}


class TestTeachers(unittest.TestCase):
    def setUp(self) -> None:
        self.batch = {"mask": torch.tensor([[True, False, False, False]]),
                      "activity": torch.tensor([[[True] * 20 + [False] * 20, [False] * 20 + [True] * 20]])}

    def test_query_numbers_do_not_matter_to_the_affinity(self) -> None:
        a, b = answer([0, 1]), answer([4, 2])
        torch.testing.assert_close(talker_share(**a) @ talker_share(**a).transpose(1, 2), talker_share(**b) @ talker_share(**b).transpose(1, 2))
        same, wrong = affinity_loss(b, a, self.batch), affinity_loss(answer([0, 0]), a, self.batch)
        self.assertLess(float(same), float(wrong))

    def test_the_affinity_runs_under_mixed_precision(self) -> None:
        # CUDA autocast refuses F.binary_cross_entropy; CPU autocast does not, so make it refuse here too.
        from unittest import mock

        a, b = answer([0, 1]), answer([4, 2])
        plain = affinity_loss(b, a, self.batch)
        half = {k: v.bfloat16() for k, v in b.items()}
        with mock.patch("torch.nn.functional.binary_cross_entropy", side_effect=RuntimeError("unsafe to autocast")), \
             torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = affinity_loss(half, a, self.batch)
        self.assertEqual(mixed.dtype, torch.float32)
        torch.testing.assert_close(mixed, plain, atol=0.05, rtol=0.05)

    def test_the_affinity_is_asked_only_of_one_microphone(self) -> None:
        many = {**self.batch, "mask": torch.ones(1, 4, dtype=torch.bool)}
        self.assertEqual(float(affinity_loss(answer([0, 0]), answer([0, 1]), many)), 0.0)

    def test_queries_follow_the_teacher_query_they_are_matched_to(self) -> None:
        teacher = answer([0, 1])
        same, renumbered, wrong = answer([0, 1]), answer([3, 5]), answer([1, 0])
        self.assertAlmostEqual(float(query_loss(same, teacher)), float(query_loss(renumbered, teacher)), places=5)
        self.assertLess(float(query_loss(same, teacher)), float(query_loss(answer([0, 0]), teacher)))
        self.assertAlmostEqual(float(query_loss(wrong, teacher)), float(query_loss(same, teacher)), places=5)  # just another numbering

    def test_a_run_follows_its_teacher_and_says_which(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mt.train(MeetingConfig.load(SMOKE, {"max_steps": 2, "asr": "stub"}), root, root / "t", root / "banks", "cpu", log=lambda *_: None)
            for kind, asr in (("queries", "stub"), ("affinity", "")):  # "" : the teacher reads its own encoder
                cfg = MeetingConfig.load(SMOKE, {"name": kind, "max_steps": 2, "asr": asr, "distill": kind, "use_level": False,
                                                 "m_weights": [1, 0, 0, 0] if kind == "affinity" else [1, 1, 1, 1]})
                lines: list[str] = []
                summary = mt.train(cfg, root, root / kind, root / "banks", "cpu", log=lines.append,
                                   start_from=root / "t" / "best.pt", teacher=root / "t" / "best.pt")
                self.assertTrue(summary["teacher"].endswith("best.pt"))
                self.assertTrue(any("started from" in x for x in lines))
                rows = (root / kind / "metrics.jsonl").read_text().splitlines()
                self.assertTrue(any('"distill"' in r for r in rows), kind)

    def test_a_teacher_without_settings_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                mt.train(MeetingConfig.load(SMOKE, {"max_steps": 1, "distill": "queries"}), root, root / "r", root / "banks", "cpu",
                         log=lambda *_: None)

    def test_the_teacher_is_frozen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mt.train(MeetingConfig.load(SMOKE, {"max_steps": 1}), root, root / "t", root / "banks", "cpu", log=lambda *_: None)
            t = Teacher(root / "t" / "best.pt", "cpu", MeetingConfig.load(SMOKE))
            self.assertFalse(any(p.requires_grad for p in t.model.parameters()))
            self.assertFalse(t.model.training)


class TestRecogniser(unittest.TestCase):
    def test_one_texts_file_holds_one_recogniser(self) -> None:
        from meeting_asr import same_recogniser

        with tempfile.TemporaryDirectory() as tmp:
            texts = Path(tmp, "texts.jsonl")
            same_recogniser(texts, "0.6B")
            same_recogniser(texts, "0.6B")
            with self.assertRaises(SystemExit):
                same_recogniser(texts, "1.7B")
            for name, size in (("old.jsonl", "1.7B"), ("older.jsonl", "0.6B")):
                Path(tmp, name).write_text('{"key": "a", "text": "hi"}\n')  # written before the mark, by 1.7B
                if size == "1.7B":
                    same_recogniser(Path(tmp, name), size)
                else:
                    with self.assertRaises(SystemExit):
                        same_recogniser(Path(tmp, name), size)


if __name__ == "__main__":
    unittest.main()
