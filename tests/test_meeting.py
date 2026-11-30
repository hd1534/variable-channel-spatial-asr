"""The meeting model: scenes, invariances, masking, losses, resume and hard-set scoring."""

from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy  # noqa: F401
    import soundfile  # noqa: F401
    import torch
except ImportError:
    raise unittest.SkipTest("numpy, scipy, soundfile and torch are required") from None

import eval_hard
import make_eval_hard
from meeting import train as mt
from meeting.bank import MeetingBank, Rooms, build
from meeting.config import MeetingConfig
from meeting.loss import azimuth_targets, hidden_mic_loss, match, talker_loss, voice_hiding
from meeting.model import LAG_STEP, MAX_LAG, PAIRS, MeetingModel, VoiceEncoder, decode, features, pair_delays
from meeting.scenes import collate, draw
from training.corpus import synthetic_corpus

REPO = Path(__file__).resolve().parent.parent
SMOKE = REPO / "configs" / "meeting" / "smoke.json"


class TestMeeting(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg = MeetingConfig.load(SMOKE)
        cls.bank = build(MeetingBank(3, 2, "fallback_ism"), Path(cls.tmp.name), workers=1, log=lambda *_: None)
        cls.rooms, cls.corpus = Rooms(cls.bank), synthetic_corpus(8, 6)
        torch.manual_seed(0)
        cls.model = MeetingModel(cls.cfg).eval()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def draw(self, seed: int = 0, **kw):  # noqa: ANN003, ANN202
        args = dict(seconds=12.0, n_talkers=3, twin=False, noisy=False, snr_db=10.0, move=False, overlap=False)
        return draw(random.Random(seed), self.corpus, self.rooms, self.cfg, **{**args, **kw})

    def batch(self, masks: list[str], **kw):  # noqa: ANN003, ANN202
        items = []
        for i, m in enumerate(masks):
            it = self.draw(i, **kw)
            it["mask"] = np.array([c == "1" for c in m])
            items.append(it)
        return mt.prepare(collate(items), VoiceEncoder("stub", "cpu"), "cpu")

    # -- scenes
    def test_everyone_speaks_and_nobody_overlaps_by_default(self) -> None:
        for n in range(2, 7):
            it = self.draw(n, n_talkers=n, seconds=30.0)
            self.assertEqual(int(it["present"].sum()), n)
            self.assertLessEqual(int(it["activity"].sum(0).max()), 2)  # one token may straddle a change
            self.assertLess(float((it["activity"].sum(0) > 1).mean()), 0.02)

    def test_overlap_is_drawn_when_asked(self) -> None:
        share = [float((self.draw(i, seconds=30.0, overlap=True)["activity"].sum(0) > 1).mean()) for i in range(6)]
        self.assertGreater(max(share), 0.02)

    def test_talkers_stand_at_different_places_and_only_move_when_asked(self) -> None:
        still, moving = self.draw(1), self.draw(1, move=True)
        self.assertEqual(int(still["variant"].max()), 0)
        self.assertEqual(int(moving["variant"].max()), 1)
        self.assertEqual(len({tuple(v) for v in still["xy"][:3].tolist()}), 3)

    def test_twins_use_one_speaker_and_disjoint_utterances(self) -> None:
        seen: list[list[str]] = []

        class Spy:
            speakers, sex, by_speaker, synthetic = self.corpus.speakers, {}, self.corpus.by_speaker, True
            n_samples = staticmethod(self.corpus.n_samples)

            @staticmethod
            def read(utt, start=0, stop=None):  # noqa: ANN001, ANN205
                seen.append([utt.speaker, utt.utt_id])
                return self.corpus.read(utt, start, stop)

        draw(random.Random(4), Spy, self.rooms, self.cfg, seconds=12.0, n_talkers=2, twin=True, noisy=False, snr_db=10.0,
             move=False, overlap=False)
        self.assertEqual(len({s for s, _ in seen}), 1)
        self.assertGreater(len({u for _, u in seen}), 1)

    # -- model
    def test_delays_have_the_expected_sign_and_size(self) -> None:
        x = torch.randn(1, 40000)
        a = torch.zeros(1, 4, 40000)
        a[0, 0], a[0, 1, 3:] = x, x[0, :-3]
        peak = pair_delays(a)[0, PAIRS.index((1, 0))].mean(0).argmax().item() * LAG_STEP - MAX_LAG
        self.assertEqual(peak, 3.0)

    def test_microphone_order_does_not_matter(self) -> None:
        b = self.batch(["1111"])
        order = [2, 0, 3, 1]
        c = {**b, "gcc": pair_delays(b["audio"][:, order]), "mic_xy": b["mic_xy"][:, order]}
        with torch.no_grad():
            one, two = mt.run_model(self.model, b), mt.run_model(self.model, c)
        torch.testing.assert_close(one["layers"][-1]["activity"], two["layers"][-1]["activity"], atol=1e-3, rtol=1e-3)

    def test_inactive_microphones_are_not_read(self) -> None:
        b = self.batch(["1010"])
        noise = b["audio"].clone()
        noise[:, [1, 3]] = torch.randn_like(noise[:, [1, 3]])
        c = {**b, "gcc": pair_delays(noise)}
        with torch.no_grad():
            one, two = mt.run_model(self.model, b), mt.run_model(self.model, c)
        torch.testing.assert_close(one["layers"][-1]["activity"], two["layers"][-1]["activity"], atol=1e-4, rtol=1e-4)

    def test_one_microphone_gives_constant_input_to_the_position_stream(self) -> None:
        b = self.batch(["1000"])
        with torch.no_grad():
            tokens = self.model.pair_out(torch.zeros(1, self.cfg.d_pair))
            s = self.model.position_tokens(b["gcc"], b["mic_xy"], b["mask"])
            t = self.model.position_tokens(torch.randn_like(b["gcc"]), b["mic_xy"] * 3, b["mask"])
        self.assertEqual(tokens.shape[-1], self.cfg.d_model)
        torch.testing.assert_close(s, t)

    def test_any_length_runs_and_the_model_is_finite_in_every_subset(self) -> None:
        for masks in (["1000", "1111"], ["0110", "1110"]):
            b = self.batch(masks, seconds=9.0)
            with torch.no_grad():
                out = mt.run_model(self.model, b)
            self.assertTrue(all(torch.isfinite(v).all() for layer in out["layers"] for v in layer.values()))
            self.assertEqual(out["layers"][-1]["activity"].shape[-1], 72)

    def test_hidden_voice_tokens_cannot_change_the_output(self) -> None:
        b = self.batch(["1111"])
        hidden = torch.ones(1, b["mel"].shape[1], dtype=torch.bool)
        c = {**b, "voice": torch.randn_like(b["voice"]), "mel": torch.randn_like(b["mel"])}
        with torch.no_grad():
            one, two = mt.run_model(self.model, b, hidden), mt.run_model(self.model, c, hidden)
        torch.testing.assert_close(one["layers"][-1]["activity"], two["layers"][-1]["activity"])

    def test_voice_is_never_hidden_with_one_microphone(self) -> None:
        cfg = MeetingConfig("x", voice_span_mask=0.3, voice_full_mask_prob=0.5)
        mask = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.bool)
        for _ in range(20):
            hide = voice_hiding(mask, 80, cfg)
            self.assertFalse(bool(hide[0].any()))
            self.assertGreaterEqual(float(hide[1].float().mean()), 0.3)

    # -- losses
    def test_matching_picks_the_right_queries(self) -> None:
        act = torch.zeros(1, 6, 8, dtype=torch.bool)
        act[0, 0, :4], act[0, 1, 4:] = True, True
        logits = torch.full((1, 8, 8), -6.0)
        logits[0, 5, 4:], logits[0, 2, :4] = 6.0, 6.0
        (q, t), = match({"activity": logits, "exist": torch.zeros(1, 8)}, act, act.any(2))
        self.assertEqual(dict(zip(t.tolist(), q.tolist())), {0: 2, 1: 5})

    def test_a_perfect_answer_costs_little(self) -> None:
        cfg = MeetingConfig("x", use_space=False)
        act = torch.zeros(1, 6, 16, dtype=torch.bool)
        act[0, 0, :8], act[0, 1, 8:] = True, True
        batch = {"activity": act, "present": act.any(2), "xy": torch.zeros(1, 6, 2), "mask": torch.ones(1, 4, dtype=torch.bool)}
        good, bad = torch.full((1, 8, 16), -8.0), torch.full((1, 8, 16), 8.0)
        good[0, 0, :8], good[0, 1, 8:] = 8.0, 8.0
        e = torch.full((1, 8), -8.0)
        e[0, :2] = 8.0
        layer = {"exist": e, "azimuth": torch.zeros(1, 8, 36), "distance": torch.zeros(1, 8, 8)}
        fine = talker_loss({"layers": [{**layer, "activity": good}]}, batch, cfg)[0]
        self.assertLess(float(fine), 0.05)
        self.assertGreater(float(talker_loss({"layers": [{**layer, "activity": bad}]}, batch, cfg)[0]), 1.0)

    def test_azimuth_targets_turn_with_the_coordinates(self) -> None:
        xy = torch.tensor([[1.0, 0.2]])
        a = math.radians(90.0)
        turned = torch.tensor([[-0.2, 1.0]])
        torch.testing.assert_close(azimuth_targets(xy, 36).roll(round(math.degrees(a) / 10), -1), azimuth_targets(turned, 36))

    def test_hidden_microphone_is_asked_for_only_with_two_given(self) -> None:
        b = self.batch(["1000", "1111"])
        out = mt.run_model(self.model, b)
        self.assertEqual(hidden_mic_loss(self.model, out, b, b["gcc"], self.cfg)[1], {})
        b = self.batch(["1100"])
        out = mt.run_model(self.model, b)
        loss, stats = hidden_mic_loss(self.model, out, b, b["gcc"], self.cfg)
        self.assertEqual(set(stats), {"mic_acc", "mic_copy_acc"})
        loss.backward()

    def test_hidden_microphone_loss_rewards_knowing_who_speaks_from_where(self) -> None:
        """One pattern for everyone costs more than, and picks fewer than, each talker's own pattern."""
        b = self.batch(["1110"])
        ref, hid = 0, 3
        act = b["activity"][0]
        alone = act.sum(0) == 1
        pattern = b["gcc"][0, PAIRS.index((ref, hid))]
        centred = pattern - pattern[alone].mean(0)
        own = torch.zeros(1, act.shape[1], centred.shape[-1])
        for j in range(3):
            t = act[j] & alone
            own[0, t] = centred[t].mean(0)

        class Oracle:
            def predict_hidden_mic(self, tokens, offset):  # noqa: ANN001, ANN202
                return tokens

        cfg = MeetingConfig("x", mic_negatives=7)
        torch.manual_seed(0)
        same = own.mean((0, 1), keepdim=True).expand_as(own) + 1e-3
        good = [hidden_mic_loss(Oracle(), {"position_tokens": own}, b, b["gcc"], cfg) for _ in range(10)]
        flat = [hidden_mic_loss(Oracle(), {"position_tokens": same}, b, b["gcc"], cfg) for _ in range(10)]
        mean = lambda r, k: float(np.mean([v[1][k] for v in r]))  # noqa: E731
        self.assertGreater(mean(good, "mic_acc"), mean(flat, "mic_acc") + 0.2)
        self.assertLess(float(np.mean([float(v[0]) for v in good])), float(np.mean([float(v[0]) for v in flat])))
        self.assertLess(mean(flat, "mic_acc"), 0.7)

    def test_removing_a_stream_changes_only_that_stream(self) -> None:
        b = self.batch(["1111"])
        with torch.no_grad():
            full = mt.run_without(self.model, b, "nothing")["layers"][-1]["activity"]
            blind = mt.run_without(self.model, b, "voice")["layers"][-1]["activity"]
            other = mt.run_without(self.model, {**b, "voice": -b["voice"], "mel": b["mel"] * 2}, "voice")["layers"][-1]["activity"]
            flat = mt.run_without(self.model, {**b, "gcc": b["gcc"] * 3}, "space")["layers"][-1]["activity"]
            same = mt.run_without(self.model, b, "space")["layers"][-1]["activity"]
        self.assertGreater(float((full - blind).abs().max()), 0)
        torch.testing.assert_close(blind, other)
        torch.testing.assert_close(flat, same)

    def test_thresholds_move_the_number_of_talkers(self) -> None:
        act = torch.full((1, 8, 16), -5.0)
        act[0, 3, :8], act[0, 6, 8:] = 5.0, 5.0
        e = torch.full((1, 8), -5.0)
        e[0, 3], e[0, 6] = 2.5, 0.5
        out = {"layers": [{"activity": act, "exist": e, "azimuth": torch.zeros(1, 8, 36)}]}
        self.assertEqual([decode(out, exist_at=t)[0]["n"] for t in (0.0, 1.0)], [2, 1])
        self.assertEqual(decode(out)[0]["speaking"].sum(1).tolist(), [4, 4])

    def test_choosing_thresholds_prefers_the_right_answer(self) -> None:
        act = torch.full((1, 8, 16), -5.0)
        act[0, 3, :8], act[0, 6, 8:], act[0, 1, 8:12] = 5.0, 5.0, 8.0  # query 1 is a false talker of low confidence
        e = torch.full((1, 8), -5.0)
        e[0, 3], e[0, 6], e[0, 1] = 3.0, 3.0, 0.7
        truth = np.array([0] * 4 + [1] * 4)
        row = {"kind": "easy", "M": 4, "n": 2, "without": "nothing", "xy": np.ones((6, 2)), "truth": truth,
               "speaking": np.stack([truth == 0, truth == 1]),
               "answer": {"activity": act, "exist": e, "azimuth": torch.zeros(1, 8, 36)}}
        self.assertGreater(mt.choose_thresholds([row])["exist_at"], 0.7 - 1e-6)

    def test_same_place_puts_the_second_talker_on_the_first_seat(self) -> None:
        it = self.draw(2, same_place=True)
        np.testing.assert_array_equal(it["xy"][0], it["xy"][1])
        np.testing.assert_array_equal(it["rir"][0], it["rir"][1])
        self.assertEqual(len({tuple(v) for v in it["xy"][:3].tolist()}), 2)

    def test_swapping_seats_separates_voice_and_place(self) -> None:
        it = self.draw(5, seconds=40.0, swap=True, turn_max=2.0)
        place, voice = mt.window_truth(it["activity"]), mt.window_truth(it["voice_activity"])
        self.assertTrue(((place >= 0) == (voice >= 0)).mean() > 0.97)
        both = (place >= 0) & (voice >= 0)
        self.assertLess(eval_hard.speaker_accuracy(place[both], voice[both]), 0.8)
        plain = self.draw(5, seconds=40.0, turn_max=2.0)
        np.testing.assert_array_equal(plain["activity"], plain["voice_activity"])

    def test_followed_tells_a_place_answer_from_a_voice_answer(self) -> None:
        place, voice = np.array([0, 0, 1, 1, 0, 0, 1, 1]), np.array([0, 1, 0, 1, 0, 1, 0, 1])

        def answer(truth: np.ndarray) -> dict:
            act = torch.full((1, 8, 16), -5.0)
            for j in (0, 1):
                act[0, j, np.repeat(truth == j, 2)] = 5.0
            e = torch.full((1, 8), -5.0)
            e[0, :2] = 5.0
            return {"activity": act, "exist": e, "azimuth": torch.zeros(1, 8, 36)}

        for truth, key in ((place, "follows_place"), (voice, "follows_voice")):
            row = {"M": 4, "truth": place, "truth_voice": voice, "answer": answer(truth)}
            got = mt.followed([row], 0.0, 0.5)["4"]
            self.assertEqual(got[key], 1.0)
            self.assertLess(got["follows_voice" if key == "follows_place" else "follows_place"], 1.0)

    def test_tuning_sessions_are_not_the_reported_ones(self) -> None:
        from meeting.scenes import ValSessions

        a = ValSessions(self.cfg, self.corpus, self.bank, False)[0]
        t = ValSessions(self.cfg, self.corpus, self.bank, False, False, mt.TUNING_SHIFT)[0]
        self.assertFalse(np.array_equal(a["dry"], t["dry"]))

    def test_rotation_keeps_geometry(self) -> None:
        b = self.batch(["1111"])
        before = (b["xy"][:, :3] - b["mic_xy"][:, :3]).norm(dim=-1)
        mt.rotate(b)
        torch.testing.assert_close((b["xy"][:, :3] - b["mic_xy"][:, :3]).norm(dim=-1), before, atol=1e-5, rtol=1e-5)

    def test_decode_reports_talkers_that_speak(self) -> None:
        act = torch.full((1, 8, 16), -5.0)
        act[0, 3, :8], act[0, 6, 8:] = 5.0, 5.0
        e = torch.full((1, 8), -5.0)
        e[0, [3, 6, 7]] = 5.0  # query 7 says it exists but never wins a window
        got = decode({"layers": [{"activity": act, "exist": e, "azimuth": torch.zeros(1, 8, 36)}]})[0]
        self.assertEqual((got["n"], got["talkers"].tolist()), (2, [0, 0, 0, 0, 1, 1, 1, 1]))

    # -- runs
    def test_train_resume_and_score_on_a_hard_set(self) -> None:
        root = Path(self.tmp.name)
        cfg = MeetingConfig.load(SMOKE)
        run = root / "run"
        half = MeetingConfig.load(SMOKE, {"max_steps": 2})
        mt.train(half, root, run, root / "banks", "cpu", log=lambda *_: None)
        self.assertFalse(mt.run_is_complete(run, cfg))
        summary = mt.train(cfg, root, run, root / "banks", "cpu", log=lambda *_: None)
        self.assertEqual(summary["trained_steps"], 4)
        self.assertTrue(mt.run_is_complete(run, cfg))
        self.assertEqual(set(summary["without"]), set(mt.WITHOUT))
        self.assertIn("overlap", summary["val"])
        self.assertIn("same_place", summary["val"])
        self.assertIn("follows_voice", summary["followed"]["4"])
        self.assertIn("exist_at", summary["thresholds"])
        with self.assertRaises(SystemExit):
            mt.train(MeetingConfig.load(SMOKE, {"lr": 0.5}), root, run, root / "banks", "cpu", log=lambda *_: None)
        sets = make_eval_hard.generate(root / "hard", 2, 5, None, "fallback_ism", True, 1, pairs=["twin"], counts=(2, 3),
                                       log=lambda *_: None)
        out = root / "r.json"
        eval_hard.main(["model", "--set", str(sets["twin-clean"]), "--run", str(run), "--device", "cpu", "--limit", "1",
                        "--out", str(out)])
        report = json.loads(out.read_text())
        self.assertEqual(report["summary"]["all"]["n"], 6)
        self.assertEqual(report["observation_mode"], "full_audio")


if __name__ == "__main__":
    unittest.main()
