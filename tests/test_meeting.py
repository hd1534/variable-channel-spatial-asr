"""The meeting model: scenes, invariances, masking, losses, resume and hard-set scoring."""

from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
import unittest.mock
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
from meeting.loss import azimuth_targets, hidden_mic_loss, match, raw_hiding, talker_loss, token_azimuth_loss, voice_hiding
from meeting.model import LAG_STEP, MAX_LAG, PAIRS, RAW_SIZE, MeetingModel, VoiceEncoder, circular_peak, decode, direction_map, features, pair_delays, pair_raw, voice_at_tokens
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

    def test_nobody_talks_over_themselves(self) -> None:
        from training.scenes import _TalkerReader

        class Reader(_TalkerReader):
            last_text = ""

        turns = 0
        for seed in range(20):
            said = self.draw(seed, seconds=30.0, n_talkers=2, overlap=True, turn_max=3.0, make_reader=Reader)["turns"]
            turns += len(said)
            for seat in (0, 1):
                mine = sorted((a, b) for k, a, b, _ in said if k == seat)
                self.assertTrue(all(x[1] <= y[0] for x, y in zip(mine, mine[1:])), seed)
        self.assertGreater(turns, 100)

    def test_talkers_stand_at_different_places_and_only_move_when_asked(self) -> None:
        still = self.draw(1)
        self.assertEqual(int(still["variant"].max()), 0)
        self.assertEqual(max(int(self.draw(k, move=True)["variant"].max()) for k in range(8)), 1)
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
        c = {**b, "gcc": pair_delays(b["audio"][:, order]), "raw": pair_raw(b["audio"][:, order]), "mic_xy": b["mic_xy"][:, order]}
        with torch.no_grad():
            one, two = mt.run_model(self.model, b), mt.run_model(self.model, c)
        torch.testing.assert_close(one["layers"][-1]["activity"], two["layers"][-1]["activity"], atol=1e-3, rtol=1e-3)

    def test_inactive_microphones_are_not_read(self) -> None:
        b = self.batch(["1010"])
        noise = b["audio"].clone()
        noise[:, [1, 3]] = torch.randn_like(noise[:, [1, 3]])
        c = {**b, "gcc": pair_delays(noise), "raw": pair_raw(noise)}
        with torch.no_grad():
            one, two = mt.run_model(self.model, b), mt.run_model(self.model, c)
        torch.testing.assert_close(one["layers"][-1]["activity"], two["layers"][-1]["activity"], atol=1e-4, rtol=1e-4)

    def test_one_microphone_gives_constant_input_to_the_position_stream(self) -> None:
        b = self.batch(["1000"])
        with torch.no_grad():
            tokens = self.model.pair_out(torch.zeros(1, self.cfg.d_pair))
            s = self.model.position_tokens(b["gcc"], b["mic_xy"], b["mask"], b["raw"])
            t = self.model.position_tokens(torch.randn_like(b["gcc"]), b["mic_xy"] * 3, b["mask"], torch.randn_like(b["raw"]))
        self.assertEqual(tokens.shape[-1], self.cfg.d_model)
        torch.testing.assert_close(s, t)

    def test_without_a_pair_there_is_no_dropout_noise_in_training(self) -> None:
        b = self.batch(["1000", "0010", "1111"])
        model = MeetingModel(self.cfg).train()
        s = model.position_tokens(b["gcc"], b["mic_xy"], b["mask"], b["raw"])
        self.assertEqual(float((s[:2] - s[:2, :1]).abs().max()), 0.0)
        torch.testing.assert_close(s[0], s[1])
        self.assertGreater(float(s[2].std(0).mean()), 0.01)
        voice = MeetingModel(MeetingConfig.load(SMOKE, {"use_space": False})).train()
        s = voice.position_tokens(b["gcc"], b["mic_xy"], b["mask"], b["raw"])
        self.assertEqual(float((s - s[:1, :1]).abs().max()), 0.0)

    def test_digital_silence_does_not_set_the_log_mel_scale(self) -> None:
        from meeting.model import log_mel

        rng = np.random.default_rng(0)
        x = torch.from_numpy(rng.normal(size=(1, 16000 * 4)).astype(np.float32)) * 0.1
        x[:, 32000:] = 0.0
        quiet = x.clone()
        quiet[:, 32000:] = torch.from_numpy(rng.normal(size=(1, 32000)).astype(np.float32)) * 0.1 * 10 ** (-75 / 20)
        self.assertLess(float((log_mel(x) - log_mel(quiet)).abs().max()), 0.1)

    def test_the_delays_are_as_large_as_the_raw_features_at_the_start(self) -> None:
        b = self.batch(["1111"])
        model = MeetingModel(MeetingConfig.load(REPO / "configs" / "meeting" / "meeting_b.json"))
        offset = torch.zeros(*b["gcc"].shape[:3], 2)
        rms = lambda x: float(x.detach().square().mean().sqrt())  # noqa: E731
        delays = rms(model.pair_in(torch.cat([b["gcc"] * 10, offset], -1)))
        raw = rms(model.raw_in["difference"](b["raw"][..., RAW_SIZE["phase"] : RAW_SIZE["phase"] + RAW_SIZE["difference"]]))
        self.assertGreater(delays, 0.5 * raw)

    def test_the_voice_control_differs_from_the_main_model_only_where_it_must(self) -> None:
        import dataclasses

        a, b = (dataclasses.asdict(MeetingConfig.load(REPO / "configs" / "meeting" / f"{n}.json")) for n in ("meeting_b", "meeting_voice"))
        self.assertEqual({k for k in a if a[k] != b[k]}, {"name", "use_space", "twin_prob", "voice_span_mask", "voice_full_mask_prob"})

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
        c = {**b, "voice": torch.randn_like(b["voice"]), "mel": torch.randn_like(b["mel"]), "raw": b["raw"].clone()}
        start = RAW_SIZE["phase"] + RAW_SIZE["difference"]
        c["raw"][..., start:] = torch.randn_like(c["raw"][..., start:])  # the microphones' levels hold the voice: hidden with it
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

    # -- bugs an external review found
    def test_a_talker_who_is_always_overlapped_is_not_dropped(self) -> None:
        act = torch.full((1, 8, 32), -5.0)
        act[0, 0, :24], act[0, 1, 8:20] = 5.0, 4.0  # the second never wins a window but speaks half as long
        e = torch.full((1, 8), -5.0)
        e[0, :2] = 3.0
        got = decode({"layers": [{"activity": act, "exist": e, "azimuth": torch.zeros(1, 8, 36)}]})[0]
        self.assertEqual(got["n"], 2)

    def test_two_queries_for_one_talker_count_once(self) -> None:
        act = torch.full((1, 8, 32), -5.0)
        act[0, 0, :24], act[0, 1, :24] = 5.0, 4.0
        e = torch.full((1, 8), -5.0)
        e[0, :2] = 3.0
        self.assertEqual(decode({"layers": [{"activity": act, "exist": e, "azimuth": torch.zeros(1, 8, 36)}]})[0]["n"], 1)

    def test_fallback_takes_the_most_active_query(self) -> None:
        act = torch.full((1, 8, 16), -5.0)
        act[0, 5] = -1.0  # nothing passes the threshold; query 5 comes closest
        e = torch.full((1, 8), 1.0)
        out = {"layers": [{"activity": act, "exist": e, "azimuth": torch.zeros(1, 8, 36)}]}
        out["layers"][0]["azimuth"][0, 5, 7] = 9.0
        got = decode(out)[0]
        self.assertEqual(got["n"], 1)
        self.assertAlmostEqual(float(got["azimuth_deg"][0]), 7 * 10 - 180 + 5, places=3)

    def test_a_perfect_token_answer_has_no_diarisation_error(self) -> None:
        """Boundaries inside a 0.25 s window: labels call it speech if either token is, so must the decoder."""
        it = self.draw(3, seconds=30.0)
        act = it["activity"]
        T = act.shape[1] // 2 * 2
        reference = act[:, :T].reshape(len(act), -1, 2).mean(-1) >= 0.5
        logits = torch.full((1, 8, T), -8.0)
        logits[0, :6] = torch.where(torch.from_numpy(act[:, :T]), 8.0, -8.0)
        e = torch.full((1, 8), -8.0)
        e[0, :6] = torch.where(torch.from_numpy(it["present"]), 8.0, -8.0)
        got = decode({"layers": [{"activity": logits, "exist": e, "azimuth": torch.zeros(1, 8, 36)}]})[0]
        for cut in (0.3, 0.5, 0.7):
            got = decode({"layers": [{"activity": logits, "exist": e, "azimuth": torch.zeros(1, 8, 36)}]}, 0.0, cut)[0]
            self.assertEqual(eval_hard.diarization_error(reference[it["present"]], got["speaking"]), 0.0)

    def test_overlap_error_keeps_the_pairing_of_the_whole_meeting(self) -> None:
        ref = np.array([[1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 1, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0]], bool)
        hyp = np.array([[1, 1, 1, 0, 0, 1, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 0, 1, 1]], bool)
        both = ref.sum(0) >= 2
        self.assertEqual(eval_hard.diarization_error(ref[:, both], hyp[:, both]), 0.0)  # its own pairing hides the confusion
        self.assertEqual(eval_hard.diarization_error(ref, hyp, both), 0.5)

    def test_a_moving_talker_is_labelled_where_they_stand(self) -> None:
        """The token direction follows the displaced copy the turn is rendered with."""
        copies = [0, 0]
        for seed in range(6):
            it = self.draw(seed, seconds=30.0, n_talkers=2, move=True)
            for t in np.flatnonzero(it["activity"].sum(0) == 1):
                seat = int(it["activity"][:, t].argmax())
                used = set(it["variant"][seat, t * 2000 : (t + 1) * 2000][it["dry"][seat, t * 2000 : (t + 1) * 2000] != 0].tolist())
                if len(used) != 1:
                    continue  # the token straddles two turns
                copy = used.pop()
                options = [m["xy_m"][p][copy] for m in self.rooms.meta for p in range(len(m["xy_m"]))]
                self.assertTrue(any(np.allclose(it["token_xy"][t], o, atol=1e-4) for o in options), (seed, t))
                copies[copy] += 1
        self.assertGreater(min(copies), 20)

    def test_the_token_loss_uses_the_token_position(self) -> None:
        act = torch.zeros(1, 6, 4, dtype=torch.bool)
        act[0, 0] = True
        here, there = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0])
        batch = {"activity": act, "mask": torch.ones(1, 4, dtype=torch.bool), "xy": here.expand(1, 6, 2),
                 "token_xy": there.expand(1, 4, 2)}
        logits = 8 * azimuth_targets(there, 36).expand(1, 4, 36).log().clamp_min(-20)
        good = token_azimuth_loss({"token_azimuth": logits}, batch, self.cfg)
        bad = token_azimuth_loss({"token_azimuth": 8 * azimuth_targets(here, 36).expand(1, 4, 36).log().clamp_min(-20)}, batch, self.cfg)
        self.assertLess(float(good), float(bad))

    def test_each_turn_reads_a_fresh_utterance(self) -> None:
        seen: list[str] = []

        class Spy:
            speakers, sex, by_speaker, synthetic = self.corpus.speakers, {}, self.corpus.by_speaker, True
            n_samples = staticmethod(self.corpus.n_samples)

            @staticmethod
            def read(utt, start=0, stop=None):  # noqa: ANN001, ANN205
                seen.append(utt.utt_id)
                return self.corpus.read(utt, start, stop)

        draw(random.Random(4), Spy, self.rooms, self.cfg, seconds=60.0, n_talkers=2, twin=False, noisy=False, snr_db=10.0,
             move=False, overlap=False, turn_max=2.0)
        self.assertGreater(len(set(seen)) / len(seen), 0.15)  # 6 utterances per speaker for dozens of turns

    def test_talkers_come_back_even_when_there_are_six(self) -> None:
        single = []
        for seed in range(12):
            it = self.draw(seed, seconds=40.0, n_talkers=6, turn_max=3.0)
            for row in it["activity"][:6]:
                d = np.diff(np.r_[0, row.astype(int), 0])
                starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
                single.append(len(starts) == 0 or int(((starts[1:] - ends[:-1]) > 3).sum()) == 0)
        self.assertLess(float(np.mean(single)), 0.2)

    def test_loudness_varies_by_turn_only_in_training(self) -> None:
        same = self.draw(8, turn_max=2.0)
        again = self.draw(8, turn_max=2.0, gain_jitter_db=0.0)
        np.testing.assert_array_equal(same["dry"], again["dry"])
        self.assertFalse(np.array_equal(same["dry"], self.draw(8, turn_max=2.0, gain_jitter_db=2.0)["dry"]))

    def test_the_voice_only_model_is_not_judged_on_twins(self) -> None:
        report = {"easy": {"by_M": {"1": {"acc": 0.8}, "2": {"acc": 0.8}}}, "twin": {"by_M": {"1": {"acc": 0.1}, "2": {"acc": 0.2}}}}
        self.assertAlmostEqual(mt.selection_score(report, MeetingConfig("x", use_space=False)), 0.8)
        self.assertAlmostEqual(mt.selection_score(report, MeetingConfig("x")), (0.8 + 0.8 + 0.2) / 3)
        cfg = MeetingConfig("x")
        self.assertFalse(mt.solvable({"kind": "twin", "M": 1}, cfg))
        self.assertTrue(mt.solvable({"kind": "twin", "M": 2}, cfg))
        self.assertFalse(mt.solvable({"kind": "twin", "M": 2}, MeetingConfig("x", use_space=False)))
        self.assertFalse(mt.solvable({"kind": "twin_same_place", "M": 2}, cfg))

    def test_queries_read_voice_and_place_of_the_same_moment(self) -> None:
        """Shuffling one stream in time must change what the queries read (it did not when they were kept apart)."""
        b = self.batch(["1111"])
        order = torch.randperm(b["mel"].shape[1], generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            s = self.model.position_tokens(b["gcc"], b["mic_xy"], b["mask"])
            v = self.model.voice_tokens(b["voice"], b["mel"], None)

            def read(voice: torch.Tensor) -> torch.Tensor:
                x = s + voice
                for layer in self.model.fusion_layers:
                    x = layer(x)
                q = self.model.queries.expand(1, -1, -1)
                for layer in self.model.decoder:
                    q = layer(q, self.model.fusion_norm(x))
                return q

            self.assertGreater(float((read(v) - read(v[:, order])).abs().max()), 1e-3)

    def test_low_frequencies_do_not_enter_the_delays(self) -> None:
        t = torch.arange(40000) / 16000
        hum = torch.stack([torch.sin(2 * math.pi * 40 * t + p) for p in (0.0, 1.0, 2.0, 3.0)])[None] * 0.5
        rng = torch.Generator().manual_seed(0)
        noise = torch.randn(1, 4, 40000, generator=rng) * 0.05
        near = torch.cat([torch.zeros(1, 1, 40000), torch.randn(1, 1, 40000, generator=rng)], 1)[:, :1]
        self.assertTrue(bool(torch.isfinite(pair_delays(hum + noise + near.expand(1, 4, 40000))).all()))
        a = pair_delays(noise)
        self.assertLess(float((a - pair_delays(noise + hum)).abs().mean()), 0.12)

    def test_removing_everything_also_flattens_loudness(self) -> None:
        b = self.batch(["1111"])
        loud = {**b, "energy": torch.randn_like(b["energy"])}
        with torch.no_grad():
            one, two = (mt.run_without(self.model, x, "everything")["layers"][-1]["activity"] for x in (b, loud))
            c, d = (mt.run_without(self.model, x, "both")["layers"][-1]["activity"] for x in (b, loud))
        torch.testing.assert_close(one, two)
        self.assertGreater(float((c - d).abs().max()), 0)

    def test_wrong_coordinates_are_only_the_coordinates(self) -> None:
        b = self.batch(["1111"])
        with torch.no_grad():
            a = mt.run_without(self.model, b, "coordinates")["layers"][-1]["activity"]
            d = mt.run_without(self.model, {**b, "mic_xy": b["mic_xy"].roll(1, 1)}, "nothing")["layers"][-1]["activity"]
        torch.testing.assert_close(a, d)

    # -- raw microphone features, direction map, timing
    def test_the_level_kind_follows_the_voice_and_the_others_do_not(self) -> None:
        b = self.batch(["1111"])
        hidden = torch.ones(1, b["mel"].shape[1], dtype=torch.bool)
        with torch.no_grad():
            base = mt.run_model(self.model, b, hidden)["layers"][-1]["activity"]
            for part, must_move in ((slice(0, RAW_SIZE["phase"]), True), (slice(RAW_SIZE["phase"] + RAW_SIZE["difference"], None), False)):
                raw = b["raw"].clone()
                raw[..., part] += 1.0
                moved = float((mt.run_model(self.model, {**b, "raw": raw}, hidden)["layers"][-1]["activity"] - base).abs().max())
                self.assertEqual(moved > 1e-5, must_move)

    def test_a_model_without_levels_never_reads_them(self) -> None:
        cfg = MeetingConfig.load(SMOKE, {"use_level": False})
        model = MeetingModel(cfg).eval()
        b = self.batch(["1111"])
        raw = b["raw"].clone()
        raw[..., RAW_SIZE["phase"] + RAW_SIZE["difference"]:] += 5.0
        with torch.no_grad():
            a, d = (mt.run_model(model, {**b, "raw": r})["layers"][-1]["activity"] for r in (b["raw"], raw))
        torch.testing.assert_close(a, d)
        self.assertNotIn("level", model.raw_in)

    def test_dropped_kinds_are_hidden_and_clean_sessions_are_not(self) -> None:
        cfg = MeetingConfig("x", drop_phase=1.0, drop_difference=0.0, drop_level=1.0)
        clean = torch.tensor([True, False])
        gone = raw_hiding(torch.ones(2, 4, dtype=torch.bool), 5, cfg, clean)
        self.assertEqual({k: v.any(1).tolist() for k, v in gone.items()},
                         {"phase": [False, True], "difference": [False, False], "level": [False, True]})
        hide = voice_hiding(torch.ones(2, 4, dtype=torch.bool), 40, MeetingConfig("x", voice_full_mask_prob=1.0), clean)
        self.assertEqual(hide.all(1).tolist(), [False, True])

    def test_half_of_the_sessions_are_like_inference(self) -> None:
        cfg = MeetingConfig("x", voice_full_mask_prob=0.3, voice_span_mask=0.3)
        torch.manual_seed(0)
        n, seen = 4000, 0
        clean = torch.rand(n) < cfg.clean_prob
        gone = raw_hiding(torch.ones(n, 4, dtype=torch.bool), 2, cfg, clean)
        everything_on = ~(gone["phase"] | gone["difference"] | gone["level"])[:, 0]
        seen = float(everything_on.float().mean())
        self.assertGreater(seen, 0.5)
        self.assertLess(seen, 0.65)

    def test_the_direction_map_peaks_at_the_source(self) -> None:
        mic = torch.tensor([[[0.08, 0.0], [-0.06, 0.05], [0.02, -0.09], [-0.03, -0.05]]])
        rng = torch.Generator().manual_seed(1)
        for az in (25.0, -140.0):
            u = torch.tensor([math.cos(math.radians(az)), math.sin(math.radians(az))])
            x = torch.randn(1, 40000, generator=rng)
            spectrum = torch.fft.rfft(x)
            f = torch.arange(spectrum.shape[-1]) / 40000
            chan = [torch.fft.irfft(spectrum * torch.exp(2j * math.pi * f * float(mic[0, m] @ u) / 343.0 * 16000), 40000)[0] for m in range(4)]
            gcc = pair_delays(torch.stack(chan)[None])
            m = direction_map(gcc, mic, torch.ones(1, 4, dtype=torch.bool), 36)[0].mean(0)
            peak = float(circular_peak((m * 60).softmax(-1)))
            self.assertLess(abs((peak - az + 180) % 360 - 180), 12.0)

    def test_two_microphones_leave_mirror_directions_equal(self) -> None:
        mic = torch.tensor([[[0.08, 0.0], [-0.08, 0.0], [0.0, 0.0], [0.0, 0.0]]])
        gcc = torch.randn(1, 12, 3, 57)
        mask = torch.tensor([[True, True, False, False]])
        m = direction_map(gcc, mic, mask, 36)[0]
        torch.testing.assert_close(m, m.flip(-1), atol=1e-5, rtol=1e-5)  # azimuth a and -a

    def test_the_map_ignores_inactive_microphones_and_one_microphone_gives_none(self) -> None:
        gcc, mic = torch.randn(1, 12, 4, 57), torch.randn(1, 4, 2) * 0.1
        some = torch.tensor([[True, True, True, False]])
        other = gcc.clone()
        other[:, [k for k, p in enumerate(PAIRS) if 3 in p]] = 9.0
        torch.testing.assert_close(direction_map(gcc, mic, some, 36), direction_map(other, mic, some, 36))
        one = torch.tensor([[True, False, False, False]])
        self.assertEqual(float(direction_map(gcc, mic, one, 36).abs().max()), 0.0)

    def test_the_circular_peak_is_unbroken_and_stays_on_one_peak(self) -> None:
        p = torch.zeros(36)
        p[[35, 0]] = 0.5
        self.assertAlmostEqual(abs(float(circular_peak(p))), 180.0, places=3)
        two = torch.zeros(36)
        two[[9, 27]] = torch.tensor([0.55, 0.45])  # mirror peaks: not their average
        got = float(circular_peak(two))
        self.assertLess(abs(got - (9 * 10 - 180 + 5)), 1.0)

    def test_voice_windows_stay_in_time_for_any_length(self) -> None:
        for tokens, windows in ((320, 80), (480, 120), (106, 27), (479, 120), (107, 27)):
            at = (torch.arange(windows, dtype=torch.float32) + 0.5)[None, :, None] * 0.5
            tok = voice_at_tokens(at, tokens)[0, :, 0]
            expect = (torch.arange(tokens) + 0.5) * 0.125
            inside = (expect > 0.25) & (expect < (windows - 0.5) * 0.5)
            self.assertLess(float((tok - expect)[inside].abs().max()), 1e-3)

    def test_the_voice_encoder_covers_the_end_of_the_recording(self) -> None:
        enc = VoiceEncoder("stub", "cpu")
        self.assertEqual(enc(torch.randn(1, 16000 * 13 + 4800)).shape[1], 27)

    def test_level_jitter_leaves_phases_alone(self) -> None:
        b = self.batch(["1111"])
        out = mt.jitter_levels(b["raw"], MeetingConfig("x"))
        torch.testing.assert_close(out[..., : RAW_SIZE["phase"]], b["raw"][..., : RAW_SIZE["phase"]])
        self.assertGreater(float((out - b["raw"]).abs().max()), 0.05)
        torch.testing.assert_close(mt.jitter_levels(b["raw"], MeetingConfig("x", level_jitter_db=0.0)), b["raw"])
        i, j = PAIRS.index((0, 1)), PAIRS.index((1, 0))
        d = slice(RAW_SIZE["phase"], RAW_SIZE["phase"] + RAW_SIZE["difference"])
        torch.testing.assert_close(out[:, i, :, d], -out[:, j, :, d], atol=1e-4, rtol=1e-4)

    def test_a_noise_source_is_heard_from_a_free_seat_but_is_nobody(self) -> None:
        import soundfile as sf
        from meeting.scenes import noise_files

        folder = Path(self.tmp.name) / "noises"
        folder.mkdir(exist_ok=True)
        for k in range(3):
            sf.write(folder / f"n{k}.wav", np.random.default_rng(k).normal(size=16000 * 4) * 0.1, 16000)
        files = noise_files(folder)
        cfg = MeetingConfig.load(SMOKE, {"noise_root": "x", "point_noise_prob": 1.0})
        for seed in range(4):
            how = dict(seconds=12.0, n_talkers=3, twin=False, noisy=False, snr_db=10.0, move=False, overlap=False)
            plain = draw(random.Random(seed), self.corpus, self.rooms, cfg, **how)
            it = draw(random.Random(seed), self.corpus, self.rooms, cfg, **how, noises=files)
            self.assertEqual(it["dry"].shape[0], 7)  # the noise has a row of its own
            self.assertGreater(float(np.abs(it["dry"][6]).max()), 0.0)
            self.assertGreater(float(np.abs(it["rir"][6].astype(np.float32)).max()), 0.0)
            self.assertEqual(float(np.abs(it["dry"][3:6]).max()), 0.0)
            np.testing.assert_array_equal(it["activity"], plain["activity"])  # talkers and labels are the same
            np.testing.assert_array_equal(it["dry"][:3], plain["dry"][:3])
            self.assertFalse(it["present"][3:].any())
        six = draw(random.Random(0), self.corpus, self.rooms, cfg, **{**how, "n_talkers": 6, "seconds": 30.0}, noises=files)
        self.assertEqual(int(six["present"].sum()), 6)
        self.assertGreater(float(np.abs(six["dry"][6]).max()), 0.0)  # six talkers hear noise as well
        self.assertEqual((len(six["activity"]), len(six["xy"])), (6, 6))

    def test_digital_silence_is_read_again_and_never_blown_up(self) -> None:
        from training.scenes import _TalkerReader

        real, calls = _TalkerReader.take, []

        def take(reader, seconds):  # every third piece: silence and a stray last sample outside the 400-sample frames
            utt, x = real(reader, seconds)
            calls.append(utt)
            if len(calls) % 3 == 0:
                x = np.zeros(len(x) // 400 * 400 + 5)
                x[-1] = 3e-5
            return utt, x

        cfg = MeetingConfig.load(SMOKE)
        how = dict(seconds=12.0, n_talkers=3, twin=False, noisy=False, snr_db=10.0, move=False, overlap=False)
        with unittest.mock.patch.object(_TalkerReader, "take", take):
            it = draw(random.Random(0), self.corpus, self.rooms, cfg, **how)
        self.assertGreater(len(calls), 3)
        self.assertLess(float(np.abs(it["dry"]).max()), 5.0)

    def test_a_broken_recording_is_matched_not_fatal(self) -> None:
        from meeting.loss import match

        layer = {"activity": torch.full((1, 8, 20), float("nan")), "exist": torch.full((1, 8), float("nan"))}
        activity, present = torch.zeros(1, 6, 20), torch.tensor([[True, True, False, False, False, False]])
        q, t = match(layer, activity, present)[0]
        self.assertEqual(len(q), 2)

    def test_two_banks_are_read_as_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = build(MeetingBank(3, 20, "fallback_ism"), Path(tmp), log=lambda *_: None)
            b = build(MeetingBank(4, 2, "fallback_ism"), Path(tmp), log=lambda *_: None)
            both = Rooms([str(a), str(b)])
            self.assertEqual(len(both), 22)
            np.testing.assert_array_equal(both.rirs(21, [0, 5]), Rooms(b).rirs(1, [0, 5]))
            self.assertEqual(both.meta[21], Rooms(b).meta[1])
        with self.assertRaises(ValueError):
            MeetingConfig("x", n_rooms_extra=30)

    def test_a_larger_run_starts_from_the_chosen_weights_and_keeps_its_own_checkpoint(self) -> None:
        root = Path(self.tmp.name)
        small = MeetingConfig.load(SMOKE, {"max_steps": 2})
        mt.train(small, root, root / "small", root / "banks", "cpu", log=lambda *_: None)
        big = MeetingConfig.load(SMOKE, {"name": "big", "max_steps": 2, "lr": 0.0})
        lines = []
        summary = mt.train(big, root, root / "big", root / "banks", "cpu", log=lines.append, start_from=root / "small" / "best.pt")
        self.assertTrue(any("started from" in x for x in lines))
        a, b = (torch.load(root / n / "best.pt", weights_only=False)["model"] for n in ("small", "big"))
        torch.testing.assert_close(a["queries"], b["queries"])  # no learning rate: exactly the chosen weights
        self.assertIn("small", summary["started_from"])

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

    def test_digital_silence_does_not_set_the_level_scale(self) -> None:
        """Speech keeps its spread whether the pauses are digital zeros or 70 dB down."""
        rng = np.random.default_rng(0)
        x = torch.from_numpy(rng.normal(size=(1, 4, 16000 * 4)).astype(np.float32)) * 0.1
        x[..., 32000:] = 0.0
        quiet = x.clone()
        quiet[..., 32000:] = torch.from_numpy(rng.normal(size=(1, 4, 32000)).astype(np.float32)) * 0.1 * 10 ** (-70 / 20)
        level = [pair_raw(a)[..., -RAW_SIZE["level"]:] for a in (x, quiet)]
        self.assertLess(float((level[0] - level[1]).abs().max()), 0.05)

    def test_level_jitter_moves_levels_by_a_tilt_only(self) -> None:
        raw = self.batch(["1111"])["raw"]
        moved = (mt.jitter_levels(raw, MeetingConfig("x")) - raw)[..., -RAW_SIZE["level"]:]
        self.assertLess(float(moved.mean(-1).abs().max()), 1e-5)
        self.assertGreater(float(moved.abs().max()), 0.01)

    def test_the_direction_map_is_the_same_under_bfloat16(self) -> None:
        b = self.batch(["1111"])
        want = direction_map(b["gcc"], b["mic_xy"], b["mask"], 36)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got = direction_map(b["gcc"], b["mic_xy"], b["mask"], 36)
        torch.testing.assert_close(got, want)

    def test_the_token_position_is_that_of_the_one_heard_near_overlaps(self) -> None:
        alone = 0
        for seed in range(8):
            it = self.draw(seed, seconds=30.0, n_talkers=4, overlap=True)
            t = np.flatnonzero(it["activity"].sum(0) == 1)
            np.testing.assert_allclose(it["token_xy"][t], it["xy"][it["activity"][:, t].argmax(0)], atol=1e-4)
            alone += len(t)
        self.assertGreater(alone, 500)

    def test_selection_and_thresholds_use_one_and_two_microphones(self) -> None:
        by = lambda **k: {"by_M": {m[1:]: {"acc": v} for m, v in k.items()}}  # noqa: E731
        low = {"easy": by(m1=0.5, m2=0.7, m3=0.0, m4=0.0), "twin": by(m1=0.0, m2=0.9, m3=0.0, m4=0.0)}
        self.assertAlmostEqual(mt.selection_score(low, self.cfg), 0.7)
        self.assertFalse(mt.solvable({"kind": "easy", "M": 4}, self.cfg))
        self.assertTrue(mt.solvable({"kind": "easy", "M": 2}, self.cfg))

    def test_the_seat_check_scores_only_the_two_who_share_it(self) -> None:
        """Merging the two on one seat and telling the rest apart must not look like telling them apart."""
        truth = np.repeat(np.arange(6), 10)
        act = torch.full((1, 8, 120), -6.0)
        for k, who in enumerate(np.maximum(truth, 1) - 1):
            act[0, who, 2 * k : 2 * k + 2] = 6.0
        e = torch.full((1, 8), -5.0)
        e[0, :5] = 5.0
        row = {"kind": "twin_same_place", "M": 1, "n": 6, "without": "nothing", "xy": np.zeros((6, 2)), "truth": truth,
               "speaking": np.stack([truth == i for i in range(6)]),
               "answer": {"activity": act, "exist": e, "azimuth": torch.zeros(1, 8, 36)}}
        got = mt.score_rows([row])[0]
        self.assertAlmostEqual(got["acc"], 50 / 60)
        self.assertAlmostEqual(got["pair_acc"], 0.5)

    def test_twins_on_one_seat_are_equally_loud(self) -> None:
        def rms(it):  # noqa: ANN001, ANN202
            return [float(np.sqrt(np.mean(d[np.abs(d) > 0] ** 2))) for d in it["dry"][:2]]

        both = [rms(self.draw(s, seconds=20.0, n_talkers=2, twin=True, same_place=True)) for s in range(6)]
        self.assertLess(max(abs(np.log10(a / b)) * 20 for a, b in both), 2.0)

    # -- runs
    def test_a_validation_that_was_interrupted_is_repeated(self) -> None:
        root = Path(self.tmp.name)
        cfg = MeetingConfig.load(SMOKE, {"ckpt_every": 2, "val_every": 4})
        run = root / "cut"
        real = mt.validate
        try:
            def cut(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
                raise KeyboardInterrupt

            mt.validate = cut
            with self.assertRaises(KeyboardInterrupt):
                mt.train(cfg, root, run, root / "banks", "cpu", log=lambda *_: None)
        finally:
            mt.validate = real
        self.assertTrue((run / "ckpt.pt").is_file() and not (run / "best.pt").is_file())
        summary = mt.train(cfg, root, run, root / "banks", "cpu", log=lambda *_: None)
        self.assertEqual((summary["trained_steps"], summary["best_step"]), (4, 4))

    def test_a_resumed_run_never_replaces_best_with_something_worse(self) -> None:
        root = Path(self.tmp.name)
        cfg = MeetingConfig.load(SMOKE)
        run = root / "stale"
        mt.train(MeetingConfig.load(SMOKE, {"max_steps": 2}), root, run, root / "banks", "cpu", log=lambda *_: None)
        best = torch.load(run / "best.pt", weights_only=False)
        best["val"]["score"] = 2.0
        torch.save(best, run / "best.pt")
        ckpt = torch.load(run / "ckpt.pt", weights_only=False)
        torch.save({**ckpt, "best": -1.0}, run / "ckpt.pt")  # saved before that validation
        mt.train(cfg, root, run, root / "banks", "cpu", log=lambda *_: None)
        self.assertEqual(torch.load(run / "best.pt", weights_only=False)["val"]["score"], 2.0)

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
        self.assertEqual(report["best_step"], summary["best_step"])
        self.assertEqual(set(report["thresholds"]), {"exist_at", "speak_at"})
        best = torch.load(run / "best.pt", weights_only=False)
        torch.save({**best, "step": best["step"] + 1}, run / "best.pt")  # trained on since: old thresholds do not fit
        with self.assertRaises(SystemExit):
            list(eval_hard.trained_answers(sets["twin-clean"], run, "cpu", 1))
        (run / "summary.json").unlink()
        with self.assertRaises(SystemExit):
            list(eval_hard.trained_answers(sets["twin-clean"], run, "cpu", 1))


if __name__ == "__main__":
    unittest.main()


class TestExport(unittest.TestCase):
    """meeting.export writes the meetings training would draw, in the loader's order, without loss."""

    def test_train_order_and_round_trip(self) -> None:
        from torch.utils.data import DataLoader

        from meeting import export
        from meeting.scenes import TrainStream, ValSessions

        with tempfile.TemporaryDirectory() as tmp:
            cfg = MeetingConfig.load(SMOKE, {"num_workers": 2})
            train_corpus, val_corpus = mt.corpora(cfg, Path(tmp))
            train_bank = export.train_bank(cfg, Path(tmp, "banks"), log=lambda *_: None)
            val_bank = export.val_bank(cfg, Path(tmp, "banks"), log=lambda *_: None)
            loader = iter(DataLoader(TrainStream(cfg, train_corpus, train_bank, 0), batch_size=cfg.batch_size,
                                     collate_fn=collate, num_workers=2))
            batches = [next(loader) for _ in range(3)]
            for k, item in enumerate(export.train_items(cfg, train_corpus, train_bank, 6)):
                b, j = batches[k // cfg.batch_size], k % cfg.batch_size
                self.assertTrue(np.array_equal(b["dry"][j].numpy(), item["dry"]), k)
                self.assertTrue(np.array_equal(b["mask"][j].numpy(), item["mask"]), k)
            cfg = MeetingConfig.load(SMOKE)
            (folder,) = export.export(cfg, "val", Path(tmp, "out"), Path(tmp), Path(tmp, "banks"), kinds=["twin"], log=lambda *_: None)
            first = ValSessions(cfg, val_corpus, val_bank, twin=True)[0]
            got = export.read_session(folder, 0)
            self.assertTrue(np.array_equal(got["activity"], first["activity"][first["present"]]))
            self.assertEqual(got["row"]["n_talkers"], int(first["present"].sum()))
            self.assertEqual(got["audio"].shape, (4, int(cfg.val_sec * 16000)))
            self.assertEqual(json.loads(Path(folder, "manifest.json").read_text())["n_sessions"], cfg.n_val)
