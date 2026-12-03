"""Track C2/C3: states, word scenes, and the stream model on a tiny random Qwen3-ASR (the Qwen venv)."""

from __future__ import annotations

import doctest
import importlib.util
import json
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

import make_eval_hard
import meeting_asr
from meeting.bank import MeetingBank, Rooms, build
from trackc.scenes import AlignedReader, aligned_corpus
from trackc2 import scenes as sc
from trackc2.config import StreamConfig
from training.corpus import synthetic_corpus

HAS_QWEN = all(importlib.util.find_spec(m) is not None for m in ("qwen_asr", "peft"))
REPO = Path(__file__).resolve().parent.parent
SMALL = {"synthetic": True, "seconds": 16.0, "n_talkers": [2, 3], "n_rooms_train": 2, "n_rooms_val": 2, "rir_engine": "fallback_ism",
         "num_workers": 0, "n_val": 2, "max_steps": 4, "val_every": 2, "ckpt_every": 2, "log_every": 2, "warmup_steps": 1, "grad_accum": 1,
         "batch_size": 2, "lora_r": 2, "lora_alpha": 4, "lora_dropout": 0.0, "d_mix": 8, "max_new_tokens": 3, "fddt_layers": 1, "encoder_lora_r": 2}


def alignments(*tags: str) -> dict:
    out = {}
    for tag in tags:
        corpus = synthetic_corpus(12 if tag == "train" else 8, 8, tag)
        for utts in corpus.by_speaker.values():
            for u in utts:
                total, t, words, k = corpus.n_samples(u) / 16000, 0.2, [], 0
                while t + 0.35 < total - 0.1:
                    words.append((f"w{k}", t, t + 0.3))
                    t += 0.45
                    k += 1
                out[u.utt_id] = words
    return out


class TestStates(unittest.TestCase):
    def test_disturbed_activity_is_close_to_the_truth_and_never_the_same_object(self) -> None:
        a = torch.zeros(3, 320, dtype=torch.bool)
        a[0, 10:60], a[1, 70:150], a[2, 140:200] = True, True, True
        wrong = []
        for seed in range(20):
            d = sc.disturb(a, random.Random(seed))
            self.assertEqual(d.shape, a.shape)
            wrong.append(float((d != a).float().mean()))
        self.assertGreater(np.mean(wrong), 0.003)
        self.assertLess(max(wrong), 0.15)
        self.assertEqual(int(a.sum()), 190)

    def test_states_at_audio_tokens_stand_at_the_right_time(self) -> None:
        a = torch.zeros(2, 80, dtype=torch.bool)
        a[0, 16:48] = True  # 2 s to 6 s
        tokens = sc.to_audio_tokens(sc.states(a), 130)
        t = (torch.arange(130) + 0.5) / 13
        self.assertTrue(bool((tokens[0] == ((t >= 2) & (t < 6)).long()).all()))
        self.assertTrue(bool((tokens[1] == 2 * ((t >= 2) & (t < 6)).long()).all()))


class TestWordScenes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg = StreamConfig("x", **{**SMALL, "n_talkers": (2, 4), "seconds": 24.0})
        cls.align = alignments("train")
        cls.corpus = aligned_corpus(synthetic_corpus(12, 8, "train"), cls.align)
        cls.bank = str(build(MeetingBank(11, 2, "fallback_ism"), Path(cls.tmp.name), log=lambda *_: None))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def draw(self, seed: int, **how):  # noqa: ANN003, ANN201
        how = {"n_talkers": 3, "overlap": True, "snr_db": 10.0, **how}
        return sc.draw_words(random.Random(seed), self.corpus, Rooms(self.bank), self.cfg, AlignedReader(self.align), **how)

    def test_everybody_has_words_and_the_batch_has_one_open_microphone(self) -> None:
        for seed in range(6):
            it = self.draw(seed)
            self.assertEqual(len(it["words"]), 3)
            self.assertTrue(all(it["words"]))
            self.assertEqual(int(it["mask"].sum()), 1)
        batch = sc.collate([self.draw(0), self.draw(1, n_talkers=2)])
        self.assertEqual([len(w) for w in batch["words"]], [3, 2])

    def test_words_are_those_of_whole_turns_and_nobody_talks_over_themselves(self) -> None:
        from meeting.scenes import draw

        for seed in range(6):
            it = draw(random.Random(seed), self.corpus, Rooms(self.bank), sc.scene_config(self.cfg), seconds=24.0, n_talkers=3, twin=False,
                      noisy=False, snr_db=0.0, move=False, overlap=True, turn_max=4.0, make_reader=AlignedReader(self.align))
            for seat in range(3):
                mine = sorted((a, b) for k, a, b, _ in it["turns"] if k == seat)
                self.assertTrue(all(x[1] <= y[0] for x, y in zip(mine, mine[1:])))
            self.assertTrue(all(b <= 24 * 16000 for _, _, b, _ in it["turns"]))

    def test_much_of_an_overlapping_meeting_overlaps(self) -> None:
        share = []
        for seed in range(6):
            a = self.draw(seed)["activity"].sum(0)
            share.append(float((a >= 2).sum() / (a >= 1).sum()))
            self.assertLessEqual(int((a > 2).sum()), 2)  # a token may straddle a change
        self.assertGreater(np.mean(share), 0.1)

    def test_without_a_reader_the_scenes_are_as_before(self) -> None:
        from meeting.scenes import draw

        it = draw(random.Random(0), self.corpus, Rooms(self.bank), sc.scene_config(self.cfg), seconds=24.0, n_talkers=3, twin=False,
                  noisy=False, snr_db=0.0, move=False, overlap=True)
        self.assertNotIn("turns", it)

    def test_activity_files_hold_every_case_and_drop_silent_streams(self) -> None:
        root = Path(self.tmp.name)
        sets = make_eval_hard.generate(root / "hard", 2, 5, None, "fallback_ism", True, 1, pairs=["overlap"], counts=(2, 3), log=lambda *_: None)
        n = meeting_asr.write_activity(sets["overlap-clean"], root / "act.jsonl", None, "cpu", 1, masks=["1000", "1111"])
        rows = [json.loads(x) for x in (root / "act.jsonl").read_text().splitlines()]
        self.assertEqual((n, len(rows)), (2, 2))
        self.assertTrue(all("1" in a and len(a) == 240 for r in rows for a in r["active"]))


class TestAlignments(unittest.TestCase):
    def test_every_training_corpus_is_aligned_beside_the_first_file(self) -> None:
        try:
            from trackc2 import train as t2
        except ImportError:
            self.skipTest("peft is not installed")
        calls = []
        files = [Path("/a/train-clean-100.jsonl"), Path("/a/dev-clean.jsonl")]
        out = t2.ensure_alignments(StreamConfig("c2"), Path("/d"), files, "cuda", run=lambda c, check: calls.append(c))
        self.assertEqual([str(p) for p in out], ["/a/train-clean-100.jsonl", "/a/dev-clean.jsonl", "/a/train-clean-360.jsonl"])
        self.assertEqual([c[c.index("--corpus") + 1] for c in calls], ["/d/LibriSpeech/train-clean-100", "/d/LibriSpeech/train-clean-360"])
        self.assertEqual(t2.ensure_alignments(StreamConfig("x", synthetic=True), Path("/d"), files, "cuda", run=self.fail), files)


class TinyTokenizer:
    eos_token, pad_token_id = "~", 0

    def __call__(self, texts, return_tensors=None, padding=False, padding_side="right"):  # noqa: ANN001, ANN204
        rows = [[150 if ch == "@" else 10 + ord(ch) % 100 for ch in t] for t in texts]
        if return_tensors is None:
            return {"input_ids": rows}
        width = max(map(len, rows))
        ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
        return {"input_ids": ids, "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])}


class TinyProcessor:
    audio_token = "@"

    def __init__(self) -> None:
        self.tokenizer = TinyTokenizer()

    def apply_chat_template(self, conversations, **_):  # noqa: ANN001, ANN003, ANN201
        return ["<a>@<b>"] * len(conversations)

    def batch_decode(self, sequences, **_):  # noqa: ANN001, ANN003, ANN201
        return [" ".join(str(int(x)) for x in row) for row in sequences]


def tiny(cfg: StreamConfig, device: str = "cpu"):  # noqa: ANN201
    from qwen_asr.core.transformers_backend.configuration_qwen3_asr import (Qwen3ASRAudioEncoderConfig, Qwen3ASRConfig, Qwen3ASRTextConfig,
                                                                            Qwen3ASRThinkerConfig)
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration

    from trackc2.model import StreamASR

    torch.manual_seed(0)
    audio = Qwen3ASRAudioEncoderConfig(num_mel_bins=128, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=32, d_model=16,
                                       output_dim=24, downsample_hidden_size=8, n_window=50, n_window_infer=800)
    text = Qwen3ASRTextConfig(vocab_size=160, hidden_size=24, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
                              num_key_value_heads=1, head_dim=12, rope_scaling={"mrope_section": [2, 2, 2], "rope_type": "default", "interleaved": True})
    thinker = Qwen3ASRThinkerConfig(audio_config=audio.to_dict(), text_config=text.to_dict(), audio_token_id=150, audio_start_token_id=151)
    model = StreamASR(Qwen3ASRForConditionalGeneration(Qwen3ASRConfig(thinker_config=thinker.to_dict())), TinyProcessor(), cfg)
    if cfg.space_layers:
        model.attach_pairs(tiny_pairs(cfg.d_pair))
    return model


def tiny_pairs(d_pair: int = 8):  # noqa: ANN201
    from meeting.config import MeetingConfig
    from meeting.model import MeetingModel
    from trackc2.space import PairEncoder

    torch.manual_seed(1)
    return PairEncoder(MeetingModel(MeetingConfig("t", d_pair=d_pair, n_pair_layers=1, d_model=16, n_heads=2)))


def scene(seconds: int = 3, mics: int = 4, seed: int = 0):  # noqa: ANN201
    """Four microphones, three talkers at whole-sample delays who never speak alone, and a little noise."""
    g = torch.Generator().manual_seed(seed)
    T = seconds * 8
    S = T * 2000
    delays = [[0, 3, 6, 3], [5, 0, 1, 6], [2, 2, 0, 7]]
    act = torch.zeros(3, T, dtype=torch.bool)
    third = T // 3
    act[0, : 2 * third] = act[1, :third] = act[2, third:] = True
    act[1, 2 * third :] = True
    audio = torch.randn(4, S, generator=g) * 0.01
    for k, d in enumerate(delays):
        s = torch.randn(S + 20, generator=g)
        s[:S] *= act[k].repeat_interleave(2000).float()
        for m in range(4):
            audio[m] += s[10 - d[m] : 10 - d[m] + S]
    mask = torch.zeros(4, dtype=torch.bool)
    mask[:mics] = True
    mic_xy = torch.tensor([[0.1, 0.0], [0.0, 0.1], [-0.1, 0.0], [0.0, -0.1]])
    return {"audio": audio * mask[:, None], "act": act, "delays": delays, "mask": mask, "mic_xy": mic_xy}


def rows(seed: int = 0):  # noqa: ANN201
    g = torch.Generator().manual_seed(seed)
    return {"wave": torch.randn(2, 16000 * 3, generator=g) * 0.1, "owner": torch.tensor([0, 0, 1, 1, 1]),
            "state": torch.randint(0, 4, (5, 39), generator=g), "true_state": torch.randint(0, 4, (5, 39), generator=g),
            "words": ["ab c", "d", "efgh", "i j", "k"]}


class TestSpace(unittest.TestCase):
    """C4's spatial parts, without Qwen."""

    def test_each_talkers_delays_come_out_although_nobody_speaks_alone(self) -> None:
        from meeting.model import LAG_STEP, MAX_LAG, PAIRS
        from trackc2.space import signature_features, solvable, talker_covariances

        sc4 = scene(6)
        self.assertTrue(solvable(sc4["act"]).all())
        gcc, _ = signature_features(talker_covariances(sc4["audio"], sc4["act"]))
        for k, d in enumerate(sc4["delays"]):
            for p, (i, j) in enumerate(PAIRS):
                self.assertEqual(float(gcc[p, k].argmax()) * LAG_STEP - MAX_LAG, d[i] - d[j], (k, i, j))

    def test_two_talkers_who_always_speak_together_are_not_solved(self) -> None:
        from trackc2.space import solvable

        a = torch.zeros(3, 40, dtype=torch.bool)
        a[0, :20] = a[1, :20] = True
        a[2, 10:30] = True
        self.assertEqual(solvable(a).tolist(), [False, False, True])

    def test_the_reference_avoids_a_broken_microphone(self) -> None:
        from trackc2.space import choose_reference, fault

        sc4 = scene(3)
        given = torch.ones(1, 4, dtype=torch.bool)
        speech = sc4["audio"] * 0.3
        for kind in ("noise", "clip"):
            bad = fault(speech, 0, kind)
            self.assertNotEqual(int(choose_reference(bad[None], given)[0]), 0, kind)
        self.assertEqual(int(choose_reference(fault(speech, 0, "noise")[None], torch.tensor([[True, False, False, False]]))[0]), 0)

    def test_pairs_say_nothing_with_one_microphone_and_do_not_care_about_microphone_order(self) -> None:
        from trackc2.model import SpaceMix
        from trackc2.space import spatial_inputs

        pairs = tiny_pairs()
        mix = SpaceMix(16, 8, 12, heads=2).eval()
        torch.nn.init.normal_(mix.up.weight, std=0.5)
        x = torch.randn(3, 39, 16)
        owner = torch.zeros(3, dtype=torch.long)

        def heard(sc4, order):  # noqa: ANN001, ANN202
            sp = spatial_inputs(pairs, sc4["audio"][order][None], sc4["mic_xy"][order][None], sc4["mask"][order][None], [sc4["act"]], 39)
            return mix(x, owner, sp)

        one = scene(3, mics=1)
        torch.testing.assert_close(heard(one, [0, 1, 2, 3]), x)
        four = scene(3)
        a, b = heard(four, [0, 1, 2, 3]), heard(four, [2, 0, 3, 1])
        self.assertGreater(float((a - x).abs().max()), 1e-3)
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_enrollment_reads_only_where_its_talker_speaks_and_only_its_meeting(self) -> None:
        from trackc2.model import VoiceEnroll

        torch.manual_seed(0)
        e = VoiceEnroll(16, 12, heads=2).eval()
        torch.nn.init.normal_(e.up.weight, std=0.5)
        x, shared = torch.randn(3, 20, 16), torch.randn(2, 20, 16)
        owner = torch.tensor([0, 0, 1])
        state = torch.zeros(3, 20, dtype=torch.long)
        state[0, :5], state[1, 5:10] = 1, 3  # row 2 never speaks
        out = e(x, shared, owner, state)
        torch.testing.assert_close(out[2], x[2])
        other = shared.clone()
        other[0, 10:] += torch.randn(10, 16)  # where nobody of meeting 0 speaks
        other[1] += torch.randn(20, 16)
        torch.testing.assert_close(e(x, other, owner, state)[:2], out[:2])
        other[0, 7] += torch.randn(16)  # where row 1 speaks (overlapped)
        moved = e(x, other, owner, state)
        self.assertGreater(float((moved[1] - out[1]).abs().max()), 1e-4)
        torch.testing.assert_close(moved[0], out[0])

    def test_c2_and_c3_keep_their_fingerprints(self) -> None:
        self.assertEqual(StreamConfig.load(REPO / "configs/trackc2/c2.json").fingerprint(), "b54042e48fa45a46")
        self.assertEqual(StreamConfig.load(REPO / "configs/trackc2/c3.json").fingerprint(), "9416c31a2ec6a94b")
        self.assertEqual(sc.draw_mask(random.Random(3), (1.0, 0.0, 0.0, 0.0)).nonzero()[0].tolist(), [random.Random(3).randrange(4)])


@unittest.skipUnless(HAS_QWEN, "qwen-asr and peft (the Qwen venv) not installed")
class TestStreamModel(unittest.TestCase):
    def setUp(self) -> None:
        self.c2 = StreamConfig("c2", **SMALL)
        self.c3 = StreamConfig("c3", **{**SMALL, "mix_layers": (1,)})

    def test_the_encoder_is_the_librarys(self) -> None:
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRAudioEncoder
        from trackc2.model import whole_seconds
        from meeting.asr import whisper_log_mel

        model = tiny(self.c2).eval()
        lib = Qwen3ASRAudioEncoder._from_config(model.thinker.config.audio_config).eval()
        lib.load_state_dict({k.replace(".base.", "."): v for k, v in model.tower.state_dict().items() if "lora_" not in k})
        wave, n = whole_seconds(torch.randn(2, 16000 * 2 + 5) * 0.1)
        ours = model.audio_tokens(wave, torch.tensor([0, 1]), torch.zeros(2, n, dtype=torch.long))
        mel = whisper_log_mel(wave)
        for k in range(2):
            torch.testing.assert_close(ours[k], lib(mel[k], feature_lens=torch.tensor([mel.shape[-1]])).last_hidden_state, atol=1e-5, rtol=1e-4)

    def test_a_wrong_encoder_is_refused_and_the_right_one_passes_at_any_length(self) -> None:
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRAudioEncoder
        from meeting.asr import AudioTower
        from trackc2.model import check_encoder

        a = tiny(self.c2).thinker.config.audio_config
        lib = Qwen3ASRAudioEncoder._from_config(a).eval()
        ours = AudioTower(a.d_model, a.encoder_attention_heads, a.encoder_ffn_dim, a.encoder_layers, a.downsample_hidden_size, a.output_dim).eval()
        ours.load_state_dict(lib.state_dict())
        check_encoder(ours, lib, (3, 12))
        torch.nn.init.normal_(ours.layers[0].fc1.weight)
        with self.assertRaises(RuntimeError):
            check_encoder(ours, lib, (3,))

    def test_training_reaches_the_new_parts_and_lora_but_not_the_frozen_model(self) -> None:
        model = tiny(self.c3).train()
        torch.nn.init.normal_(model.mix["1"].up.weight, std=0.1)
        loss, stats = model.loss(**rows())
        loss.backward()
        got = {n for n, p in model.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
        for part in ("lora_", "encoder_states.", "token_states.", "mix.", "state_head."):
            self.assertTrue(any(part in n for n in got), part)
        self.assertTrue(any(n.startswith("tower.") and "lora_" in n for n in got))
        self.assertFalse(any((n.startswith("tower.") and "lora_" not in n) or ".embed_tokens" in n for n in got))
        self.assertEqual(set(stats), {"text", "states"})

    def test_encoder_lora_starts_at_zero_and_at_the_size_of_its_input(self) -> None:
        from trackc2.model import LoRALinear

        torch.manual_seed(0)
        lora = LoRALinear(torch.nn.Linear(1024, 1024), 8)
        x = torch.randn(4, 1024)
        torch.testing.assert_close(lora(x), lora.base(x))
        self.assertAlmostEqual(float(lora.lora_a.detach().std()), 1 / 32, delta=0.003)

    def test_the_state_changes_what_a_row_hears(self) -> None:
        model = tiny(self.c2).eval()
        for p in (model.token_states.shift, model.encoder_states[0].shift):
            torch.nn.init.normal_(p)
        b = rows()
        a = model.audio_tokens(b["wave"], b["owner"], b["state"])
        c = model.audio_tokens(b["wave"], b["owner"], torch.zeros_like(b["state"]))
        self.assertGreater(float((a - c).detach().abs().max()), 1e-3)

    def test_c3_starts_as_c2_and_continues_its_checkpoint(self) -> None:
        b = rows()
        c2, c3 = tiny(self.c2).eval(), tiny(self.c3).eval()
        with self.assertRaises(ValueError):
            c3.load_trainable(c2.trainable_state())
        c3.load_trainable(c2.trainable_state(), allow_new_mix=True)
        self.assertAlmostEqual(float(c2.loss(**b)[0].detach()), float(c3.loss(**b)[0].detach()), places=5)
        self.assertEqual(c2.transcribe(b["wave"], b["owner"], b["state"]), c3.transcribe(b["wave"], b["owner"], b["state"]))

    def test_streams_of_one_meeting_mix_and_other_meetings_do_not(self) -> None:
        model = tiny(self.c3).eval()
        torch.nn.init.normal_(model.mix["1"].up.weight, std=0.5)
        torch.nn.init.normal_(model.encoder_states[0].shift)

        def hidden(state):  # noqa: ANN001, ANN202
            b = rows()
            return model.audio_tokens(b["wave"], b["owner"], state).detach()

        state = rows()["state"]
        other = state.clone()
        other[1] = (other[1] + 1) % 4  # the second stream of the first meeting
        d = (hidden(state) - hidden(other)).abs().amax((1, 2))
        self.assertGreater(float(d[0]), 1e-4)  # its sister stream hears about it
        self.assertLess(float(d[2:].max()), 1e-5)  # the other meeting does not

    def test_checkpointed_layers_mix_again_when_they_are_recomputed(self) -> None:
        grads = []
        for again in (False, True):
            model = tiny(self.c3)
            torch.nn.init.normal_(model.mix["1"].up.weight, std=0.3)
            if again:
                model.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            model.loss(**rows())[0].backward()
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
        self.assertEqual(set(grads[0]), set(grads[1]))
        for n, g in grads[0].items():
            torch.testing.assert_close(g, grads[1][n], atol=1e-5, rtol=1e-3, msg=n)

    def test_transcribing_one_row_or_many_gives_the_same_words(self) -> None:
        model = tiny(self.c2).eval()
        b = rows()
        together = model.transcribe(b["wave"], b["owner"], b["state"])
        alone = model.transcribe(b["wave"][1:], torch.zeros(1, dtype=torch.long), b["state"][2:3])
        self.assertEqual(together[2], alone[0])

    def c4(self, **k):  # noqa: ANN001, ANN003, ANN201
        return StreamConfig("c4", **{**SMALL, "space_layers": (1,), "enroll_layers": (1,), "d_pair": 8, "d_space": 12,
                                     "m_weights": (0.25, 0.25, 0.25, 0.25), "val_ms": (1, 4), **k})

    def space_rows(self):  # noqa: ANN201
        sc4 = scene(3)
        b = rows()
        b["space"] = {"audio": torch.stack([sc4["audio"], sc4["audio"]]), "mic_xy": torch.stack([sc4["mic_xy"]] * 2),
                      "mask": torch.stack([sc4["mask"], sc4["mask"]]), "told": [sc4["act"][:2], sc4["act"]]}
        return b

    def test_c4_starts_as_c2_and_its_checkpoint_holds_what_it_froze(self) -> None:
        b = self.space_rows()
        c2, c4 = tiny(self.c2).eval(), tiny(self.c4()).eval()
        c4.load_trainable(c2.trainable_state(), allow_new_mix=True)
        self.assertAlmostEqual(float(c2.loss(**{k: v for k, v in b.items() if k != "space"})[0].detach()), float(c4.loss(**b)[0].detach()), places=5)
        frozen = tiny(self.c4(freeze_base=True))
        self.assertTrue(all(n.startswith(("space.", "enroll.")) for n, p in frozen.named_parameters() if p.requires_grad))
        self.assertTrue(set(c2.trainable_state()) <= set(frozen.trainable_state()))

    def test_c4_training_reaches_both_new_parts(self) -> None:
        model = tiny(self.c4()).train()
        for part in (model.space["1"], model.enroll["1"]):
            torch.nn.init.normal_(part.up.weight, std=0.1)
        model.loss(**self.space_rows())[0].backward()
        got = {n for n, p in model.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
        for part in ("space.1.kv", "space.1.q", "enroll.1.kv", "enroll.1.q", "lora_"):
            self.assertTrue(any(part in n for n in got), part)

    def test_the_planned_c4_trains_only_the_pairs_and_with_one_microphone_is_c2(self) -> None:
        cfg = StreamConfig.load(REPO / "configs/trackc2/c4.json", {**SMALL, "d_pair": 8, "d_space": 12, "space_layers": [1]})
        self.assertEqual((cfg.enroll_layers, cfg.freeze_base, cfg.m_weights[0]), ((), True, 0.0))
        c2, c4 = tiny(self.c2).eval(), tiny(cfg).eval()
        c4.load_trainable(c2.trainable_state(), allow_new_mix=True)
        self.assertTrue(all(n.startswith("space.") for n, p in c4.named_parameters() if p.requires_grad))
        torch.nn.init.normal_(c4.space["1"].up.weight, std=0.5)  # as if trained
        b = self.space_rows()
        one = scene(3, mics=1)
        b["space"] = {**b["space"], "audio": torch.stack([one["audio"]] * 2), "mask": torch.stack([one["mask"]] * 2)}
        plain = {k: v for k, v in b.items() if k != "space"}
        self.assertAlmostEqual(float(c2.loss(**plain)[0].detach()), float(c4.loss(**b)[0].detach()), places=5)
        self.assertEqual(c2.transcribe(b["wave"], b["owner"], b["state"]), c4.transcribe(b["wave"], b["owner"], b["state"], b["space"]))

    def test_train_resume_c3_and_score_a_hard_set(self) -> None:
        from trackc2 import train as t2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jsonl").write_text("".join(json.dumps({"utt_id": u, "words": w}) + "\n" for u, w in alignments("train", "val").items()))
            run = lambda cfg, name, **k: t2.train(cfg, root, root / name, root / "banks", [root / "a.jsonl"], "cpu", make_model=tiny,  # noqa: E731
                                                  log=lambda *_: None, **k)
            half = StreamConfig("c2", **{**SMALL, "max_steps": 2})
            run(half, "c2")
            self.assertFalse(t2.run_is_complete(root / "c2", self.c2))
            summary = run(self.c2, "c2")
            self.assertEqual(summary["trained_steps"], 4)
            self.assertTrue(t2.run_is_complete(root / "c2", self.c2))
            self.assertTrue({"reference", "disturbed", "disturbed_overlap", "reference_plain"} <= set(summary["val"]))
            with self.assertRaises(SystemExit):
                run(StreamConfig("c2", **{**SMALL, "lr": 1.0}), "c2")
            c3 = run(StreamConfig("c3", **{**SMALL, "mix_layers": (1,)}), "c3", start_from=root / "c2" / "best.pt")
            self.assertEqual(c3["trained_steps"], 4)
            kept = torch.load(root / "c2" / "best.pt", weights_only=False)
            self.assertFalse(any(k.startswith("tower.") and "lora_" not in k for k in kept["model"]))
            sets = make_eval_hard.generate(root / "hard", 2, 5, None, "fallback_ism", True, 1, pairs=["overlap"], counts=(2, 3), log=lambda *_: None)
            meeting_asr.write_activity(sets["overlap-clean"], root / "act.jsonl", None, "cpu", 1, masks=["1000", "1111"])
            report = t2.evaluate_set(tiny(self.c2), sets["overlap-clean"], root / "act.jsonl", "cpu", log=lambda *a, **k: None)
            self.assertEqual(set(report["summary"]["by_mask"]), {"1000", "1111"})
            c4cfg = self.c4()
            c4 = run(c4cfg, "c4", start_from=root / "c2" / "best.pt")
            self.assertTrue({"m1_disturbed", "m4_disturbed", "m4_reference_overlap"} <= set(c4["val"]))
            model = tiny(c4cfg)
            model.load_trainable(torch.load(root / "c4" / "best.pt", weights_only=False)["model"])
            model.without = {"space"}
            report = t2.evaluate_set(model, sets["overlap-clean"], root / "act.jsonl", "cpu", log=lambda *a, **k: None, ref="first", broken="clip")
            self.assertEqual((report["fault"], report["ref"], report["without"]), ("clip", "first", ["space"]))
            self.assertTrue(all(c["heard"] == 0 for c in report["cases"]))
            self.assertGreater(report["summary"]["all"]["cpwer"], 0)


def load_tests(loader, tests, pattern):  # noqa: ANN001, ANN201
    tests.addTests(doctest.DocTestSuite(sc))
    return tests


if __name__ == "__main__":
    unittest.main()
