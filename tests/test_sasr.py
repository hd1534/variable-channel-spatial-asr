"""Unit and regression tests for the Multi-Backbone Spatial-Acoustic Speech Recognition (SASR) suite."""

from __future__ import annotations

import ast
import json
import math
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import spec
from sasr.backbones import (
    _align_time,
    _seq2seq_confidence_from_scores,
    build_seq2seq_teacher_forcing_tensors,
    differentiable_log_mel,
    duration_capped_max_tokens,
    expand_stem_to_4ch_fp32,
)
from sasr.config import SasrConfig
from sasr.env import SASR_CHECKS
from sasr.frontend import SpatialVoiceSeparator, mel_filterbank_128
from sasr.hybrid import make_sasr_4ch_heavy_fn, route_hard_turns
from sasr.loss import separation_loss
from sasr.model import SASRModel
from sasr.physics import SR, istft_10ms, session_spatial_maps, stft_10ms
from sasr.render import render_with_targets
from sasr.scenes import activity_spans, assign_turn_words
from sasr.stems import export_speaker_stems
from training.render import render_batch


def _plane_wave_mixture(n_samples: int = 32000) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic 4-mic plane-wave mixture of two talkers at +35 deg and -70 deg with solo + overlap intervals."""
    t = torch.arange(n_samples, dtype=torch.float32) / SR
    s0 = (0.25 * torch.sin(2 * math.pi * 440.0 * t) + 0.15 * torch.sin(2 * math.pi * 880.0 * t)) * (t < 1.5).float()
    s1 = (0.25 * torch.sin(2 * math.pi * 610.0 * t) + 0.15 * torch.sin(2 * math.pi * 1220.0 * t)) * (t >= 0.75).float()

    mic_xy = torch.tensor([[0.08, 0.0], [0.0, 0.08], [-0.08, 0.0], [0.0, -0.08]], dtype=torch.float32)
    az0, az1 = math.radians(35.0), math.radians(-70.0)
    u0 = torch.tensor([math.cos(az0), math.sin(az0)])
    u1 = torch.tensor([math.cos(az1), math.sin(az1)])

    audio = torch.zeros(4, n_samples, dtype=torch.float32)
    for m in range(4):
        d0 = int(round(float((mic_xy[m] @ u0) / spec.SPEED_OF_SOUND_M_S * SR)))
        d1 = int(round(float((mic_xy[m] @ u1) / spec.SPEED_OF_SOUND_M_S * SR)))
        audio[m] = torch.roll(s0, shifts=-d0) + torch.roll(s1, shifts=-d1)
    audio = audio + 0.005 * torch.randn_like(audio)

    activity = torch.zeros(2, 16, dtype=torch.bool)
    activity[0, :12] = True
    activity[1, 6:] = True
    return audio, activity, s0, s1


class TestSasrSuite(unittest.TestCase):
    def test_configs_fairness_and_notebook_ast(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg_dir = root / "configs" / "sasr"
        files = sorted(cfg_dir.glob("*.json"))
        self.assertEqual(len(files), 9)
        seen = set()
        core_6 = []
        for f in files:
            cfg = SasrConfig.load(f)
            fp = cfg.fingerprint()
            self.assertNotIn(fp, seen, f"duplicate fingerprint in {f.name}")
            seen.add(fp)
            if f.stem in ("parakeet_turn", "parakeet_full", "cohere_turn", "cohere_full", "moonshine_turn", "moonshine_full"):
                core_6.append(cfg)

        self.assertEqual(len(core_6), 6)
        for cfg in core_6:
            self.assertEqual(cfg.batch_size, 2)
            self.assertEqual(cfg.grad_accum, 2)
            self.assertFalse(cfg.freeze_decoder)
            self.assertEqual(cfg.val_ms, (1, 2, 3, 4))
            self.assertEqual(cfg.lr_sep, 3e-4)
            self.assertEqual(cfg.lr_asr, 1e-4)

        fdec = SasrConfig.load(cfg_dir / "moonshine_turn_freezedec.json")
        self.assertTrue(fdec.freeze_decoder)

        nb = json.loads((root / "notebooks" / "sasr_a100.ipynb").read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))

    def test_60sec_final_second_talker_no_covariance_time_drift(self) -> None:
        """Regression for GPT finding #2: a talker active ONLY in [58.25 s, 59.75 s] must be accurately localized & separated."""
        torch.manual_seed(0)
        n_samples = 60 * SR  # 960,000 samples, 480 tokens of 0.125 s
        t = torch.arange(n_samples, dtype=torch.float32) / SR
        s0 = 0.25 * torch.sin(2 * math.pi * 430.0 * t) * ((t >= 10.0) & (t < 59.25)).float()
        # Talker 1 appears ONLY in the final 1.75 s ([58.25 s, 60.0 s]), overlapping with talker 0 in [58.25, 59.25]
        s1 = 0.25 * torch.sin(2 * math.pi * 670.0 * t) * (t >= 58.25).float()

        mic_xy = torch.tensor([[0.09, 0.0], [0.0, 0.09], [-0.09, 0.0], [0.0, -0.09]], dtype=torch.float32)
        u0 = torch.tensor([math.cos(0.4), math.sin(0.4)])
        u1 = torch.tensor([math.cos(-1.3), math.sin(-1.3)])
        audio = torch.zeros(4, n_samples)
        for m in range(4):
            d0 = int(round(float((mic_xy[m] @ u0) / spec.SPEED_OF_SOUND_M_S * SR)))
            d1 = int(round(float((mic_xy[m] @ u1) / spec.SPEED_OF_SOUND_M_S * SR)))
            audio[m] = torch.roll(s0, -d0) + torch.roll(s1, -d1) + 0.003 * torch.randn(n_samples)

        activity = torch.zeros(2, 480, dtype=torch.bool)
        activity[0, 80:474] = True   # 10.0 s .. 59.25 s
        activity[1, 466:480] = True  # 58.25 s .. 60.0 s (entirely past 480*12 = 57.6 s!)

        sp = session_spatial_maps(audio, torch.ones(4, dtype=torch.bool), ref_mic=0, activity=activity)
        self.assertTrue(bool(sp["has_space"][1]), "Late talker in 58.25..60s was not solved!")
        y1 = istft_10ms(sp["Y_mvdr"][1], length=n_samples)
        ov = slice(int(58.3 * SR), int(59.2 * SR))
        raw_err = (audio[0, ov] - s1[ov]).square().mean().item()
        mvdr_err = (y1[ov] - s1[ov]).square().mean().item()
        self.assertLess(mvdr_err, raw_err * 0.45)

    def test_collinear_alternating_speakers_without_silence(self) -> None:
        """Regression for GPT finding #2a: A_0 + A_1 == 1 everywhere (no silence frames) stays well-conditioned."""
        torch.manual_seed(3)
        audio, activity, s0, _ = _plane_wave_mixture()
        # Make A_0 + A_1 >= 1 everywhere (zero silence frames: 0..6 solo 0, 6..10 overlap, 10..16 solo 1)
        act_no_sil = torch.zeros(2, 16, dtype=torch.bool)
        act_no_sil[0, :10] = True
        act_no_sil[1, 6:] = True
        sp = session_spatial_maps(audio, torch.ones(4, dtype=torch.bool), ref_mic=0, activity=act_no_sil)
        self.assertTrue(bool(sp["has_space"].all()))
        self.assertTrue(torch.isfinite(sp["Y_mvdr"]).all())
        _ = s0

    def test_padding_excluded_from_mute_loss_and_conf_head_supervised(self) -> None:
        torch.manual_seed(4)
        cfg = SasrConfig("test_pad", backbone="sep_only", mode="turn")
        model = SASRModel(cfg, device="cpu")
        audio, activity, s0, s1 = _plane_wave_mixture(16000)
        m4 = torch.ones(1, 4, dtype=torch.bool)
        sp_unpadded = model.prepare_spans(
            audio.unsqueeze(0), m4, [activity[:1, :8]], None, true_activities=[activity[:1, :8]],
            target_audios=s0[:16000].view(1, 1, -1), mode_override="full"
        )
        assert sp_unpadded is not None
        out1 = model.forward_spans(sp_unpadded)
        _, st_unpad = separation_loss(
            out1["Y_hat"], out1["wave_hat"], sp_unpadded.target_wave, sp_unpadded.true_state, cfg,
            frame_lens=sp_unpadded.frame_lens, sample_lens=sp_unpadded.sample_lens, conf_logits=out1["conf_logits"]
        )

        # Append 16,000 samples (100 frames) of fake padding with non-zero predicted noise past valid lengths
        T_orig = out1["Y_hat"].shape[-1]
        Y_pad = F.pad(out1["Y_hat"], (0, 100), value=0.5)
        w_pad = F.pad(out1["wave_hat"], (0, 16000), value=0.5)
        t_pad = F.pad(sp_unpadded.target_wave, (0, 16000), value=0.0)
        st_pad = F.pad(sp_unpadded.true_state, (0, 100), value=0)
        cl_pad = F.pad(out1["conf_logits"], (0, 100), value=2.0)
        loss_pad, st_with_pad = separation_loss(
            Y_pad, w_pad, t_pad, st_pad, cfg,
            frame_lens=torch.tensor([T_orig]), sample_lens=torch.tensor([16000]), conf_logits=cl_pad
        )
        self.assertAlmostEqual(st_unpad["sep_mute"], st_with_pad["sep_mute"], places=3)
        loss_pad.backward()
        conf_grad = sum(p.grad.abs().sum().item() for p in model.separator.conf_head.parameters() if p.grad is not None)
        self.assertGreater(conf_grad, 0.0, "conf_head did not receive calibration loss gradient!")
        _ = s1

    def test_verify_0step_equivalence_and_native_mel_grad(self) -> None:
        bank = mel_filterbank_128(torch.device("cpu"))
        w = torch.randn(2, 24000, requires_grad=True)
        lens = torch.tensor([16000, 24000])
        mel_batch, _ = differentiable_log_mel(w, lens, fb=bank)
        mel_single, _ = differentiable_log_mel(w[:1, :16000], lens[:1], fb=bank)
        # Valid frames of utterance 0 in padded batch must match standalone utterance 0!
        self.assertTrue(torch.allclose(mel_batch[0, :, :98], mel_single[0, :, :98], atol=1e-4))
        mel_batch.sum().backward()
        self.assertIsNotNone(w.grad)

        # Default bundled real speech asset check (must NOT rely on data/*/audio sparse-excluded folders)
        for btype in ("stub_mel", "stub_wave"):
            cfg = SasrConfig(f"v0_{btype}", backbone=btype, mode="turn")
            model = SASRModel(cfg, device="cpu")
            rep = model.verify_0step_equivalence("cpu", data_root=Path("/nonexistent_sparse_colab_dir"))
            self.assertIn("verify_speech_16k.wav", rep["audio_source"])
            self.assertEqual(rep["official_decode"], rep["sasr_step0_decode"])
            self.assertEqual(rep["sasr_step0_decode"], rep["padded_batch_row0_decode"])
            self.assertGreater(rep["lora_modules"], 0)
            self.assertGreater(rep["asr_to_separator_grad_l1"], 0.0)

        # Multi-seed regression (Claude Round-3 test flake check: 8 consecutive seeds x 2 backbones at 5x padding)
        sample_1s = 0.15 * torch.sin(2 * math.pi * 240.0 * torch.arange(16000, dtype=torch.float32) / SR)
        for seed in range(8):
            torch.manual_seed(100 + seed)
            for btype in ("stub_mel", "stub_wave"):
                m_s = SASRModel(SasrConfig(f"ms_{seed}_{btype}", backbone=btype, mode="turn"), device="cpu")
                rep_s = m_s.verify_0step_equivalence("cpu", sample_wave=sample_1s)
                self.assertEqual(rep_s["sasr_step0_decode"], rep_s["padded_batch_row0_decode"])

    def test_round2_batchnorm_freeze_prompt_alignment_and_collar_mvdr(self) -> None:
        """Regression tests for Claude Round-2 items: frozen BatchNorm stats, explicit prompt/EOS, token cap & MVDR collar."""
        from torch.nn.modules.batchnorm import _BatchNorm

        # 1) Frozen BatchNorm inside backbone must remain in eval() and never mutate running_mean/var during training
        cfg = SasrConfig("bn_check", backbone="stub_mel", mode="turn")
        model = SASRModel(cfg, device="cpu")
        model.train()
        bns = [m for m in model.backbone.modules() if isinstance(m, _BatchNorm)]
        self.assertGreater(len(bns), 0)
        before_means = [b.running_mean.clone() for b in bns]
        for b in bns:
            self.assertFalse(b.training, "BatchNorm entered training mode despite freeze_batchnorms!")

        audio, activity, _, _ = _plane_wave_mixture()
        sp = model.prepare_spans(
            audio.unsqueeze(0), torch.ones(1, 4, dtype=torch.bool), [activity], None,
            words_per_meeting=[["alpha", "beta"]], turns_per_meeting=[(0, 0, 24000, "alpha"), (1, 12000, 32000, "beta")] if False else [[(0, 0, 24000, "alpha"), (1, 12000, 32000, "beta")]]
        )
        assert sp is not None
        loss, _ = model.compute_loss(sp)
        loss.backward()
        for b, m0 in zip(bns, before_means):
            self.assertTrue(torch.equal(b.running_mean, m0), "Frozen BatchNorm running_mean drifted!")

        # 2) Explicit Seq2Seq decoder_input_ids prompt + EOS alignment without -100 -> pad corruption
        class _DummyTok:
            def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
                assert not add_special_tokens
                return [10 + i for i in range(len(txt.split()))]

        dec_u, mask_u, lbl_u = build_seq2seq_teacher_forcing_tensors(
            _DummyTok(), ["hello world", "hi"], prefix_ids=[101, 202, 303], eos_id=999, pad_id=0,
            max_length=32, device=torch.device("cpu"), internal_label_shift=False,
        )
        # Prompt tokens [101, 202, 303] must appear verbatim in decoder_input_ids (never replaced by pad=0)
        self.assertEqual(dec_u[0, :3].tolist(), [101, 202, 303])
        self.assertEqual(dec_u[0, 3:5].tolist(), [10, 11])
        # Position 2 (token 303) predicts first content token 10; position 4 (token 11) predicts EOS 999
        self.assertEqual(lbl_u[0].tolist(), [-100, -100, 10, 11, 999])
        self.assertEqual(lbl_u[1].tolist(), [-100, -100, 10, 999, -100])
        self.assertEqual(mask_u[1].tolist(), [1, 1, 1, 1, 0])

        # Duration-proportional generation cap prevents 448-token hallucinations on 2.0 s turns
        self.assertEqual(duration_capped_max_tokens(torch.tensor([32000]), 448), 24)
        self.assertEqual(duration_capped_max_tokens(torch.tensor([60 * 16000]), 448), 430)

        # 3) Diarizer boundary jitter (±125 ms missed onset/offset) must not cancel target in MVDR thanks to ±150 ms collar
        s0 = _plane_wave_mixture()[2]
        jittered_act = activity.clone()
        jittered_act[0, 0] = False   # missed first 125 ms of talker 0!
        jittered_act[0, 11] = False  # missed last 125 ms of talker 0!
        sp_jit = session_spatial_maps(audio, torch.ones(4, dtype=torch.bool), ref_mic=0, activity=jittered_act)
        y0_jit = istft_10ms(sp_jit["Y_mvdr"][0], length=audio.shape[-1])
        ov = slice(12000, 24000)
        self.assertLess((y0_jit[ov] - s0[ov]).square().mean().item(), (audio[0, ov] - s0[ov]).square().mean().item() * 0.5)

    def test_turn_word_assignment_excludes_clipped_inaudible_words(self) -> None:
        """Regression for GPT finding #4: if a crop covers only the first half of a turn, clipped trailing words are omitted."""
        # Turn spans samples [0, 16000] with 4 equal-length words ("aaaa bbbb cccc dddd" -> ~4000 samples each)
        turns = [(0, 0, 16000, "aaaa bbbb cccc dddd")]
        # Disturbed crop only covers [0, 8200] (first two words audible, third & fourth words outside crop!)
        assigned = assign_turn_words([(0, 8200)], turns, talker=0)
        self.assertEqual(assigned, ["aaaa bbbb"])

    def test_render_with_targets_and_4ch_hybrid_routing(self) -> None:
        torch.manual_seed(5)
        B, K_all, V, M, L, S = 1, 2, 2, 4, 256, 16000
        batch = {
            "dry": torch.randn(B, K_all, S) * 0.04,
            "variant": torch.zeros(B, K_all, S, dtype=torch.int8),
            "rir": torch.zeros(B, K_all, V, M, L),
            "activity": torch.ones(B, 2, 8, dtype=torch.bool),
            "target_rms": torch.full((B,), 0.08),
            "channel_gain": torch.ones(B, M),
            "snr_db": torch.tensor([12.0]),
            "noise_seed": torch.tensor([42]),
            "mic_xy": torch.tensor([[[0.08, 0.0], [0.0, 0.08], [-0.08, 0.0], [0.0, -0.08]]]),
            "mask": torch.ones(B, M, dtype=torch.bool),
        }
        batch["rir"][:, :, :, :, 15] = 0.9
        self.assertTrue(torch.allclose(render_batch(batch)["audio"], render_with_targets(batch)["audio"], atol=1e-6))

        audio, activity, _, _ = _plane_wave_mixture()
        fast_model = SASRModel(SasrConfig("fast", backbone="stub_wave", mode="turn"), device="cpu")
        heavy_model = SASRModel(SasrConfig("heavy", backbone="stub_mel", mode="turn"), device="cpu")

        fast_preds = fast_model.transcribe_meetings(
            audio.unsqueeze(0), torch.ones(1, 4, dtype=torch.bool), [activity], None, keep_spatial_slice=True
        )
        fast_preds[0][0]["turns"][0].update({"overlap_share": 0.0, "sep_conf": 0.96, "asr_conf": 0.96, "text": "keep fast"})
        fast_preds[0][1]["turns"][0].update({"overlap_share": 0.9, "sep_conf": 0.35, "asr_conf": 0.40, "text": "bad fast"})

        heavy_4ch_fn = make_sasr_4ch_heavy_fn(heavy_model, device="cpu")
        upgraded, stats = route_hard_turns(fast_preds, heavy_spatial_transcribe=heavy_4ch_fn, budget_fraction=0.45)
        self.assertEqual(stats["n_routed"], 1)
        self.assertEqual(upgraded[0][0]["text"], "keep fast")
        self.assertTrue(upgraded[0][1]["turns"][0].get("routed", False))

        with tempfile.TemporaryDirectory() as tmp:
            manifest = export_speaker_stems(fast_model, audio, torch.ones(4, dtype=torch.bool), activity, tmp)
            self.assertEqual(manifest["n_talkers"], 2)
            with wave.open(str(Path(tmp) / manifest["tracks"][0]["file"]), "rb") as wf:
                self.assertEqual(wf.getnframes(), audio.shape[-1])

    def test_round3_separator_1s_vs_20s_random_weights_padding_invariance(self) -> None:
        """Regression for Claude Round-3 #7 & Follow-up #1: 1 s padded to 20 s with non-zero mask_head must not drift."""
        torch.manual_seed(77)
        sep = SpatialVoiceSeparator(SasrConfig("sep_pad20", backbone="sep_only")).eval()
        torch.nn.init.normal_(sep.mask_head.weight, std=0.35)
        torch.nn.init.normal_(sep.mask_head.bias, std=0.35)
        torch.nn.init.normal_(sep.blocks[0].film[-1].weight, std=0.25)

        w1 = torch.randn(1, 16000) * 0.1
        w20 = torch.randn(1, 320000) * 0.1
        X1, X20 = stft_10ms(w1), stft_10ms(w20)
        T1, T20 = X1.shape[-1], X20.shape[-1]
        vq = F.normalize(torch.randn(1, 192), dim=-1)
        ct1, ci1 = torch.rand(1, 257, T1), torch.rand(1, 257, T1)
        st1 = torch.ones(1, T1, dtype=torch.long)

        out_single = sep(
            X1, X1 * 0.9, ct1, ci1, st1, torch.tensor([True]), vq,
            length=16000, frame_lens=torch.tensor([T1]), sample_lens=torch.tensor([16000]),
        )
        out_batch = sep(
            torch.cat([F.pad(X1, (0, T20 - T1)), X20], 0),
            torch.cat([F.pad(X1 * 0.9, (0, T20 - T1)), X20 * 0.8], 0),
            torch.cat([F.pad(ct1, (0, T20 - T1)), torch.rand(1, 257, T20)], 0),
            torch.cat([F.pad(ci1, (0, T20 - T1)), torch.rand(1, 257, T20)], 0),
            torch.cat([F.pad(st1, (0, T20 - T1)), torch.full((1, T20), 3, dtype=torch.long)], 0),
            torch.tensor([True, True]),
            torch.cat([vq, F.normalize(torch.randn(1, 192), dim=-1)], 0),
            length=320000, frame_lens=torch.tensor([T1, T20]), sample_lens=torch.tensor([16000, 320000]),
        )
        rel_wave = (out_batch["wave_hat"][0, :16000] - out_single["wave_hat"][0]).norm() / out_single["wave_hat"][0].norm()
        rel_mel = (out_batch["mel4"][0, :, :, :T1] - out_single["mel4"][0, :, :, :T1]).norm() / out_single["mel4"][0, :, :, :T1].norm()
        self.assertLess(float(rel_wave.item()), 1e-4)
        self.assertLess(float(rel_mel.item()), 1e-4)

    def test_round3_bf16_stem_dtype_and_128_frame_orientation(self) -> None:
        """Regression for Claude Round-3 #2 (bf16 next-layer crash) and #15 (exact T==128 axis swap)."""
        enc = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, kernel_size=3, padding=1),
            torch.nn.GELU(),
            torch.nn.Conv2d(8, 8, kernel_size=3, padding=1),
        ).to(torch.bfloat16)

        _, stem_kind, stem_conv, orig_dtype = expand_stem_to_4ch_fp32(enc, 128)
        self.assertEqual(stem_kind, "conv2d")
        self.assertEqual(orig_dtype, torch.bfloat16)
        # Reproduces why self.model.dtype turns into float32: first parameter is now float32!
        self.assertEqual(next(enc.parameters()).dtype, torch.float32)
        self.assertEqual(enc[2].weight.dtype, torch.bfloat16)

        state = {"pending": None, "time_first": False, "probing": True}

        def _pre(_m: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            x0 = args[0]
            if state["probing"]:
                state["time_first"] = bool(x0.shape[-1] == 128 and x0.shape[-2] != 128)
            if state["pending"] is None:
                return (F.pad(x0.float(), (0, 0, 0, 0, 0, 3)), *args[1:])
            m4 = state["pending"].float()
            out_m = _align_time(m4, x0.shape[-2]).permute(0, 1, 3, 2) if state["time_first"] else _align_time(m4, x0.shape[-1])
            return (out_m, *args[1:])

        def _post(_m: torch.nn.Module, _a: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            return out.to(dtype=orig_dtype)

        stem_conv.register_forward_pre_hook(_pre)
        stem_conv.register_forward_hook(_post)

        # Probe on T=101 (!= 128) with time-first [B, 1, T=101, F=128]
        with torch.no_grad():
            _ = enc(torch.zeros(1, 1, 101, 128, dtype=orig_dtype))
        state["probing"] = False
        self.assertTrue(state["time_first"])

        # Now run exact T==128 with an asymmetric [B, 4, F=128, T=128] feature map AND float32 accidental caller dtype
        asym_mel4 = torch.zeros(1, 4, 128, 128, dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            ref_1ch = torch.zeros(1, 1, 128, 128, dtype=orig_dtype)
            ref_1ch[0, 0, 15, 110] = 1.0  # t=15, f=110 in time-first layout
            expected_out = enc(ref_1ch)

        mel4_tf = torch.zeros(1, 4, 128, 128, dtype=torch.float32)
        mel4_tf[0, 0, 110, 15] = 1.0  # f=110, t=15 in SASR [B, 4, F, T] layout
        mel4_tf.requires_grad_(True)
        state["pending"] = mel4_tf
        # Even if caller passes float32 dummy x0, post-hook must restore bfloat16 for enc[2] AND transpose T==128 properly!
        got_out = enc(torch.zeros(1, 1, 128, 128, dtype=torch.float32))
        state["pending"] = None
        self.assertEqual(got_out.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(got_out, expected_out, atol=1e-2))
        got_out.float().sum().backward()
        self.assertIsNotNone(stem_conv.weight.grad)
        self.assertEqual(stem_conv.weight.grad.dtype, torch.float32)
        _ = asym_mel4

    def test_round3_all_zero_activity_row_and_missed_speech_mvdr(self) -> None:
        """Regression for Claude Round-3 #5 (no cov_noise self-subtraction) and #11 (all-zero activity row)."""
        torch.manual_seed(9)
        audio_3s, _, _, _ = _plane_wave_mixture(48000)  # 3.0 s = 24 tokens
        # Item 11: Add a 3rd all-zero activity row while talkers 0 & 1 each have only 2 solo tokens (25 < min_frames=40),
        # so both talkers rely strictly on well_cond of the active Gram matrix!
        act_3 = torch.zeros(3, 24, dtype=torch.bool)
        act_3[0, 0:18] = True   # 18 on, 6 off, 2 solo tokens (0..1)
        act_3[1, 2:20] = True   # 18 on, 6 off, 2 solo tokens (18..19), XOR differs = 4 >= MIN_TOKENS
        sp_3 = session_spatial_maps(audio_3s, torch.ones(4, dtype=torch.bool), ref_mic=0, activity=act_3)
        self.assertTrue(bool(sp_3["has_space"][0]))
        self.assertTrue(bool(sp_3["has_space"][1]))
        self.assertFalse(bool(sp_3["has_space"][2]))

        # Item 5: Drop 33% of talker 0's solo tokens so missed target speech lands in silence frames (cov_noise)
        audio, activity, s0, _ = _plane_wave_mixture()
        missed_act = activity.clone()
        missed_act[0, :4] = False  # 0.5 s of active talker 0 mislabelled as silence!
        sp_miss = session_spatial_maps(audio, torch.ones(4, dtype=torch.bool), ref_mic=0, activity=missed_act)
        y0_miss = istft_10ms(sp_miss["Y_mvdr"][0], length=audio.shape[-1])
        ov = slice(12000, 24000)
        self.assertLess((y0_miss[ov] - s0[ov]).square().mean().item(), (audio[0, ov] - s0[ov]).square().mean().item() * 0.55)

    def test_round3_post_eos_confidence_env_and_eval_hard_reference(self) -> None:
        """Regression for Claude Round-3 #3 (env check), #12 (eval-hard reference & best.pt guard), #13 (post-EOS conf)."""
        import soundfile as sf
        from sasr.train import main as train_main

        self.assertIn("CohereAsrV2ForConditionalGeneration", SASR_CHECKS["cohere"])

        # Item 13: EOS emitted at step 1 (prob ~0.5) followed by 6 post-EOS pad steps of prob ~1.0 must NOT inflate conf!
        low_logit = torch.tensor([[1.0, 1.0, 0.0]])   # max softmax = 1 / (1 + 1 + exp(-1)) ~= 0.4223
        high_logit = torch.tensor([[20.0, 0.0, 0.0]])  # max softmax ~= 1.0000
        scores = [low_logit, low_logit, *([high_logit] * 6)]
        # Prompt length 2, generated tokens: [tok=1, EOS=2, pad=0, pad=0, ...]
        seqs = torch.tensor([[99, 98, 1, 2, 0, 0, 0, 0, 0, 0]])
        conf = _seq2seq_confidence_from_scores(seqs, scores, prompt_len=2, eos_id=2, device=torch.device("cpu"))
        self.assertAlmostEqual(float(conf[0].item()), float(low_logit.softmax(-1).max().item()), places=4)

        # Item 12: eval-hard ground_truth.jsonl uses final_transcripts_reference (no transcript key inside turns!)
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg_path = tmp / "stub_eval.json"
            cfg = SasrConfig("stub_eval", backbone="stub_mel", mode="turn", synthetic=True, use_voice_film=False)
            cfg_path.write_text(json.dumps({"name": "stub_eval", "backbone": "stub_mel", "mode": "turn", "synthetic": True, "use_voice_film": False}), encoding="utf-8")

            set_dir = tmp / "eval-hard-dummy"
            (set_dir / "audio").mkdir(parents=True)
            sf.write(set_dir / "audio" / "s0.wav", np.zeros((32000, 4), dtype=np.float32), SR)
            gt_row = {
                "case_id": "sess_0000__m1111",
                "session_id": "sess_0000",
                "mask_bits": "1111",
                "n_talkers": 2,
                "final_transcripts_reference": {"spk0": "THE BOYS HAVE DONE NOBLY", "spk1": "OLDER MEN ARE NEEDED"},
                "active": {"spk_0": "11110000", "spk_1": "00001111"},
                "frames": [],
                "turns": [{"speaker": "spk0", "utt_id": "u0"}, {"speaker": "spk1", "utt_id": "u1"}],
            }
            meta_row = {
                "case_id": "sess_0000__m1111",
                "audio": {"path": "audio/s0.wav"},
                "active_channels": [0, 1, 2, 3],
                "session_length_sec": 2.0,
            }
            (set_dir / "ground_truth.jsonl").write_text(json.dumps(gt_row) + "\n", encoding="utf-8")
            (set_dir / "meta.jsonl").write_text(json.dumps(meta_row) + "\n", encoding="utf-8")

            run_dir = tmp / "run_missing"
            run_dir.mkdir()
            # Must refuse evaluation if best.pt does not exist!
            with self.assertRaises(FileNotFoundError):
                train_main(["--config", str(cfg_path), "--run-dir", str(run_dir), "--eval-set", str(set_dir), "--device", "cpu"])

            # Save valid best.pt and verify nested output directory creation + non-zero reference word count
            m = SASRModel(cfg, device="cpu")
            torch.save({"step": 10, "fingerprint": cfg.fingerprint(), "model": m.trainable_state()}, run_dir / "best.pt")
            out_score = tmp / "nested_results" / "sub" / "score.json"
            rc = train_main([
                "--config", str(cfg_path), "--run-dir", str(run_dir),
                "--eval-set", str(set_dir), "--out", str(out_score), "--device", "cpu",
            ])
            self.assertEqual(rc, 0)
            scored = json.loads(out_score.read_text(encoding="utf-8"))
            self.assertEqual(scored["summary"]["total_words"], 9)

    def test_round4_full_mode_windows_and_aligned_word_times(self) -> None:
        """A session too long for the ASR backbones is cut where the talker is silent, and words follow their aligned times."""
        import random

        from meeting.bank import MeetingBank, Rooms, build as build_bank
        from sasr.scenes import WordTimedReader, draw_sasr_meeting, full_windows, turn_word_spans
        from sasr.train import _synthetic_alignments
        from trackc.scenes import aligned_corpus
        from training.corpus import synthetic_corpus

        # the cut goes to the talker's silence nearest the even split, and no window is longer than the limit
        # 40 s on the 0.125 s grid, silent 16.25-17.75 s: the cut keeps 0.5 s of silence on both sides and, among
        # those points (16.75-17.25 s), takes the one nearest the even split at 20 s
        on = [1] * 130 + [0] * 12 + [1] * 178
        self.assertEqual(full_windows(on, 640000, step_sec=0.125, max_sec=30.0), [(0, 276000), (276000, 640000)])
        for total_sec in (31, 40, 60, 75, 119):
            wins = full_windows([1] * (total_sec * 4), total_sec * SR, step_sec=0.25, max_sec=30.0)
            self.assertEqual(wins[0][0], 0)
            self.assertEqual(wins[-1][1], total_sec * SR)
            self.assertTrue(all(a1 == b0 for (_, b0), (a1, _) in zip(wins, wins[1:])))
            self.assertLessEqual(max(b - a for a, b in wins), 30 * SR)
        self.assertEqual(full_windows([0] * 320, 640000, step_sec=0.125, max_sec=30.0), [])

        # a word is placed by its aligned interval, not by its share of the turn's characters
        # (both words are spoken in the first 7000 samples; the rest of the turn is a trailing pause)
        turn = (0, 0, 16000, "aaaa bbbb", (("aaaa", 0, 2000), ("bbbb", 3000, 7000)))
        self.assertEqual(assign_turn_words([(0, 9000)], [turn], talker=0), ["aaaa bbbb"])
        self.assertEqual(assign_turn_words([(0, 9000)], [turn[:4]], talker=0), ["aaaa"])  # character shares would drop "bbbb"

        torch.manual_seed(0)
        cfg = SasrConfig("full_win", backbone="stub_mel", mode="full", synthetic=True)
        model = SASRModel(cfg, "cpu").eval()
        n = 16000 * 40
        audio = torch.randn(1, 4, n) * 0.05
        mask = torch.tensor([[True, True, False, False]])
        act = torch.zeros(2, 320, dtype=torch.bool)
        act[0, 8:150] = True
        act[0, 170:300] = True  # talker 0 speaks in both halves, silent 18.75-21.25 s
        act[1, 20:100] = True  # talker 1 only in the first half
        turns = [[
            (0, 16000, 290000, "alpha beta", (("alpha", 20000, 60000), ("beta", 200000, 280000))),
            (0, 350000, 600000, "gamma delta", (("gamma", 360000, 400000), ("delta", 500000, 590000))),
            (1, 40000, 200000, "one two", (("one", 50000, 90000), ("two", 150000, 190000))),
        ]]
        words = [["alpha beta gamma delta", "one two"]]
        with torch.no_grad():
            sp = model.prepare_spans(audio, mask, [act], None, words_per_meeting=words, turns_per_meeting=turns)
            whole = model.prepare_spans(audio, mask, [act], None, words_per_meeting=words, turns_per_meeting=turns, split_full=False)
            preds = model.transcribe_meetings(audio, mask, [act], None)
        assert sp is not None and whole is not None
        self.assertEqual(sp.bounds_samples, [(0, 320000), (320000, 640000), (0, 320000)])
        self.assertEqual(sp.texts, ["alpha beta", "gamma delta", "one two"])
        self.assertEqual(whole.bounds_samples, [(0, n), (0, n)])
        self.assertEqual(whole.texts, words[0])
        self.assertEqual([len(r["turns"]) for r in preds[0]], [2, 1])
        with self.assertRaises(ValueError):  # cut windows cannot be labelled without word times
            model.prepare_spans(audio, mask, [act], None, words_per_meeting=words)

        # the separator-only run keeps the whole session (stem export runs it that way)
        sep = SASRModel(SasrConfig("sep_whole", backbone="sep_only", mode="full", synthetic=True), "cpu").eval()
        with torch.no_grad():
            sp_sep = sep.prepare_spans(audio, mask, [act], None, words_per_meeting=words, turns_per_meeting=turns)
        assert sp_sep is not None
        self.assertEqual(sp_sep.bounds_samples, [(0, n), (0, n)])

        # drawn meetings carry forced-alignment word times that spell each turn and lie inside it
        align = _synthetic_alignments()
        corpus = aligned_corpus(synthetic_corpus(12, 8, "train"), align)
        dcfg = SasrConfig("draw", backbone="stub_mel", synthetic=True, seconds=8.0, n_talkers=(2, 3), n_rooms_train=2)
        with tempfile.TemporaryDirectory() as tmp_str:
            bank = build_bank(MeetingBank(11, 2, dcfg.rir_engine), Path(tmp_str))
            item = draw_sasr_meeting(
                random.Random(3), corpus, Rooms(str(bank)), dcfg, WordTimedReader(align), n_talkers=2, overlap=True, snr_db=20.0
            )
        self.assertTrue(item["turns"])
        differs = False
        for turn in item["turns"]:
            _, a, b, text, timed = turn
            self.assertEqual(" ".join(w for w, _, _ in timed), text)
            starts = [wa for _, wa, _ in timed]
            self.assertEqual(starts, sorted(starts))
            self.assertTrue(all(a <= wa < wb <= b for _, wa, wb in timed))
            differs = differs or turn_word_spans(turn) != turn_word_spans(turn[:4])
        self.assertTrue(differs, "aligned times should differ from the character-share estimate")
        self.assertEqual(item["words"], [" ".join(t[3] for t in item["turns"] if t[0] == j) for j in range(2)])

    def test_round4_backbone_adapters_without_upstream_packages(self) -> None:
        """Mel length, Parakeet confidence, Moonshine row length, hybrid NaN guard and the Parakeet env check."""
        from types import SimpleNamespace

        from sasr.backbones import MOONSHINE_MIN_SAMPLES, MoonshineBackbone, ParakeetBackbone
        from sasr.env import SASR_PROFILES
        from sasr.hybrid import turn_uncertainty

        # upstream counts floor(L / hop) valid frames; the extra STFT frame is zeroed
        bank = mel_filterbank_128(torch.device("cpu"))
        mel, lens = differentiable_log_mel(torch.randn(2, 16000), torch.tensor([16000, 8000]), fb=bank)
        self.assertEqual(lens.tolist(), [100, 50])
        self.assertEqual(mel.shape[-1], 101)
        self.assertEqual(float(mel[0, :, 100:].abs().max()), 0.0)
        self.assertEqual(float(mel[1, :, 50:].abs().max()), 0.0)

        # Parakeet: mean token probability; nothing recognised -> 0; no confidence from the decoder -> NaN, not a guess
        hyps = [
            SimpleNamespace(text="hello there", token_confidence=[0.9, 0.7]),
            SimpleNamespace(text="", token_confidence=[]),
            SimpleNamespace(text="no numbers", token_confidence=None),
        ]
        pb = ParakeetBackbone.__new__(ParakeetBackbone)
        torch.nn.Module.__init__(pb)
        pb.model = SimpleNamespace(
            eval=lambda: None,
            decoding=SimpleNamespace(rnnt_decoder_predictions_tensor=lambda enc, enc_len, return_hypotheses=True: hyps),
        )
        pb._encode = lambda mel4, frame_lens: (torch.zeros(3, 4, 5), torch.tensor([5, 5, 5]))
        pb.token_confidence_error, pb._warned_no_confidence = "", False
        texts, conf = pb.transcribe(torch.zeros(3, 4, 128, 10), torch.zeros(3, 1600), torch.tensor([10] * 3), torch.tensor([1600] * 3))
        self.assertEqual(texts, ["hello there", "", "no numbers"])
        self.assertAlmostEqual(float(conf[0]), 0.8, places=5)
        self.assertEqual(float(conf[1]), 0.0)
        self.assertTrue(math.isnan(float(conf[2])))

        # hybrid routing refuses to rank a turn whose confidence is missing
        with self.assertRaises(ValueError):
            turn_uncertainty({"overlap_share": 0.1, "sep_conf": 0.9, "asr_conf": float("nan")})
        self.assertAlmostEqual(turn_uncertainty({"overlap_share": 0.1, "asr_conf": float("nan")}, strategy="overlap_only"), 0.1)

        # Moonshine rows keep their own length; only a row the conv stem cannot take is zero-padded
        mb = MoonshineBackbone.__new__(MoonshineBackbone)
        torch.nn.Module.__init__(mb)
        mb._model_dtype = torch.float32
        short, short_mask = mb._unpadded_row(torch.ones(2, 3000), torch.tensor([500, 3000]), 0)
        self.assertEqual(tuple(short.shape), (1, MOONSHINE_MIN_SAMPLES))
        self.assertEqual(float(short[0, :500].min()), 1.0)
        self.assertEqual(float(short[0, 500:].abs().max()), 0.0)
        self.assertEqual(int(short_mask.sum()), MOONSHINE_MIN_SAMPLES)
        self.assertEqual(tuple(mb._unpadded_row(torch.ones(2, 3000), torch.tensor([500, 3000]), 1)[0].shape), (1, 3000))

        # the TDT loss needs numba's CUDA target, which NeMo 3 only brings through the cu12 extra
        self.assertTrue(any("numba-cuda" in req for req in SASR_PROFILES["parakeet"]))
        self.assertIn("cuda.is_available()", SASR_CHECKS["parakeet"])

        # Cohere v5 processor compatibility: decode(2D) without batch_decode, v4 fallback, and audio_chunk_index stripping
        from sasr.backbones import CohereAsrBackbone, _decode_first

        class _V5Proc:
            def decode(self, seqs: torch.Tensor, skip_special_tokens: bool = True, audio_chunk_index: object = None) -> list[str]:
                assert seqs.ndim == 2 and skip_special_tokens
                return [f"v5 text chunk={audio_chunk_index}"]

        class _V4Proc:
            def decode(self, seqs: torch.Tensor, skip_special_tokens: bool = True) -> str:
                raise TypeError("1D only")

            def batch_decode(self, seqs: torch.Tensor, skip_special_tokens: bool = True) -> list[str]:
                return ["  v4 text  "]

        s2d = torch.tensor([[1, 2, 3]])
        self.assertEqual(_decode_first(_V5Proc(), s2d), "v5 text chunk=None")
        self.assertEqual(_decode_first(_V5Proc(), s2d, audio_chunk_index=[0]), "v5 text chunk=[0]")
        self.assertEqual(_decode_first(_V4Proc(), s2d), "v4 text")

        cb = CohereAsrBackbone.__new__(CohereAsrBackbone)
        torch.nn.Module.__init__(cb)
        cb.cfg = SasrConfig("cohere_mock", backbone="cohere_nano")
        cb._model_dtype = torch.float32
        cb._pending_mel4 = None
        seen_gen_kw: list[dict[str, object]] = []

        class _Req(dict):
            def to(self, *_a: object, **_k: object) -> "_Req":
                return self

        class _MockCohereProc(_V5Proc):
            def apply_transcription_request(self, *, audio: object, language: str = "en") -> _Req:
                return _Req({
                    "input_features": torch.zeros(1, 10, 128),
                    "decoder_input_ids": torch.tensor([[7, 8]]),
                    "audio_chunk_index": [0],
                })

        class _MockCohereModel:
            device = torch.device("cpu")

            def eval(self) -> None:
                return None

            def forward(self, input_features: torch.Tensor, decoder_input_ids: torch.Tensor | None = None) -> None:
                return None

            def generate(self, input_features: torch.Tensor, decoder_input_ids: torch.Tensor, max_new_tokens: int = 16) -> torch.Tensor:
                seen_gen_kw.append({"has_feat": input_features.shape, "dec": decoder_input_ids.tolist(), "cap": max_new_tokens})
                return torch.tensor([[7, 8, 11, 12]])

        cb.processor = _MockCohereProc()
        cb.model = _MockCohereModel()
        out_txt = cb.official_transcribe(torch.zeros(1, 16000), torch.tensor([16000]), max_new_tokens=32)
        self.assertEqual(out_txt, ["v5 text chunk=[0]"])
        self.assertEqual(len(seen_gen_kw), 1)

    def test_round4_nonfinite_run_stops_and_counters_survive_resume(self) -> None:
        """A run that only skips steps must not finish; skipped steps and elapsed time carry over a resume."""
        from unittest import mock

        import sasr.train as sasr_train

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg = SasrConfig(
                "smoke_r4",
                backbone="stub_mel",
                mode="turn",
                synthetic=True,
                seconds=8.0,
                n_talkers=(2, 3),
                n_rooms_train=2,
                n_rooms_val=2,
                val_ms=(1,),
                batch_size=1,
                grad_accum=1,
                max_steps=2,
                val_every=1,
                ckpt_every=1,
                n_val=1,
                num_workers=0,
            )
            orig_compute = SASRModel.compute_loss

            def _always_nan(self_m: SASRModel, spans: object) -> tuple[torch.Tensor, dict[str, float]]:
                loss, st = orig_compute(self_m, spans)  # type: ignore[arg-type]
                return loss * float("nan"), st

            with mock.patch.object(SASRModel, "compute_loss", _always_nan), mock.patch.object(sasr_train, "MAX_CONSECUTIVE_BAD_STEPS", 2):
                with self.assertRaises(RuntimeError):
                    sasr_train.train_loop(cfg, tmp / "data", tmp / "dead", tmp / "banks", [], "cpu")
            self.assertFalse((tmp / "dead" / "summary.json").exists())

            calls = {"n": 0}

            def _nan_first(self_m: SASRModel, spans: object) -> tuple[torch.Tensor, dict[str, float]]:
                calls["n"] += 1
                loss, st = orig_compute(self_m, spans)  # type: ignore[arg-type]
                return (loss * float("nan"), st) if calls["n"] == 1 else (loss, st)

            with mock.patch.object(SASRModel, "compute_loss", _nan_first):
                first = sasr_train.train_loop(cfg, tmp / "data", tmp / "keep", tmp / "banks", [], "cpu")
            self.assertEqual(first["skipped_nan_steps"], 1)
            saved = torch.load(tmp / "keep" / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved["skipped_nan_steps"], 1)
            self.assertGreater(saved["wall_sec"], 0.0)

            resumed = sasr_train.train_loop(
                SasrConfig(**{**cfg.__dict__, "max_steps": 3}), tmp / "data", tmp / "keep", tmp / "banks", [], "cpu"
            )
            self.assertEqual(resumed["trained_steps"], 3)
            self.assertEqual(resumed["skipped_nan_steps"], 1)
            self.assertGreaterEqual(resumed["wall_sec"], saved["wall_sec"])

            # A step that runs out of GPU memory is skipped the same way and the run goes on to finish
            calls["n"] = 0

            def _oom_first(self_m: SASRModel, spans: object) -> tuple[torch.Tensor, dict[str, float]]:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
                return orig_compute(self_m, spans)  # type: ignore[arg-type]

            with mock.patch.object(SASRModel, "compute_loss", _oom_first):
                oom = sasr_train.train_loop(cfg, tmp / "data", tmp / "oom", tmp / "banks", [], "cpu")
            self.assertEqual(oom["trained_steps"], 2)
            self.assertEqual(oom["skipped_nan_steps"], 1)
            oom_rows = [json.loads(line) for line in (tmp / "oom" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(row.get("skipped_oom") == 1.0 for row in oom_rows))

            # the true-activity pass is scored only at the last step of a run; model selection reads the disturbed one
            vals = {}
            for line in (tmp / "keep" / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if "val" in row:
                    vals.setdefault(row["step"], row["val"])
            self.assertIn("m1_disturbed", vals[1])
            self.assertFalse(any("reference" in key for key in vals[1]))
            self.assertIn("m1_reference", vals[2])
            self.assertIn("m1_reference", vals[3])

    def test_training_rows_fit_the_memory_budget(self) -> None:
        import random as _random

        from sasr.model import pick_rows_within_budget

        def rows(lens):
            return [{"X_ref": torch.zeros(1, n), "id": i} for i, n in enumerate(lens)]

        # everything fits: untouched, same objects in the same order
        small = rows([1000, 2000, 1500])
        self.assertIs(pick_rows_within_budget(small, 8000, _random.Random(0)), small)
        # 24 whole 40 s rows (the batch that ran out of memory): only two fit in 8000 row-frames
        big = rows([4000] * 24)
        kept = pick_rows_within_budget(big, 8000, _random.Random(0))
        self.assertEqual(len(kept), 2)
        self.assertEqual([r["id"] for r in kept], sorted(r["id"] for r in kept))
        # mixed lengths: the padded size (rows x longest row) never exceeds the budget, whatever the draw
        seen = set()
        for seed in range(50):
            mixed = rows([300, 1900, 700, 2000, 450, 1200, 800, 1600, 250, 1000])
            kept = pick_rows_within_budget(mixed, 6000, _random.Random(seed))
            longest = max(r["X_ref"].shape[-1] for r in kept)
            self.assertLessEqual(len(kept) * longest, 6000)
            self.assertGreaterEqual(len(kept), 3)
            seen.update(r["id"] for r in kept)
        self.assertEqual(seen, set(range(10)), "every row must be reachable over many steps")
        # a single row longer than the budget is still trained on
        self.assertEqual(len(pick_rows_within_budget(rows([9000, 9000]), 8000, _random.Random(0))), 1)

        # through the model: the cap applies only when asked for (training), never by default (validation, scoring)
        cfg = SasrConfig("budget", backbone="stub_mel", mode="full", synthetic=True, full_max_sec=0.0)
        self.assertEqual(SasrConfig("d", backbone="sep_only").max_row_frames, 8000)
        model = SASRModel(cfg, device="cpu")
        S = 16000 * 4
        audio = torch.randn(1, 4, S) * 0.01
        mask = torch.ones(1, 4, dtype=torch.bool)
        act = torch.ones(3, int(4 / 0.25), dtype=torch.bool)
        whole = model.prepare_spans(audio, mask, [act], None)
        capped = model.prepare_spans(audio, mask, [act], None, max_row_frames=450, row_rng=_random.Random(1))
        self.assertEqual(whole.X_ref.shape[0], 3)
        self.assertEqual(capped.X_ref.shape[0], 1)
        self.assertEqual(len(capped.owner_talker), 1)

        # automatic GPU-tier hardware plan (L4 24GB -> A100 40GB -> A100/H100 80GB) keeps fingerprint invariant!
        from sasr.train import REFERENCE_GPU_BYTES, auto_hardware_plan

        cfg_turn = SasrConfig("hw_t", backbone="parakeet_0.6b", mode="turn", batch_size=2, grad_accum=2)
        cfg_full = SasrConfig("hw_f", backbone="parakeet_0.6b", mode="full", batch_size=2, grad_accum=2)
        fp_turn_before = cfg_turn.fingerprint()
        fp_full_before = cfg_full.fingerprint()

        hw_l4 = auto_hardware_plan(cfg_turn, REFERENCE_GPU_BYTES, gpu_major=8, gpu_name="NVIDIA L4", cpu_count=8)
        self.assertEqual(hw_l4["tier"], "24GB")
        self.assertTrue(hw_l4["tf32"])
        self.assertEqual(hw_l4["row_frames"], 8000)
        self.assertEqual((hw_l4["eff_batch_size"], hw_l4["eff_grad_accum"]), (2, 2))
        self.assertEqual(hw_l4["eff_num_workers"], 4)

        hw_a100_40 = auto_hardware_plan(cfg_turn, 40 * (2**30), gpu_major=8, gpu_name="NVIDIA A100-SXM4-40GB", cpu_count=12)
        self.assertEqual(hw_a100_40["tier"], "40GB")
        self.assertTrue(hw_a100_40["tf32"])
        self.assertEqual(hw_a100_40["row_frames"], 14500)
        self.assertEqual((hw_a100_40["eff_batch_size"], hw_a100_40["eff_grad_accum"]), (2, 2))
        self.assertEqual(hw_a100_40["eff_num_workers"], 8)

        hw_h100_turn = auto_hardware_plan(cfg_turn, 80 * (2**30), gpu_major=9, gpu_name="NVIDIA H100 80GB HBM3", cpu_count=16)
        self.assertEqual(hw_h100_turn["tier"], "80GB+")
        self.assertTrue(hw_h100_turn["tf32"])
        self.assertEqual(hw_h100_turn["row_frames"], 29000)
        # Turn mode on 80GB+ merges 2x2 into 4x1 (same 4 meetings/step, half the micro-batch passes!)
        self.assertEqual((hw_h100_turn["eff_batch_size"], hw_h100_turn["eff_grad_accum"]), (4, 1))
        self.assertEqual(hw_h100_turn["eff_num_workers"], 12)

        hw_h100_full = auto_hardware_plan(cfg_full, 80 * (2**30), gpu_major=9, gpu_name="NVIDIA H100 80GB HBM3", cpu_count=16)
        # Full mode on 80GB+ keeps 2x2 so total step capacity is 2 x 29000 = 58000 row-frames (~0% dropped rows!)
        self.assertEqual((hw_h100_full["eff_batch_size"], hw_h100_full["eff_grad_accum"]), (2, 2))
        self.assertEqual(cfg_turn.fingerprint(), fp_turn_before)
        self.assertEqual(cfg_full.fingerprint(), fp_full_before)

    def test_end_to_end_train_loop_and_resume_smoke(self) -> None:
        from sasr.train import train_loop

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg = SasrConfig(
                "smoke_turn",
                backbone="stub_mel",
                mode="turn",
                synthetic=True,
                seconds=8.0,
                n_talkers=(2, 3),
                n_rooms_train=2,
                n_rooms_val=2,
                val_ms=(1, 2, 4),
                batch_size=1,
                grad_accum=1,
                max_steps=1,
                val_every=1,
                ckpt_every=1,
                n_val=2,
                num_workers=0,
            )
            s1 = train_loop(cfg, tmp / "data", tmp / "run", tmp / "banks", [], "cpu")
            # Item 4: Verify pyroomacoustics bank directory naming (seed=11, engine=pyroomacoustics)
            self.assertTrue((tmp / "banks" / "meetingbank_v1_pyroomacoustics_s11_n2").is_dir())
            self.assertGreater(s1["lora_modules"], 0)
            self.assertFalse(s1["warm_started"])
            self.assertEqual(s1["started_from"], "")
            # Item 8: Verify ckpt.pt was saved AFTER validation (checked_step == 1)
            ck1 = torch.load(tmp / "run" / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck1["checked_step"], 1)

            cfg2 = SasrConfig(**{**cfg.__dict__, "max_steps": 2, "val_every": 2})
            s2 = train_loop(cfg2, tmp / "data", tmp / "run", tmp / "banks", [], "cpu")
            self.assertEqual(s2["trained_steps"], 2)

            # Item 10: Missing --start-from must fail-fast instead of silently cold-starting
            cfg_warm = SasrConfig(**{**cfg.__dict__, "name": "smoke_warm"})
            with self.assertRaises(FileNotFoundError):
                train_loop(cfg_warm, tmp / "data", tmp / "run_bad_warm", tmp / "banks", [], "cpu", start_from=tmp / "missing.pt")

            # Valid warm-start records warm_started=True and started_from_fingerprint
            sw = train_loop(cfg_warm, tmp / "data", tmp / "run_warm", tmp / "banks", [], "cpu", start_from=tmp / "run" / "best.pt")
            self.assertTrue(sw["warm_started"])
            self.assertTrue(sw["started_from"].endswith("best.pt"))
            self.assertEqual(sw["started_from_fingerprint"], cfg.fingerprint())

            # Item 8: A NaN loss spike must be skipped without corrupting model weights or saved checkpoints
            from unittest import mock

            orig_compute = SASRModel.compute_loss
            calls = {"n": 0}

            def _nan_first(self_m: SASRModel, spans: object) -> tuple[torch.Tensor, dict[str, float]]:
                calls["n"] += 1
                loss, st = orig_compute(self_m, spans)  # type: ignore[arg-type]
                if calls["n"] == 1:
                    return loss * float("nan"), {**st, "total": float("nan")}
                return loss, st

            cfg_nan = SasrConfig(**{**cfg.__dict__, "name": "smoke_nan", "max_steps": 2, "val_every": 2})
            with mock.patch.object(SASRModel, "compute_loss", _nan_first):
                sn = train_loop(cfg_nan, tmp / "data", tmp / "run_nan", tmp / "banks", [], "cpu")
            self.assertEqual(sn["skipped_nan_steps"], 1)
            ck_nan = torch.load(tmp / "run_nan" / "ckpt.pt", map_location="cpu", weights_only=False)
            for k, tensor in ck_nan["model"].items():
                self.assertTrue(bool(torch.isfinite(tensor).all()), f"NaN leaked into checkpoint tensor {k}")


if __name__ == "__main__":
    unittest.main()
