"""End-to-end SASR Model uniting whole-session physics/voice signatures, Turn/Full slicing, separator, and ASR."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from meeting.model import VoiceEncoder
from sasr.backbones import SpatialBackbone, build_backbone
from sasr.config import SasrConfig
from sasr.frontend import SpatialVoiceSeparator, extract_voice_signatures
from sasr.loss import separation_loss
from sasr.physics import ACTIVITY_STEP_SEC, HOP, activity_on_frames, session_spatial_maps
from sasr.scenes import activity_spans, assign_turn_words, full_windows, states
from trackc2.space import choose_reference


@dataclass
class PreparedSpans:
    """Padded batch of either full-session talker rows (``mode="full"``) or cropped talker turns (``mode="turn"``)."""

    X_ref: torch.Tensor
    Y_mvdr: torch.Tensor
    C_target: torch.Tensor
    C_interf: torch.Tensor
    state: torch.Tensor
    true_state: torch.Tensor
    has_space: torch.Tensor
    v_q: torch.Tensor
    frame_lens: torch.Tensor
    sample_lens: torch.Tensor
    max_samples: int
    owner_meeting: list[int]
    owner_talker: list[int]
    bounds_samples: list[tuple[int, int]]
    texts: list[str]
    target_wave: torch.Tensor | None = None


def _load_real_speech_sample(data_root: Path | None, device: torch.device, allow_synthetic: bool = False) -> tuple[torch.Tensor, str]:
    """Locate a real 16 kHz English speech clip (2.0-5.0 s) for meaningful 0-step verification."""
    import soundfile as sf

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    # The clip bundled in sasr/assets/ comes first: it is always checked out (the sparse checkout drops data/*/audio),
    # every run then verifies on the same audio, and a LibriSpeech tree under --data-root is not walked for nothing.
    search_roots = [pkg_dir / "assets"]
    if data_root is not None and Path(data_root).is_dir():
        search_roots.append(Path(data_root))
    search_roots.extend([repo_root / "data" / "eval-dev" / "audio", repo_root / "data" / "eval-t2" / "audio"])

    for root in search_roots:
        if not root.is_dir():
            continue
        for ext in ("*.flac", "*.wav"):
            for f in sorted(root.rglob(ext))[:15]:
                wav, sr = sf.read(f, dtype="float32", always_2d=True)
                if sr != 16000:
                    continue
                mono = wav[:, 0]
                win = min(len(mono), 48000)
                if win < 16000:
                    continue
                for start in range(0, len(mono) - win + 1, 8000):
                    clip = mono[start : start + win]
                    if float((clip**2).mean() ** 0.5) > 0.012:
                        return torch.from_numpy(clip.copy()).to(device), str(f)

    if not allow_synthetic:
        raise RuntimeError(
            "verify_0step could not find a real 16 kHz speech sample in --data-root or sasr/assets/verify_speech_16k.wav"
        )

    # Offline fallback strictly for unit-test stubs if assets were explicitly bypassed
    t = torch.arange(32000, device=device, dtype=torch.float32) / 16000.0
    synth = 0.12 * torch.sin(2 * math.pi * 220.0 * t) + 0.08 * torch.sin(2 * math.pi * 660.0 * t)
    return synth, "synthetic_stub_tone"


def pick_rows_within_budget(items: list[dict[str, Any]], max_row_frames: int, rng: Any = None) -> list[dict[str, Any]]:
    """Random subset of rows whose padded size (rows x longest row, in frames) fits ``max_row_frames``.

    Rows are tried in random order and one that would push the padded size over the budget is skipped, so short
    rows can still fill what a long row left.  At least one row is always kept.  The original order is preserved.
    """
    lens = [int(it["X_ref"].shape[-1]) for it in items]
    if len(items) * max(lens) <= max_row_frames:
        return items
    order = list(range(len(items)))
    (rng or random).shuffle(order)
    kept: list[int] = []
    longest = 0
    for i in order:
        if not kept or (len(kept) + 1) * max(longest, lens[i]) <= max_row_frames:
            kept.append(i)
            longest = max(longest, lens[i])
    return [items[i] for i in sorted(kept)]


class SASRModel(nn.Module):
    """Unified Spatial-Voice Separator + Plug-and-Play Spatial ASR supporting ``turn`` and ``full`` modes."""

    def __init__(self, cfg: SasrConfig, device: str = "cpu", backbone: SpatialBackbone | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.separator = SpatialVoiceSeparator(cfg).to(device)
        self.backbone = (backbone if backbone is not None else build_backbone(cfg, device)).to(device)

    def train(self, mode: bool = True) -> "SASRModel":
        super().train(mode)
        # Ensure backbone's frozen BatchNorm freeze hook runs whenever SASRModel.train() is called
        self.backbone.train(mode)
        return self

    def trainable_state(self) -> dict[str, torch.Tensor]:
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if k in keep or k.startswith("separator.")
        }

    def load_trainable(self, state: dict[str, torch.Tensor], strict_separator: bool = True) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        if strict_separator:
            sep_missing = [m for m in missing if m.startswith("separator.")]
            if sep_missing:
                raise ValueError(f"Checkpoint missing separator weights: {sep_missing[:5]}")
        if unexpected:
            raise ValueError(f"Unexpected keys in SASR checkpoint: {unexpected[:5]}")

    def prepare_spans(
        self,
        audio: torch.Tensor,
        mask: torch.Tensor,
        told_activities: Sequence[torch.Tensor],
        voice_encoder: VoiceEncoder | None,
        *,
        true_activities: Sequence[torch.Tensor] | None = None,
        target_audios: torch.Tensor | None = None,
        words_per_meeting: Sequence[Sequence[str]] | None = None,
        turns_per_meeting: Sequence[Sequence[Sequence[Any]]] | None = None,
        activity_step_sec: float = ACTIVITY_STEP_SEC,
        mode_override: str | None = None,
        split_full: bool = True,
        max_row_frames: int = 0,
        row_rng: Any = None,
    ) -> PreparedSpans | None:
        """Cut every meeting into the rows the separator and the ASR backbone see.

        ``turn`` mode makes one row per active turn of a talker.  ``full`` mode covers the whole session: one row
        per talker, or, when the session is longer than ``cfg.full_max_sec``, a few windows cut where that talker
        is silent (windows without any told activity are dropped, as in ``turn`` mode).  ``split_full=False`` and
        the separator-only run keep the session whole, which stem export and the 0-step check rely on.
        """
        mode = mode_override or self.cfg.mode
        full_limit = self.cfg.full_max_sec if (split_full and self.cfg.backbone != "sep_only") else 0.0
        device = audio.device
        B, _, S_total = audio.shape
        refs = choose_reference(audio, mask)

        items: list[dict[str, Any]] = []
        for b in range(B):
            told = told_activities[b].to(device=device)
            K = int(told.shape[0])
            if K == 0:
                continue
            truth = true_activities[b].to(device=device) if true_activities is not None else told
            ref_idx = int(refs[b].item())
            wave_ref = audio[b, ref_idx]

            sp = session_spatial_maps(audio[b], mask[b], ref_idx, told, activity_step_sec=activity_step_sec)
            v_all = extract_voice_signatures(wave_ref, told, voice_encoder, step_sec=activity_step_sec)
            T_full = sp["X_ref"].shape[-1]
            st_told = activity_on_frames(states(told > 0.5), T_full, step_sec=activity_step_sec)
            st_true = activity_on_frames(states(truth > 0.5), T_full, step_sec=activity_step_sec)

            for k in range(K):
                whole = [(0, S_total)]
                if mode == "full":
                    spans = (
                        full_windows(told[k] > 0.5, S_total, step_sec=activity_step_sec, max_sec=full_limit)
                        if full_limit > 0
                        else whole
                    )
                else:
                    spans = activity_spans(
                        told[k] > 0.5,
                        S_total,
                        step_sec=activity_step_sec,
                        merge_gap_sec=self.cfg.turn_merge_gap_sec,
                        pad_sec=self.cfg.turn_pad_sec,
                        max_sec=self.cfg.turn_max_sec,
                    )
                if not spans:
                    continue

                has_words = words_per_meeting is not None and k < len(words_per_meeting[b])
                if mode == "full" and spans == whole and has_words:
                    span_texts = [words_per_meeting[b][k]]
                elif turns_per_meeting is not None:
                    span_texts = assign_turn_words(spans, turns_per_meeting[b], k)
                elif mode == "full" and has_words:
                    raise ValueError("a full-mode session cut into windows needs turns_per_meeting to place the words")
                else:
                    span_texts = [""] * len(spans)

                for (sa, sb), txt in zip(spans, span_texts):
                    fa = sa // HOP
                    fb = min(T_full, (sb // HOP) + 1)
                    tgt = target_audios[b, k, sa:sb] if target_audios is not None and k < target_audios.shape[1] else None
                    items.append({
                        "X_ref": sp["X_ref"][k, :, fa:fb],
                        "Y_mvdr": sp["Y_mvdr"][k, :, fa:fb],
                        "C_target": sp["C_target"][k, :, fa:fb],
                        "C_interf": sp["C_interf"][k, :, fa:fb],
                        "state": st_told[k, fa:fb],
                        "true_state": st_true[k, fa:fb],
                        "has_space": sp["has_space"][k],
                        "v_q": v_all[k],
                        "n_samples": sb - sa,
                        "meeting": b,
                        "talker": k,
                        "bounds": (sa, sb),
                        "text": txt,
                        "target": tgt,
                    })

        if not items:
            return None
        if max_row_frames > 0:
            items = pick_rows_within_budget(items, max_row_frames, row_rng)

        max_T = max(it["X_ref"].shape[-1] for it in items)
        max_S = max(it["n_samples"] for it in items)
        pad_f = lambda t, val=0: F.pad(t, (0, max_T - t.shape[-1]), value=val)  # noqa: E731

        has_tgt = all(it["target"] is not None for it in items)
        target_wave = (
            torch.stack([F.pad(it["target"], (0, max_S - it["target"].shape[-1])) for it in items])
            if has_tgt
            else None
        )

        return PreparedSpans(
            X_ref=torch.stack([pad_f(it["X_ref"]) for it in items]),
            Y_mvdr=torch.stack([pad_f(it["Y_mvdr"]) for it in items]),
            C_target=torch.stack([pad_f(it["C_target"]) for it in items]),
            C_interf=torch.stack([pad_f(it["C_interf"]) for it in items]),
            state=torch.stack([pad_f(it["state"], 0) for it in items]),
            true_state=torch.stack([pad_f(it["true_state"], 0) for it in items]),
            has_space=torch.stack([it["has_space"] for it in items]),
            v_q=torch.stack([it["v_q"] for it in items]),
            frame_lens=torch.tensor([it["X_ref"].shape[-1] for it in items], dtype=torch.long, device=device),
            sample_lens=torch.tensor([it["n_samples"] for it in items], dtype=torch.long, device=device),
            max_samples=max_S,
            owner_meeting=[it["meeting"] for it in items],
            owner_talker=[it["talker"] for it in items],
            bounds_samples=[it["bounds"] for it in items],
            texts=[it["text"] for it in items],
            target_wave=target_wave,
        )

    def forward_spans(self, spans: PreparedSpans) -> dict[str, torch.Tensor]:
        sep_out = self.separator(
            spans.X_ref,
            spans.Y_mvdr,
            spans.C_target,
            spans.C_interf,
            spans.state,
            spans.has_space,
            spans.v_q,
            length=spans.max_samples,
            frame_lens=spans.frame_lens,
            sample_lens=spans.sample_lens,
        )
        mel4_native, mel_lens = self.backbone.build_native_mel4(
            sep_out, spans.sample_lens, use_spatial_stem=self.cfg.use_spatial_stem
        )
        return {**sep_out, "mel4_native": mel4_native, "mel_lens": mel_lens}

    def compute_loss(self, spans: PreparedSpans) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.forward_spans(spans)
        total = out["wave_hat"].sum() * 0.0
        stats: dict[str, float] = {}

        if spans.target_wave is not None:
            l_sep, sep_stats = separation_loss(
                out["Y_hat"],
                out["wave_hat"],
                spans.target_wave,
                spans.true_state,
                self.cfg,
                frame_lens=spans.frame_lens,
                sample_lens=spans.sample_lens,
                conf_logits=out.get("conf_logits"),
            )
            total = total + l_sep
            stats.update(sep_stats)

        if self.cfg.asr_weight > 0 and self.cfg.backbone != "sep_only":
            l_asr = self.backbone.asr_loss(
                out["mel4_native"], out["wave_hat"], out["mel_lens"], spans.sample_lens, spans.texts
            )
            total = total + self.cfg.asr_weight * l_asr
            stats["asr"] = float(l_asr.detach())
        else:
            stats["asr"] = 0.0

        stats["total"] = float(total.detach())
        return total, stats

    def verify_0step_equivalence(
        self,
        device: str | torch.device = "cpu",
        data_root: Path | None = None,
        sample_wave: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Strictly verify 4 invariants on REAL speech before GPU training:
        1. Differentiable ``_native_mel`` matches upstream ``preprocessor`` / ``feature_extractor``.
        2. 0-step 4-channel SASR transcription equals unmodified official 1-channel transcription (and is non-empty on real models).
        3. Padded-batch decoding of utterance 0 beside a longer utterance equals standalone decoding of utterance 0.
        4. ``L_asr.backward()`` delivers finite positive gradient to ``separator.mask_head``.
        """
        from trackc.text import normalise

        dev = torch.device(device)
        self.eval()
        is_stub = self.cfg.backbone in ("stub_mel", "stub_wave", "sep_only")
        if sample_wave is not None:
            speech_short, src_name = sample_wave.to(dev).float(), "provided_tensor"
        else:
            speech_short, src_name = _load_real_speech_sample(data_root, dev, allow_synthetic=is_stub)

        s_short = (int(speech_short.numel()) // HOP) * HOP
        speech_short = speech_short[:s_short]
        # Use a 5x longer companion utterance (e.g. 3 s beside 15 s) so GroupNorm/padding scale drift cannot hide!
        rep_factor = 5
        s_long = s_short * rep_factor

        audio_short = torch.zeros(1, 4, s_short, device=dev)
        audio_short[0, 0] = speech_short
        audio_batch = torch.zeros(2, 4, s_long, device=dev)
        audio_batch[0, 0, :s_short] = speech_short
        # Companion utterance (tiled real speech across the full long duration)
        audio_batch[1, 0] = speech_short.repeat(rep_factor)[:s_long]

        m1_single = torch.tensor([[True, False, False, False]], device=dev)
        m1_batch = m1_single.expand(2, -1)
        n_tok_short = max(1, s_short // 2000)
        n_tok_long = max(1, s_long // 2000)
        act_short = torch.ones(1, n_tok_short, dtype=torch.bool, device=dev)
        act_long = torch.ones(1, n_tok_long, dtype=torch.bool, device=dev)

        with torch.no_grad():
            # 1) Direct Mel tensor comparison against official upstream preprocessor
            mel_stats = self.backbone.check_native_mel_against_official(
                speech_short.unsqueeze(0), torch.tensor([s_short], dtype=torch.long, device=dev)
            )

            # 2) Official unmodified pipeline decode vs 0-step 4-channel SASR decode on real speech
            official_txt = self.backbone.official_transcribe(
                speech_short.unsqueeze(0), torch.tensor([s_short], dtype=torch.long, device=dev), max_new_tokens=96
            )
            if not is_stub and not normalise(official_txt[0]).strip():
                raise RuntimeError(f"Official {self.cfg.backbone} decoded empty string on speech sample {src_name}")

            sp_single = self.prepare_spans(audio_short, m1_single, [act_short], None, mode_override="full", split_full=False)
            assert sp_single is not None
            out_on = self.forward_spans(sp_single)
            wave_diff = float((out_on["wave_hat"][0] - audio_short[0, 0]).abs().max().item())
            txt_4ch, conf_4ch = self.backbone.transcribe(
                out_on["mel4_native"], out_on["wave_hat"], out_on["mel_lens"], sp_single.sample_lens, 96
            )
            step0_conf = float(conf_4ch[0].item())

            # 3) Padded-batch decoding consistency (utterance 0 padded alongside longer utterance 1)
            sp_batch = PreparedSpans(
                X_ref=torch.cat([F.pad(sp_single.X_ref, (0, (s_long // HOP + 1) - sp_single.X_ref.shape[-1])),
                                 F.pad(sp_single.X_ref, (0, (s_long // HOP + 1) - sp_single.X_ref.shape[-1]))], dim=0),
                Y_mvdr=torch.cat([F.pad(sp_single.Y_mvdr, (0, (s_long // HOP + 1) - sp_single.Y_mvdr.shape[-1])),
                                  F.pad(sp_single.Y_mvdr, (0, (s_long // HOP + 1) - sp_single.Y_mvdr.shape[-1]))], dim=0),
                C_target=torch.zeros(2, sp_single.C_target.shape[1], s_long // HOP + 1, device=dev),
                C_interf=torch.zeros(2, sp_single.C_interf.shape[1], s_long // HOP + 1, device=dev),
                state=torch.ones(2, s_long // HOP + 1, dtype=torch.long, device=dev),
                true_state=torch.ones(2, s_long // HOP + 1, dtype=torch.long, device=dev),
                has_space=torch.zeros(2, dtype=torch.bool, device=dev),
                v_q=torch.zeros(2, sp_single.v_q.shape[-1], device=dev),
                frame_lens=torch.tensor([sp_single.frame_lens[0].item(), s_long // HOP + 1], dtype=torch.long, device=dev),
                sample_lens=torch.tensor([s_short, s_long], dtype=torch.long, device=dev),
                max_samples=s_long,
                owner_meeting=[0, 1],
                owner_talker=[0, 0],
                bounds_samples=[(0, s_short), (0, s_long)],
                texts=["", ""],
            )
            # Populate row 1 with actual full-length STFT of audio_batch[1, 0]
            sp_long = self.prepare_spans(audio_batch[1:2], m1_single, [act_long], None, mode_override="full", split_full=False)
            assert sp_long is not None
            T_b = max(sp_single.X_ref.shape[-1], sp_long.X_ref.shape[-1])
            sp_batch.X_ref = torch.stack([
                F.pad(sp_single.X_ref[0], (0, T_b - sp_single.X_ref.shape[-1])),
                F.pad(sp_long.X_ref[0], (0, T_b - sp_long.X_ref.shape[-1])),
            ])
            sp_batch.Y_mvdr = sp_batch.X_ref.clone()
            sp_batch.C_target = torch.zeros(2, sp_single.C_target.shape[1], T_b, device=dev)
            sp_batch.C_interf = torch.zeros(2, sp_single.C_interf.shape[1], T_b, device=dev)
            sp_batch.state = torch.ones(2, T_b, dtype=torch.long, device=dev)
            sp_batch.true_state = sp_batch.state.clone()
            sp_batch.frame_lens = torch.tensor([sp_single.frame_lens[0].item(), sp_long.frame_lens[0].item()], dtype=torch.long, device=dev)

            out_batch = self.forward_spans(sp_batch)
            txt_batch, _ = self.backbone.transcribe(
                out_batch["mel4_native"], out_batch["wave_hat"], out_batch["mel_lens"], sp_batch.sample_lens, 96
            )

        if wave_diff > 1e-3:
            raise RuntimeError(f"0-step M=1 separator waveform drift too large: {wave_diff:.6f}")
        if normalise(txt_4ch[0]) != normalise(official_txt[0]):
            raise RuntimeError(
                f"0-step 4ch SASR disagrees with unmodified official model: {txt_4ch[0]!r} vs {official_txt[0]!r}"
            )
        if normalise(txt_batch[0]) != normalise(txt_4ch[0]):
            raise RuntimeError(
                f"Padded-batch row 0 decode disagrees with standalone decode: {txt_batch[0]!r} vs {txt_4ch[0]!r}"
            )

        # 4) Gradient reachability from L_asr into separator.mask_head
        sep_grad_norm = 0.0
        if self.cfg.backbone != "sep_only":
            self.train()
            self.zero_grad(set_to_none=True)
            sp_single.texts = [normalise(official_txt[0]) or "hello world"]
            out_tr = self.forward_spans(sp_single)
            l_asr = self.backbone.asr_loss(
                out_tr["mel4_native"], out_tr["wave_hat"], out_tr["mel_lens"], sp_single.sample_lens, sp_single.texts
            )
            l_asr.backward()
            grad = self.separator.mask_head.weight.grad
            sep_grad_norm = 0.0 if grad is None else float(grad.abs().sum().item())
            if not math.isfinite(sep_grad_norm) or sep_grad_norm <= 0.0:
                raise RuntimeError(f"L_asr gradient failed to reach separator.mask_head (grad={sep_grad_norm})")
            self.zero_grad(set_to_none=True)
            self.eval()

        return {
            "backbone": self.cfg.backbone,
            "audio_source": src_name,
            "lora_modules": getattr(self.backbone, "lora_count", 0),
            "m1_wave_max_diff": round(wave_diff, 7),
            **mel_stats,
            "official_decode": official_txt[0],
            "sasr_step0_decode": txt_4ch[0],
            "sasr_step0_asr_conf": round(step0_conf, 4) if math.isfinite(step0_conf) else None,
            "padded_batch_row0_decode": txt_batch[0],
            "asr_to_separator_grad_l1": sep_grad_norm,
        }

    @torch.no_grad()
    def separate_session(
        self,
        audio: torch.Tensor,
        mask: torch.Tensor,
        activity: torch.Tensor,
        voice_encoder: VoiceEncoder | None,
        activity_step_sec: float = ACTIVITY_STEP_SEC,
    ) -> dict[str, torch.Tensor]:
        if int(activity.shape[0]) == 0:
            return {
                "stems": audio.new_zeros((0, audio.shape[-1])),
                "sep_conf": audio.new_zeros((0, 0)),
                "state": audio.new_zeros((0, 0), dtype=torch.long),
            }
        spans = self.prepare_spans(
            audio.unsqueeze(0),
            mask.unsqueeze(0),
            [activity],
            voice_encoder,
            activity_step_sec=activity_step_sec,
            mode_override="full",
            split_full=False,
        )
        assert spans is not None
        out = self.forward_spans(spans)
        return {
            "stems": out["wave_hat"][:, : audio.shape[-1]],
            "sep_conf": out["sep_conf"],
            "state": spans.state,
        }

    @torch.no_grad()
    def transcribe_meetings(
        self,
        audio: torch.Tensor,
        mask: torch.Tensor,
        told_activities: Sequence[torch.Tensor],
        voice_encoder: VoiceEncoder | None,
        activity_step_sec: float = ACTIVITY_STEP_SEC,
        keep_spatial_slice: bool = False,
    ) -> list[list[dict[str, Any]]]:
        """Transcribe ``B`` meetings; when ``keep_spatial_slice=True`` retains spatial inputs for 4-ch hybrid routing."""
        results: list[list[dict[str, Any]]] = [
            [{"talker": k, "text": "", "confidence": 1.0, "turns": []} for k in range(int(told_activities[b].shape[0]))]
            for b in range(len(audio))
        ]
        spans = self.prepare_spans(
            audio, mask, told_activities, voice_encoder, activity_step_sec=activity_step_sec
        )
        if spans is None:
            return results

        out = self.forward_spans(spans)
        texts, asr_confs = self.backbone.transcribe(
            out["mel4_native"], out["wave_hat"], out["mel_lens"], spans.sample_lens, self.cfg.max_new_tokens
        )

        for idx, txt in enumerate(texts):
            b = spans.owner_meeting[idx]
            k = spans.owner_talker[idx]
            sa, sb = spans.bounds_samples[idx]
            fl = int(spans.frame_lens[idx].item())
            sl = int(spans.sample_lens[idx].item())
            ov_share = float((spans.state[idx, :fl] == 3).float().mean().item())
            s_conf = float(out["sep_conf"][idx, :fl].mean().item())
            a_conf = float(asr_confs[idx].item())
            turn_entry: dict[str, Any] = {
                "start_sec": round(sa / 16000.0, 3),
                "end_sec": round(sb / 16000.0, 3),
                "text": txt,
                "overlap_share": round(ov_share, 4),
                "sep_conf": round(s_conf, 4),
                "asr_conf": round(a_conf, 4),
                "wave_piece": out["wave_hat"][idx, :sl].detach().cpu(),
            }
            if keep_spatial_slice:
                turn_entry["spatial_slice"] = {
                    "X_ref": spans.X_ref[idx, :, :fl].detach().cpu(),
                    "Y_mvdr": spans.Y_mvdr[idx, :, :fl].detach().cpu(),
                    "C_target": spans.C_target[idx, :, :fl].detach().cpu(),
                    "C_interf": spans.C_interf[idx, :, :fl].detach().cpu(),
                    "state": spans.state[idx, :fl].detach().cpu(),
                    "has_space": spans.has_space[idx].detach().cpu(),
                    "v_q": spans.v_q[idx].detach().cpu(),
                    "n_samples": sl,
                }
            results[b][k]["turns"].append(turn_entry)

        for b_rows in results:
            for row in b_rows:
                pieces = [t["text"] for t in row["turns"] if t["text"]]
                row["text"] = " ".join(pieces).strip()
                if row["turns"]:
                    row["confidence"] = float(sum(0.5 * (t["sep_conf"] + t["asr_conf"]) for t in row["turns"]) / len(row["turns"]))
        return results
