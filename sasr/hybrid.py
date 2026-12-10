"""Local Lightweight Separation + Distribution-Matched Selective Heavy-ASR Hybrid Routing.

Addresses GPT & Claude review item #5 (eliminating ``[mel, mel, 0, 0]`` train/test distribution mismatch):
- **Path A (4-channel SASR heavy model, ``make_sasr_4ch_heavy_fn``)**: Re-runs the heavy SASR model's own separator &
  native 4-channel Mel stem on the routed turn's precomputed ``spatial_slice`` (zero extra spatial covariance cost,
  100% identical 4-channel distribution to training).
- **Path B (Unmodified single-channel external ASR, ``heavy_transcribe``)**: Sends only the separated waveform
  ``wave_piece`` to a standard mono ASR (e.g. frozen ``Qwen3-ASR-1.7B``) whose native domain is single-channel audio.
- Supports comparing ``strategy="combined"`` (calibrated ``sep_conf`` + ``asr_conf`` + ``overlap``) against
  ``"overlap_only"`` and ``"random"`` baselines.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from sasr.model import PreparedSpans, SASRModel


def turn_uncertainty(
    turn: dict[str, Any],
    strategy: str = "combined",
    rng: random.Random | None = None,
    w_overlap: float = 0.40,
    w_sep: float = 0.30,
    w_asr: float = 0.30,
) -> float:
    """Compute routing priority score in ``[0, 1]`` under ``combined``, ``overlap_only``, or ``random`` strategy."""
    if strategy == "random":
        return (rng or random.Random(0)).random()
    ov = float(turn.get("overlap_share", 0.0))
    if strategy == "overlap_only":
        return max(0.0, min(1.0, ov))
    sep_c, asr_c = float(turn.get("sep_conf", 1.0)), float(turn.get("asr_conf", 1.0))
    if not (math.isfinite(sep_c) and math.isfinite(asr_c)):
        raise ValueError(
            f"turn has no usable confidence (sep_conf={sep_c}, asr_conf={asr_c}); "
            "the 'combined' strategy cannot rank it. Use 'overlap_only' or fix the backbone's confidence."
        )
    return max(0.0, min(1.0, w_overlap * ov + w_sep * (1.0 - sep_c) + w_asr * (1.0 - asr_c)))


def make_sasr_4ch_heavy_fn(
    heavy_model: SASRModel,
    device: str | torch.device = "cpu",
    batch_size: int = 8,
) -> Callable[[list[dict[str, Any]]], list[str]]:
    """Build a 4-channel distribution-matched heavy transcriber over ``spatial_slice`` dicts."""
    dev = torch.device(device)
    heavy_model.eval()

    @torch.no_grad()
    def _run(slices: list[dict[str, Any]]) -> list[str]:
        out_texts: list[str] = []
        for lo in range(0, len(slices), batch_size):
            chunk = slices[lo : lo + batch_size]
            max_T = max(int(s["X_ref"].shape[-1]) for s in chunk)
            max_S = max(int(s["n_samples"]) for s in chunk)
            pad_f = lambda t, val=0: F.pad(t.to(dev), (0, max_T - t.shape[-1]), value=val)  # noqa: E731
            st_padded = torch.stack([pad_f(s["state"], 0) for s in chunk])
            spans = PreparedSpans(
                X_ref=torch.stack([pad_f(s["X_ref"]) for s in chunk]),
                Y_mvdr=torch.stack([pad_f(s["Y_mvdr"]) for s in chunk]),
                C_target=torch.stack([pad_f(s["C_target"]) for s in chunk]),
                C_interf=torch.stack([pad_f(s["C_interf"]) for s in chunk]),
                state=st_padded,
                true_state=st_padded,
                has_space=torch.stack([s["has_space"].to(dev) for s in chunk]),
                v_q=torch.stack([s["v_q"].to(dev) for s in chunk]),
                frame_lens=torch.tensor([int(s["X_ref"].shape[-1]) for s in chunk], dtype=torch.long, device=dev),
                sample_lens=torch.tensor([int(s["n_samples"]) for s in chunk], dtype=torch.long, device=dev),
                max_samples=max_S,
                owner_meeting=[0] * len(chunk),
                owner_talker=list(range(len(chunk))),
                bounds_samples=[(0, int(s["n_samples"])) for s in chunk],
                texts=[""] * len(chunk),
                target_wave=None,
            )
            f_out = heavy_model.forward_spans(spans)
            txts, _ = heavy_model.backbone.transcribe(
                f_out["mel4_native"], f_out["wave_hat"], f_out["mel_lens"], spans.sample_lens, heavy_model.cfg.max_new_tokens
            )
            out_texts.extend(txts)
        return out_texts

    return _run


def route_hard_turns(
    fast_meetings: list[list[dict[str, Any]]],
    heavy_transcribe: Callable[[list[torch.Tensor]], Sequence[str]] | None = None,
    *,
    heavy_spatial_transcribe: Callable[[list[dict[str, Any]]], Sequence[str]] | None = None,
    threshold: float | None = 0.38,
    budget_fraction: float | None = None,
    strategy: str = "combined",
    seed: int = 0,
) -> tuple[list[list[dict[str, Any]]], dict[str, float]]:
    """Route uncertain turns either via 4-channel ``heavy_spatial_transcribe`` or WAV-only ``heavy_transcribe``."""
    if (heavy_transcribe is None) == (heavy_spatial_transcribe is None):
        raise ValueError("Provide exactly one of heavy_transcribe (WAV-only mono ASR) or heavy_spatial_transcribe (4-ch SASR)")

    rng = random.Random(seed)
    candidates: list[tuple[float, int, int, int]] = []
    total_dur = 0.0
    for b, meeting in enumerate(fast_meetings):
        for k, row in enumerate(meeting):
            for t_idx, turn in enumerate(row.get("turns", [])):
                u = turn_uncertainty(turn, strategy=strategy, rng=rng)
                turn["uncertainty"] = round(u, 4)
                dur = max(0.0, float(turn["end_sec"]) - float(turn["start_sec"]))
                total_dur += dur
                candidates.append((u, b, k, t_idx))

    if not candidates:
        return fast_meetings, {"routed_turns_share": 0.0, "routed_audio_share": 0.0, "n_routed": 0, "n_total": 0}

    if budget_fraction is not None:
        # Match budget by cumulative audio duration fraction (not just turn count) as recommended by review
        target_dur = total_dur * max(0.0, min(1.0, budget_fraction))
        ranked = sorted(candidates, key=lambda x: x[0], reverse=True)
        chosen: set[tuple[int, int, int]] = set()
        acc_dur = 0.0
        for _, b, k, t_idx in ranked:
            if budget_fraction <= 0.0:
                break
            turn = fast_meetings[b][k]["turns"][t_idx]
            dur = max(0.0, float(turn["end_sec"]) - float(turn["start_sec"]))
            if acc_dur < target_dur or not chosen:
                chosen.add((b, k, t_idx))
                acc_dur += dur
            if acc_dur >= target_dur:
                break
    else:
        tau = 0.38 if threshold is None else threshold
        chosen = {(b, k, t_idx) for u, b, k, t_idx in candidates if u >= tau}

    payloads: list[Any] = []
    coords: list[tuple[int, int, int]] = []
    routed_dur = 0.0
    for _, b, k, t_idx in candidates:
        if (b, k, t_idx) in chosen:
            turn = fast_meetings[b][k]["turns"][t_idx]
            if heavy_spatial_transcribe is not None:
                if "spatial_slice" not in turn:
                    raise RuntimeError("Turn lacks 'spatial_slice'; call transcribe_meetings(..., keep_spatial_slice=True)")
                payloads.append(turn["spatial_slice"])
            else:
                payloads.append(turn["wave_piece"])
            coords.append((b, k, t_idx))
            routed_dur += max(0.0, float(turn["end_sec"]) - float(turn["start_sec"]))

    if payloads:
        fn = heavy_spatial_transcribe if heavy_spatial_transcribe is not None else heavy_transcribe
        assert fn is not None
        upgraded_texts = list(fn(payloads))
        for (b, k, t_idx), new_txt in zip(coords, upgraded_texts):
            fast_meetings[b][k]["turns"][t_idx]["text_fast"] = fast_meetings[b][k]["turns"][t_idx]["text"]
            fast_meetings[b][k]["turns"][t_idx]["text"] = new_txt.strip()
            fast_meetings[b][k]["turns"][t_idx]["routed"] = True

    for meeting in fast_meetings:
        for row in meeting:
            row["text"] = " ".join(t["text"] for t in row.get("turns", []) if t["text"]).strip()

    stats = {
        "strategy": strategy,
        "n_routed": len(coords),
        "n_total": len(candidates),
        "routed_turns_share": round(len(coords) / len(candidates), 4),
        "routed_audio_share": round(routed_dur / max(total_dur, 1e-6), 4),
    }
    return fast_meetings, stats
