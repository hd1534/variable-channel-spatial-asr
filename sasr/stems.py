"""Multi-track per-speaker audio stem exporter for DAW / video editing & review workflows.

Given any 1..4 channel recording and talker activity (from a ``meeting`` diarization checkpoint or ``activity.jsonl``),
exports sample-synchronised PCM-16 WAV tracks ``speaker_00.wav .. speaker_{K-1}.wav`` of identical duration to the
original recording, plus a JSON manifest flagging overlapped / low-confidence regions for editor review or heavy-ASR
re-transcription.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch

import spec
from meeting.model import VoiceEncoder
from sasr.model import SASRModel
from sasr.physics import ACTIVITY_STEP_SEC, HOP, SR
from sasr.scenes import activity_spans


def write_pcm16_wav(path: str | Path, signal: np.ndarray, sample_rate: int = SR) -> None:
    """Write mono float32 ``signal`` in ``[-1, 1]`` to 16-bit PCM WAV using stdlib ``wave``."""
    pcm = np.round(np.clip(signal.astype(np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


@torch.no_grad()
def export_speaker_stems(
    model: SASRModel,
    audio: torch.Tensor,
    mask: torch.Tensor,
    activity: torch.Tensor,
    out_dir: str | Path,
    *,
    voice_encoder: VoiceEncoder | None = None,
    azimuths_deg: list[float] | None = None,
    activity_step_sec: float = ACTIVITY_STEP_SEC,
    review_conf_threshold: float = 0.62,
) -> dict[str, Any]:
    """Export per-speaker separated WAV tracks and an editor/routing manifest to ``out_dir``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sep = model.separate_session(audio, mask, activity, voice_encoder, activity_step_sec=activity_step_sec)
    stems = sep["stems"].detach().cpu().numpy()  # [K, S]
    confs = sep["sep_conf"].detach().cpu().numpy()  # [K, T]
    st = sep["state"].detach().cpu().numpy()  # [K, T]
    S = audio.shape[-1]

    # Preserve relative inter-speaker dynamics while preventing clipping across all exported tracks
    peak = max(float(np.abs(stems).max()) if stems.size else 0.0, float(audio.abs().max().item()), 1e-6)
    scale = min(1.0, float(spec.SAMPLE_RATE_HZ > 0) * 0.95 / peak) if peak > 0.95 else 1.0

    tracks_meta: list[dict[str, Any]] = []
    for k in range(len(stems)):
        az_tag = f"_az{int(round(azimuths_deg[k])):+04d}deg" if azimuths_deg and k < len(azimuths_deg) else ""
        wav_name = f"speaker_{k:02d}{az_tag}.wav"
        write_pcm16_wav(out_path / wav_name, stems[k] * scale, SR)

        spans = activity_spans(activity[k] > 0.5, S, step_sec=activity_step_sec, pad_sec=0.15)
        segments_info = []
        for sa, sb in spans:
            fa, fb = sa // HOP, max(sa // HOP + 1, min(confs.shape[-1], sb // HOP))
            seg_conf = float(confs[k, fa:fb].mean()) if fb > fa else 1.0
            ov_ratio = float((st[k, fa:fb] == 3).mean()) if fb > fa else 0.0
            segments_info.append({
                "start_sec": round(sa / SR, 3),
                "end_sec": round(sb / SR, 3),
                "overlap_share": round(ov_ratio, 4),
                "sep_confidence": round(seg_conf, 4),
                "needs_heavy_asr_or_review": bool(seg_conf < review_conf_threshold or ov_ratio > 0.4),
            })

        tracks_meta.append({
            "talker": k,
            "file": wav_name,
            "azimuth_deg": round(float(azimuths_deg[k]), 1) if azimuths_deg and k < len(azimuths_deg) else None,
            "duration_sec": round(S / SR, 3),
            "active_segments": segments_info,
        })

    manifest = {
        "sample_rate_hz": SR,
        "duration_sec": round(S / SR, 3),
        "active_microphones": int(mask.bool().sum().item()),
        "n_talkers": len(stems),
        "tracks": tracks_meta,
    }
    (out_path / "stems_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
