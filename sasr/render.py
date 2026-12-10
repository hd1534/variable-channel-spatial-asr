"""Render multi-channel mixtures alongside exact per-talker early-reflection reference targets.

During synthetic training we possess each talker's dry speech ``dry[b, q]`` and room impulse response
``rir[b, q, copy, mic, tap]``.  Convolving ``dry[b, q]`` with only the direct path + early reflections
(up to ``early_ms`` after each talker's direct-path arrival peak at the chosen reference microphone)
and applying the exact session & channel scale factors of :mod:`training.render` yields sample-aligned,
dereverberated target waveforms ``target_early[b, q, S]`` for overlap separation supervision.
"""

from __future__ import annotations

from typing import Any

import torch

import spec
from simulate import PEAK_CEILING
from trackc2.space import choose_reference
from training.render import CHUNK_SESSIONS, diffuse_noise

SR = spec.SAMPLE_RATE_HZ


def mask_early_rir(rir: torch.Tensor, early_ms: float) -> torch.Tensor:
    """Keep direct arrival + ``early_ms`` of early reflections after the direct peak, with a 5 ms cosine tail.

    ``rir`` has shape ``[..., L]``.  Measuring from each impulse response's peak avoids truncating distant talkers.
    """
    if early_ms <= 0:
        return rir
    L = rir.shape[-1]
    early_taps = max(1, int(round(early_ms * 1e-3 * SR)))
    fade_taps = min(early_taps, max(1, int(round(0.005 * SR))))
    peak = rir.abs().argmax(dim=-1, keepdim=True)  # [..., 1]
    idx = torch.arange(L, device=rir.device).view(*([1] * (rir.ndim - 1)), L)
    end = peak + early_taps
    fade_start = end - fade_taps
    weight = ((end - idx).float() / float(fade_taps)).clamp(0.0, 1.0)
    weight = 0.5 * (1.0 - torch.cos(torch.pi * weight))
    weight = torch.where(idx <= fade_start, torch.ones_like(weight), weight)
    weight = torch.where(idx >= end, torch.zeros_like(weight), weight)
    return rir * weight.to(rir.dtype)


def _render_chunk(
    batch: dict[str, Any],
    lo: int,
    hi: int,
    early_ms: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dry = batch["dry"][lo:hi].float()  # [b, K_all, S]
    variant = batch["variant"][lo:hi]
    rir = batch["rir"][lo:hi].float()  # [b, K_all, V, M, L]
    mask = batch["mask"][lo:hi].bool()
    b, n_rows, S = dry.shape
    V, M, L = rir.shape[2], rir.shape[3], rir.shape[4]

    ids = torch.arange(V, device=dry.device)
    sources = dry[:, :, None, :] * (variant[:, :, None, :] == ids[None, None, :, None]).to(dry.dtype)  # [b, K_all, V, S]
    flat_src = sources.reshape(b, n_rows * V, S)
    flat_rir = rir.reshape(b, n_rows * V, M, L)
    fft_size = 1 << (S + L - 2).bit_length()

    src_f = torch.fft.rfft(flat_src, fft_size)
    rir_f = torch.fft.rfft(flat_rir, fft_size)
    wet = torch.fft.irfft(torch.einsum("bsf,bsmf->bmf", src_f, rir_f), fft_size)[..., :S]  # [b, M, S]

    snr = batch["snr_db"][lo:hi].float()
    noisy = torch.isfinite(snr)
    if bool(noisy.any()):
        noise = diffuse_noise(batch["mic_xy"][lo:hi], S, batch["noise_seed"][lo:hi])
        speech_power = wet.pow(2).mean(dim=(1, 2))
        noise_power = noise.pow(2).mean(dim=(1, 2)).clamp_min(1e-20)
        n_scale = torch.where(noisy, (speech_power / noise_power / 10 ** (snr / 10)).sqrt(), torch.zeros_like(snr))
        wet = wet + noise * torch.nan_to_num(n_scale)[:, None, None]

    level = wet.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
    gain = (batch["target_rms"][lo:hi].float() / level)[:, None] * batch["channel_gain"][lo:hi].float()  # [b, M]
    wet = wet * gain[:, :, None]
    peak = wet.abs().amax(dim=(1, 2))
    anti_clip = torch.where(peak > PEAK_CEILING, PEAK_CEILING / peak, torch.ones_like(peak))
    total_gain = gain * anti_clip[:, None]  # [b, M]
    wet = wet * anti_clip[:, None, None]
    audio = (torch.round(wet.clamp(-1.0, 1.0) * 32767.0) / 32768.0) * mask[:, :, None].to(wet.dtype)

    # Choose reference microphone on the rendered active channels, then render clean early-RIR targets at ref
    ref = choose_reference(audio, mask)  # [b]
    b_idx = torch.arange(b, device=dry.device)
    # Exclude optional point-source noise row if present (rows beyond MAX_TALKERS)
    n_talkers = min(n_rows, int(batch["activity"].shape[1])) if "activity" in batch else n_rows
    rir_ref = rir[b_idx, :n_talkers, :, ref, :]  # [b, n_talkers, V, L]
    rir_early = mask_early_rir(rir_ref, early_ms).reshape(b, n_talkers * V, L)
    src_talkers = src_f[:, : n_talkers * V, :]
    rir_early_f = torch.fft.rfft(rir_early, fft_size)
    # Sum over displaced variants V -> [b, n_talkers, S]
    per_var = torch.fft.irfft(src_talkers * rir_early_f, fft_size)[..., :S].reshape(b, n_talkers, V, S).sum(dim=2)
    ref_gain = total_gain[b_idx, ref][:, None, None]
    targets = (per_var * ref_gain).clamp(-1.0, 1.0)
    return audio, targets, ref


@torch.no_grad()
def render_with_targets(batch: dict[str, Any], early_ms: float = 50.0) -> dict[str, Any]:
    """Render ``audio [B, 4, S]``, ``target_audio [B, K, S]`` and ``ref_mic [B]`` on device."""
    with torch.autocast(device_type=batch["dry"].device.type, enabled=False):
        B = batch["dry"].shape[0]
        audios, targets, refs = [], [], []
        for lo in range(0, B, CHUNK_SESSIONS):
            a, t, r = _render_chunk(batch, lo, min(B, lo + CHUNK_SESSIONS), early_ms)
            audios.append(a)
            targets.append(t)
            refs.append(r)
    return {
        **batch,
        "audio": torch.cat(audios, dim=0),
        "target_audio": torch.cat(targets, dim=0),
        "ref_mic": torch.cat(refs, dim=0),
    }
