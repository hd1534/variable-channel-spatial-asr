"""State-decomposed separation and confidence losses with strict padding & reverberant-tail masking.

Fixes incorporated from cross-review:
1. **Batch-padding exclusion**: ``frame_lens`` and ``sample_lens`` exclude right-padded frames/samples from all
   separation denominators (preventing short turns' zero-padding from entering ``true_state == 0`` mute loss).
2. **Early-reflection tail guard**: At speech offset boundaries where ``dry`` becomes silent (``true_state in {0, 2}``)
   but the 50 ms early-reflection ``S_target`` still carries decay energy, ``mute`` loss is suppressed so early
   reflections are not punished as interference.
3. **Supervised ``conf_head`` loss**: Trains ``separator.conf_head`` (`sep_conf_logits`) against actual frame-level
   spectral reconstruction fidelity ``exp(-| |Y_hat|^0.3 - |S_target|^0.3 |)`` so hybrid routing uses a calibrated score.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sasr.config import SasrConfig
from sasr.physics import HOP, stft_10ms

MUTE_FLOOR = 1e-3
TAIL_REL_RATIO = 0.05
"""Relative tail-energy ratio (-26 dB vs row's 90th-percentile active STFT frame RMS) excluded from mute penalty."""
TAIL_ABS_FLOOR = 1e-4
CONF_LOSS_WEIGHT = 0.05


def _valid_frame_mask(n_rows: int, n_frames: int, frame_lens: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    if frame_lens is None:
        return torch.ones((n_rows, n_frames), dtype=torch.float32, device=device)
    idx = torch.arange(n_frames, device=device)[None, :]
    return (idx < frame_lens[:, None]).float()


def _valid_sample_mask(n_rows: int, n_samples: int, sample_lens: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    if sample_lens is None:
        return torch.ones((n_rows, n_samples), dtype=torch.float32, device=device)
    idx = torch.arange(n_samples, device=device)[None, :]
    return (idx < sample_lens[:, None]).float()


def _frame_to_sample_mask(frame_mask: torch.Tensor, n_samples: int, sample_valid: torch.Tensor) -> torch.Tensor:
    idx = (torch.arange(n_samples, device=frame_mask.device) // HOP).clamp(0, max(0, frame_mask.shape[-1] - 1))
    return frame_mask[:, idx].float() * sample_valid


def masked_sisdr_and_snr_loss(pred: torch.Tensor, target: torch.Tensor, sample_mask: torch.Tensor) -> torch.Tensor:
    """Bounded negative (0.5 * SI-SDR + 0.5 * scale-preserving SNR) over valid active samples."""
    w = sample_mask.float()
    active_samples = w.sum(dim=-1)
    p = pred.float() * w
    t = target.float() * w
    t_energy = t.square().sum(dim=-1)
    valid = (active_samples >= HOP * 4) & (t_energy > 1e-6)
    if not bool(valid.any()):
        return pred.sum() * 0.0

    pv, tv = p[valid], t[valid]
    tv_energy = t_energy[valid].clamp_min(1e-8)

    noise_snr = (pv - tv).square().sum(dim=-1) + 1e-8
    snr_db = 10.0 * torch.log10(tv_energy / noise_snr + 1e-8)
    loss_snr = -30.0 * torch.tanh(snr_db / 30.0)

    alpha = (pv * tv).sum(dim=-1, keepdim=True) / tv_energy.unsqueeze(-1)
    proj = alpha * tv
    noise_sisdr = (pv - proj).square().sum(dim=-1) + 1e-8
    sisdr_db = 10.0 * torch.log10(proj.square().sum(dim=-1).clamp_min(1e-8) / noise_sisdr + 1e-8)
    loss_sisdr = -30.0 * torch.tanh(sisdr_db / 30.0)

    return ((0.5 * loss_sisdr + 0.5 * loss_snr).mean() + 15.0) / 15.0


def masked_stft_l1(Y_hat: torch.Tensor, S_target: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
    w = frame_mask.float()[:, None, :]
    denom = (w.sum() * Y_hat.shape[1]).clamp_min(1.0)
    if float(frame_mask.float().sum().item()) < 1.0:
        return Y_hat.real.sum() * 0.0

    mag_p = Y_hat.abs().clamp_min(1e-7)
    mag_t = S_target.abs().clamp_min(1e-7)
    comp_p = mag_p.pow(0.3) * (Y_hat / mag_p)
    comp_t = mag_t.pow(0.3) * (S_target / mag_t)
    l_mag = ((mag_p.pow(0.3) - mag_t.pow(0.3)).abs() * w).sum() / denom
    l_cplx = ((comp_p - comp_t).abs() * w).sum() / denom
    return l_mag + 0.5 * l_cplx


def mute_suppression_loss(
    Y_hat: torch.Tensor,
    wave_hat: torch.Tensor,
    mute_mask: torch.Tensor,
    sample_valid: torch.Tensor,
) -> torch.Tensor:
    if float(mute_mask.float().sum().item()) < 1.0:
        return Y_hat.real.sum() * 0.0
    w = mute_mask.float()[:, None, :]
    log_pen = torch.log1p(Y_hat.abs().square() / (MUTE_FLOOR**2))
    spec_mute = (log_pen * w).sum() / (w.sum() * Y_hat.shape[1]).clamp_min(1.0)

    w_samp = _frame_to_sample_mask(mute_mask.float(), wave_hat.shape[-1], sample_valid)
    wav_mute = (wave_hat.abs() * w_samp).sum() / w_samp.sum().clamp_min(1.0)
    return 0.1 * spec_mute + 2.0 * wav_mute


def confidence_calibration_loss(
    conf_logits: torch.Tensor | None,
    Y_hat: torch.Tensor,
    S_target: torch.Tensor,
    valid_frames: torch.Tensor,
) -> torch.Tensor:
    """Supervise ``conf_head`` logits to predict per-frame spectral fidelity in ``[0, 1]``."""
    if conf_logits is None or float(valid_frames.sum().item()) < 1.0:
        return Y_hat.real.sum() * 0.0
    with torch.no_grad():
        err_f = (Y_hat.abs().clamp_min(1e-7).pow(0.3) - S_target.abs().clamp_min(1e-7).pow(0.3)).abs().mean(dim=1)
        target_conf = torch.exp(-3.0 * err_f).clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(conf_logits.float(), target_conf, reduction="none")
    return (bce * valid_frames).sum() / valid_frames.sum().clamp_min(1.0)


def separation_loss(
    Y_hat: torch.Tensor,
    wave_hat: torch.Tensor,
    target_wave: torch.Tensor,
    true_state: torch.Tensor,
    cfg: SasrConfig,
    *,
    frame_lens: torch.Tensor | None = None,
    sample_lens: torch.Tensor | None = None,
    conf_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute padding-masked overlap, solo, interferer-mute and confidence calibration losses."""
    with torch.autocast(device_type=wave_hat.device.type, enabled=False):
        S_target = stft_10ms(target_wave.float())
        T = min(Y_hat.shape[-1], S_target.shape[-1], true_state.shape[-1])
        Yh, St, st = Y_hat[..., :T], S_target[..., :T], true_state[:, :T]
        cl = conf_logits[:, :T] if conf_logits is not None else None

        f_valid = _valid_frame_mask(Yh.shape[0], T, frame_lens, Yh.device)
        s_valid = _valid_sample_mask(wave_hat.shape[0], wave_hat.shape[-1], sample_lens, wave_hat.device)

        # Scale-invariant early-reflection tail guard: relative (-26 dB) to each row's active STFT RMS
        target_frame_rms = St.abs().square().mean(dim=1).sqrt()  # [R, T]
        row_guards = []
        for r in range(Yh.shape[0]):
            fl_r = max(1, min(T, int(frame_lens[r].item()))) if frame_lens is not None else T
            active_rms = target_frame_rms[r, :fl_r]
            q90 = float(torch.quantile(active_rms, 0.90).item()) if active_rms.numel() > 0 else 0.0
            # If the row never has real target speech (e.g. false-alarm empty turn), keep guard above noise floor
            guard_r = max(TAIL_ABS_FLOOR, TAIL_REL_RATIO * q90) if q90 >= 2.0 * TAIL_ABS_FLOOR else 1.0
            row_guards.append(guard_r)
        tail_guard = torch.tensor(row_guards, device=Yh.device, dtype=torch.float32)[:, None]  # [R, 1]
        truly_silent_target = (target_frame_rms < tail_guard).float()

        ov_frames = (st == 3).float() * f_valid
        solo_frames = ((st == 1).float() + ((st != 3) & (target_frame_rms >= tail_guard)).float()).clamp(0.0, 1.0) * f_valid
        mute_frames = ((st == 2).float() + 0.35 * (st == 0).float()) * truly_silent_target * f_valid

        ov_samples = _frame_to_sample_mask(ov_frames, wave_hat.shape[-1], s_valid)
        solo_samples = _frame_to_sample_mask(solo_frames, wave_hat.shape[-1], s_valid)

        l_ov = masked_stft_l1(Yh, St, ov_frames) + 0.5 * masked_sisdr_and_snr_loss(wave_hat, target_wave, ov_samples)
        l_solo = masked_stft_l1(Yh, St, solo_frames) + 0.25 * masked_sisdr_and_snr_loss(wave_hat, target_wave, solo_samples)
        l_mute = mute_suppression_loss(Yh, wave_hat, mute_frames, s_valid)
        l_conf = confidence_calibration_loss(cl, Yh, St, f_valid)

        total = (
            cfg.sep_overlap_weight * l_ov
            + cfg.sep_solo_weight * l_solo
            + cfg.sep_mute_weight * l_mute
            + CONF_LOSS_WEIGHT * l_conf
        )
        stats = {
            "sep_total": float(total.detach()),
            "sep_overlap": float(l_ov.detach()),
            "sep_solo": float(l_solo.detach()),
            "sep_mute": float(l_mute.detach()),
            "sep_conf_loss": float(l_conf.detach()),
        }
        return total, stats
