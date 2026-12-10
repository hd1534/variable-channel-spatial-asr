"""Variable-channel (M=1..4) closed-form spatial statistics on a 10 ms STFT grid.

Fixes & guarantees following cross-review:
1. **Zero time-drift alignment**: Maps every 10 ms STFT frame ``t`` to its exact activity token via sample coordinates
   ``(t * HOP) // round(step_sec * SR)`` instead of integer ``round(12.5) = 12`` frame chunking (eliminating the 2.4 s
   drift over 60 s meetings).
2. **Collinearity & solo-weighted least squares**: Weights solo frames 3x and silence frames 2x over overlapped frames,
   checks pre-ridge condition number / effective independent frames (catching ``A_1 + A_2 == 1`` collinearity with the
   noise intercept), and falls back cleanly to ``X_ref`` whenever spatial attribution is ill-conditioned.
"""

from __future__ import annotations

import torch

import spec
from trackc2.space import MIN_TOKENS, solvable

SR = spec.SAMPLE_RATE_HZ
N_FFT = 512
HOP = 160
"""10 ms hop at 16 kHz."""
N_FREQ = N_FFT // 2 + 1
ACTIVITY_STEP_SEC = 0.125
MVDR_LOADING = 1e-3
RIDGE = 1e-3
MAX_COND = 250.0
"""Maximum condition number of the unregularised design Gram matrix before declaring spatial attribution ambiguous."""


def stft_10ms(wave: torch.Tensor) -> torch.Tensor:
    """``[..., S]`` -> ``[..., F=257, T]`` complex64 STFT with exact COLA reconstruction."""
    lead = wave.shape[:-1]
    S = wave.shape[-1]
    with torch.autocast(device_type=wave.device.type, enabled=False):
        w = torch.hann_window(N_FFT, device=wave.device, dtype=torch.float32)
        X = torch.stft(wave.float().reshape(-1, S), N_FFT, HOP, N_FFT, window=w, center=True, return_complex=True)
    return X.reshape(*lead, N_FREQ, X.shape[-1])


def istft_10ms(X: torch.Tensor, length: int) -> torch.Tensor:
    """``[..., F=257, T]`` -> ``[..., length]`` float32 waveform."""
    lead = X.shape[:-2]
    T = X.shape[-1]
    with torch.autocast(device_type=X.device.type, enabled=False):
        w = torch.hann_window(N_FFT, device=X.device, dtype=torch.float32)
        y = torch.istft(X.to(torch.complex64).reshape(-1, N_FREQ, T), N_FFT, HOP, N_FFT, window=w, center=True, length=length)
    return y.reshape(*lead, length)


def activity_on_frames(activity: torch.Tensor, n_frames: int, step_sec: float = ACTIVITY_STEP_SEC) -> torch.Tensor:
    """Map ``[..., Ta]`` activity tokens onto 10 ms STFT frames ``[..., n_frames]`` using exact sample centres."""
    step_samples = max(1, int(round(step_sec * SR)))
    idx = ((torch.arange(n_frames, device=activity.device, dtype=torch.long) * HOP) // step_samples).clamp(
        0, max(0, activity.shape[-1] - 1)
    )
    return activity[..., idx]


def _psd_project(cov: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Project Hermitian matrices ``[..., M, M]`` onto the positive semi-definite cone."""
    herm = 0.5 * (cov + cov.conj().transpose(-1, -2))
    vals, vecs = torch.linalg.eigh(herm)
    vals = vals.clamp_min(eps).to(vecs.dtype)
    return (vecs * vals.unsqueeze(-2)) @ vecs.conj().transpose(-1, -2)


def _directional_coherence(z: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """Normalized spatial match ``[F, T]`` in ``[0, 1]`` between unit vectors ``z [M, F, T]`` and ``cov [F, M, M]``."""
    tr = cov.diagonal(dim1=-2, dim2=-1).real.sum(-1).clamp_min(1e-9)  # [F]
    quad = torch.einsum("mft,fmn,nft->ft", z.conj(), cov, z).real
    return (quad / tr[:, None]).clamp(0.0, 1.0)


def session_spatial_maps(
    audio: torch.Tensor,
    mask: torch.Tensor,
    ref_mic: int,
    activity: torch.Tensor,
    activity_step_sec: float = ACTIVITY_STEP_SEC,
) -> dict[str, torch.Tensor]:
    """Compute fixed-channel spatial maps for all ``K`` talkers of one meeting directly on the 10 ms frame grid."""
    with torch.autocast(device_type=audio.device.type, enabled=False):
        mask = mask.bool()
        active_idx = mask.nonzero().flatten()
        M = int(active_idx.numel())
        K = int(activity.shape[0])
        X_all = stft_10ms(audio[active_idx].float())  # [M, F, T]
        _, Fq, T = X_all.shape
        ref_local = int((active_idx == int(ref_mic)).nonzero().flatten()[0].item()) if M > 0 else 0
        X_ref_single = X_all[ref_local]

        if K == 0:
            empty_c = X_ref_single.new_zeros((0, Fq, T))
            empty_r = audio.new_zeros((0, Fq, T), dtype=torch.float32)
            return {"X_ref": empty_c, "Y_mvdr": empty_c, "C_target": empty_r, "C_interf": empty_r,
                    "has_space": torch.zeros(0, dtype=torch.bool, device=audio.device)}

        X_ref = X_ref_single.unsqueeze(0).expand(K, -1, -1).clone()
        if M < 2 or int(activity.shape[1]) < MIN_TOKENS * 2:
            zeros = audio.new_zeros((K, Fq, T), dtype=torch.float32)
            return {
                "X_ref": X_ref,
                "Y_mvdr": X_ref.clone(),
                "C_target": zeros,
                "C_interf": zeros,
                "has_space": torch.zeros(K, dtype=torch.bool, device=audio.device),
            }

        # Map exact sample-aligned activity onto every 10 ms STFT frame [K, T]
        act_f = activity_on_frames((activity > 0.5).float(), T, step_sec=activity_step_sec)  # [K, T]
        min_frames = max(MIN_TOKENS * 10, 20)
        active_frames_k = act_f.sum(dim=-1)  # [K]
        cand_k = active_frames_k >= min_frames
        cand_idx = cand_k.nonzero().flatten()
        if int(cand_idx.numel()) == 0:
            zeros = audio.new_zeros((K, Fq, T), dtype=torch.float32)
            return {
                "X_ref": X_ref,
                "Y_mvdr": X_ref.clone(),
                "C_target": zeros,
                "C_interf": zeros,
                "has_space": torch.zeros(K, dtype=torch.bool, device=audio.device),
            }

        # Evaluate pairwise solvability strictly among active candidate rows so dropped/zero rows never disqualify active ones
        pair_solvable_sub = solvable((activity > 0.5)[cand_idx])
        valid_k = torch.zeros(K, dtype=torch.bool, device=audio.device)
        valid_k[cand_idx] = pair_solvable_sub
        act_idx = valid_k.nonzero().flatten()
        if int(act_idx.numel()) == 0:
            zeros = audio.new_zeros((K, Fq, T), dtype=torch.float32)
            return {
                "X_ref": X_ref,
                "Y_mvdr": X_ref.clone(),
                "C_target": zeros,
                "C_interf": zeros,
                "has_space": torch.zeros(K, dtype=torch.bool, device=audio.device),
            }

        # Build LS design matrix strictly over active talkers (valid_k) so an all-zero or tiny activity row never makes G_raw singular
        act_sub = act_f[act_idx]  # [K_act, T]
        n_active_talkers = act_sub.sum(dim=0)  # [T]
        is_solo_f = n_active_talkers == 1.0
        is_sil_f = n_active_talkers == 0.0

        # Solo-weighted LS: solo frames give uncontaminated spatial rank-1 observations (3x), silence anchors noise (2x)
        frame_w = torch.where(is_solo_f, 3.0, torch.where(is_sil_f, 2.0, 1.0))  # [T]

        # If virtually no true silence frames exist (e.g. A_1 + A_2 == 1 everywhere), drop the collinear noise intercept
        has_silence = int(is_sil_f.sum().item()) >= min_frames
        A = (
            torch.cat([act_sub.T, torch.ones(T, 1, device=audio.device)], dim=1)
            if has_silence
            else act_sub.T
        )  # [T, P] where P = K_act + 1 or K_act
        Aw = A * frame_w[:, None]
        G_raw = A.T @ Aw  # [P, P]

        # Check per-talker identifiability: either enough solo frames OR well-conditioned active Gram matrix
        solo_counts = (act_f * is_solo_f.float()[None, :]).sum(dim=-1)  # [K]
        eigs = torch.linalg.eigvalsh(0.5 * (G_raw + G_raw.T))
        well_cond = bool((eigs.min() > 1e-3) and (eigs.max() / eigs.min().clamp_min(1e-8) < MAX_COND))
        can_solve = valid_k & ((solo_counts >= min_frames) | well_cond)

        # Direct weighted cross-accumulation without materialising [T, F, M, M]: Aw^T R -> [P, F, M, M]
        Xw = X_all.unsqueeze(0) * Aw.T[:, None, None, :].to(X_all.dtype)  # [P, M, F, T]
        rhs = torch.einsum("pmft,nft->pfmn", Xw, X_all.conj())  # [P, F, M, M]

        diag_mean = G_raw.diagonal().mean().clamp_min(1e-4)
        G = G_raw + RIDGE * diag_mean * torch.eye(G_raw.shape[0], device=audio.device)
        solved_covs = torch.linalg.solve(G.to(rhs.dtype), rhs.reshape(G.shape[0], -1)).reshape(G.shape[0], Fq, M, M)
        solved_covs = _psd_project(solved_covs)

        K_act = int(act_idx.numel())
        cov_talkers = X_all.new_zeros((K, Fq, M, M))
        cov_talkers[act_idx] = solved_covs[:K_act]
        if has_silence:
            cov_noise = solved_covs[K_act]
        else:
            cov_noise = 0.05 * solved_covs[:K_act].mean(dim=0)
        cov_sum = solved_covs[:K_act].sum(dim=0) + cov_noise

        z = X_all / X_all.abs().square().sum(dim=0, keepdim=True).sqrt().clamp_min(1e-8)
        eye = torch.eye(M, dtype=X_all.dtype, device=audio.device)
        # ±150 ms (15 frames at 10 ms hop) dilation kernel to guard against diarizer boundary jitter leaking target into interf_k
        collar = 15

        Y_list, Ct_list, Ci_list = [], [], []
        for k in range(K):
            if not bool(can_solve[k]):
                Y_list.append(X_ref_single)
                Ct_list.append(audio.new_zeros((Fq, T), dtype=torch.float32))
                Ci_list.append(audio.new_zeros((Fq, T), dtype=torch.float32))
                continue

            # 1) Target covariance: do NOT subtract cov_noise (missed target speech lands in silence frames and would self-cancel!)
            if float(solo_counts[k].item()) >= min_frames:
                solo_mask_k = (act_f[k] * is_solo_f.float()).to(X_all.dtype)
                solo_cov_k = torch.einsum("t,mft,nft->fmn", solo_mask_k, X_all, X_all.conj()) / solo_counts[k].clamp_min(1.0)
                solo_clean_k = _psd_project(solo_cov_k)
                target_k = _psd_project(0.75 * solo_clean_k + 0.25 * cov_talkers[k])
            else:
                target_k = cov_talkers[k]

            # 2) Interference+noise covariance: measure directly from collar-guarded target-inactive frames when available
            dilated_k = torch.nn.functional.max_pool1d(
                act_f[k].view(1, 1, T), kernel_size=2 * collar + 1, stride=1, padding=collar
            ).view(T)
            safe_off_k = (dilated_k < 0.5).float()
            off_count = float(safe_off_k.sum().item())
            ls_interf_k = (cov_sum - cov_talkers[k]) + 0.25 * cov_noise
            if off_count >= min_frames:
                emp_interf_k = torch.einsum(
                    "t,mft,nft->fmn", safe_off_k.to(X_all.dtype), X_all, X_all.conj()
                ) / off_count
                interf_k = _psd_project(0.75 * emp_interf_k + 0.25 * ls_interf_k)
            else:
                interf_k = _psd_project(ls_interf_k)

            load = interf_k.diagonal(dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-10)[:, None, None]
            ratio = torch.linalg.solve(interf_k + MVDR_LOADING * load * eye, target_k)
            tr_ratio = ratio.diagonal(dim1=-2, dim2=-1).sum(-1).real.clamp_min(1e-10)[:, None]
            w = ratio[..., ref_local] / tr_ratio
            y_k = torch.einsum("fm,mft->ft", w.conj(), X_all)
            Y_list.append(y_k)
            Ct_list.append(_directional_coherence(z, target_k))
            Ci_list.append(_directional_coherence(z, interf_k))

        return {
            "X_ref": X_ref,
            "Y_mvdr": torch.stack(Y_list, dim=0),
            "C_target": torch.stack(Ct_list, dim=0),
            "C_interf": torch.stack(Ci_list, dim=0),
            "has_space": can_solve,
        }
