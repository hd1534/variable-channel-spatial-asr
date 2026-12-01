"""Guided source separation: who speaks when guides a spatial mixture model, then one beamformer per turn.

After Boeddeker et al. (CHiME-5) without dereverberation: a complex angular central Gaussian mixture per
frequency, whose classes are the talkers plus one always-on noise class, and whose class priors are zero where
the diarizer says a talker is silent.  Nothing is trained.  Talkers do not move, so one model covers the whole
recording; the beamformer's target statistics come from the whole recording and the interference from the
turn and its surroundings.  It needs two microphones.
"""

from __future__ import annotations

from typing import Sequence

import torch

import spec

N_FFT, HOP = 1024, 256
ITERATIONS = 20
DILATE_SEC = 0.125
CONTEXT_SEC = 2.0
"""A turn's interference is measured this far around it."""
LOADING = 1e-3


def _stft(audio: torch.Tensor) -> torch.Tensor:
    return torch.stft(audio, N_FFT, HOP, window=torch.hann_window(N_FFT, device=audio.device), return_complex=True)


def masks(X: torch.Tensor, active: torch.Tensor, iterations: int = ITERATIONS) -> torch.Tensor:
    """Posterior ``[K + 1, F, T]`` of ``X [M, F, T]`` with class priors ``active [K, T]``; the last class is noise."""
    M, F, T = X.shape
    z = (X / X.abs().square().sum(0, keepdim=True).sqrt().clamp_min(1e-10)).permute(1, 2, 0)  # [F, T, M]
    prior = torch.cat([active.to(z.real.dtype), torch.ones(1, T, device=X.device)])  # [K + 1, T]
    gamma = (prior / prior.sum(0, keepdim=True))[None].expand(F, -1, -1).clone()  # [F, K + 1, T]
    eye = torch.eye(M, dtype=z.dtype, device=z.device)
    q = torch.ones_like(gamma)
    for _ in range(iterations):
        w = (gamma / q).to(z.dtype)
        B = M * torch.einsum("fkt,fta,ftb->fkab", w, z, z.conj()) / gamma.sum(-1).clamp_min(1e-6)[..., None, None]
        B = B / B.diagonal(dim1=-2, dim2=-1).real.sum(-1).clamp_min(1e-10)[..., None, None] * M
        B = B + 1e-3 * eye
        q = torch.einsum("fta,fkab,ftb->fkt", z.conj(), torch.linalg.inv(B), z).real.clamp_min(1e-8)
        logp = -torch.linalg.slogdet(B)[1][..., None] - M * q.log()
        logp = logp + prior.clamp_min(1e-30).log()[None]
        gamma = logp.softmax(1) * (prior[None] > 0)
    return gamma.permute(1, 0, 2)


def mvdr(X: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, reference: int) -> torch.Tensor:
    """Beamformer ``[F, T]`` for spatial covariances ``[F, M, M]`` (Souden's form)."""
    M = X.shape[0]
    load = noise.diagonal(dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-12)[:, None, None]
    ratio = torch.linalg.solve(noise + LOADING * load * torch.eye(M, dtype=X.dtype, device=X.device), target)
    weight = ratio[..., reference] / ratio.diagonal(dim1=-2, dim2=-1).sum(-1).real.clamp_min(1e-12)[:, None]
    return torch.einsum("fm,mft->ft", weight.conj(), X)


def covariance(X: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ft,aft,bft->fab", weight.to(X.dtype), X, X.conj()) / weight.sum(-1).clamp_min(1e-6)[:, None, None]


def frame_activity(active: torch.Tensor, n_frames: int) -> torch.Tensor:
    """``[K, windows]`` of 0.25 s -> ``[K, frames]``, a little wider so that onsets are kept.

    >>> frame_activity(torch.tensor([[False, True, False]]), 48).sum().item() >= 16
    True
    """
    pad = DILATE_SEC
    t = torch.arange(n_frames, device=active.device) * HOP / spec.SAMPLE_RATE_HZ
    at = lambda s: active[:, (s / spec.DELTA_T_SEC).floor().long().clamp(0, active.shape[1] - 1)]  # noqa: E731
    return at(t) | at(t - pad) | at(t + pad)


@torch.no_grad()
def separate(audio: torch.Tensor, active: torch.Tensor, turns: Sequence[tuple[int, float, float]], reference: int = 0) -> list[torch.Tensor]:
    """One waveform per ``(talker, start_sec, end_sec)`` from ``audio [M, S]`` (the given microphones only)."""
    if audio.shape[0] < 2:
        raise ValueError("separation needs at least two microphones")
    X = _stft(audio.float())
    gamma = masks(X, frame_activity(active, X.shape[-1]))
    everything = gamma.sum(0)
    target = {k: covariance(X, gamma[k]) for k in {k for k, _, _ in turns}}
    out = []
    for k, start, end in turns:
        a, b = int((start - CONTEXT_SEC) * spec.SAMPLE_RATE_HZ / HOP), int((end + CONTEXT_SEC) * spec.SAMPLE_RATE_HZ / HOP) + 1
        a, b = max(0, a), min(X.shape[-1], b)
        noise = covariance(X[..., a:b], (everything - gamma[k])[..., a:b])
        y = torch.istft(mvdr(X, target[k], noise, reference), N_FFT, HOP, window=torch.hann_window(N_FFT, device=X.device),
                        length=audio.shape[-1])
        out.append(y[int(start * spec.SAMPLE_RATE_HZ) : int(end * spec.SAMPLE_RATE_HZ)])
    return out
