"""Track C4: what the other microphones say about where each talker is, for the transcriber.

* The transcriber hears one microphone, chosen per recording by its quality (:func:`choose_reference`).
* Every pair of active microphones becomes a token at each 0.125 s, through the pair encoder of a trained ``meeting``
  run (frozen): phase-transform delays, phase and level differences per mel band, and the pair's offset.  The
  microphones' own levels hold the voice, so they are always replaced by the vector the run learned for hidden levels.
* Each talker gets the same kind of token as if it spoke alone (:func:`talker_signatures`): the spatial covariance of
  every 0.125 s is the activity-weighted sum of the talkers' covariances plus noise, so the talkers' own covariances
  come out of a least-squares fit, also for a talker who never speaks alone, as long as no two talkers (or a talker and
  the noise) always speak at the same times.
* Faults put into one microphone at evaluation (:func:`fault`) show what choosing the reference by quality buys.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

import spec
from meeting.config import FRAMES_PER_TOKEN, HOP, N_FFT, SAMPLES_PER_TOKEN
from meeting.model import LAG_STEP, MAX_LAG, MIN_HZ, N_LAGS, PAIRS, RAW_KINDS, RAW_SIZE, mel_bank, pair_delays, pair_offsets, pair_raw

SR = spec.SAMPLE_RATE_HZ
N_PAIR_TOKENS = len(PAIRS) + 1
CLIP_LEVEL, CLIP_SHARE = 0.99, 1e-3
MIN_TOKENS = 4
"""A talker's covariance is solved only if it speaks, is silent, and differs from every other talker in this many tokens."""


def choose_reference(audio: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The active microphone whose speech stands highest above its noise, ``[B, C, S]`` -> ``[B]``.

    Per 0.125 s, the level in dB; the score is the 80th minus the 20th percentile.  A clipped microphone is passed over
    unless all are; ties go to the lowest index.

    >>> g = torch.Generator().manual_seed(0)
    >>> speech = torch.randn(1, 1, 32000, generator=g) * (torch.arange(32000) % 8000 < 4000)
    >>> a = speech.repeat(1, 3, 1) * 0.1
    >>> a[0, 0] += torch.randn(32000, generator=g) * 0.1  # noisy
    >>> a[0, 1] *= 30  # clipped below
    >>> choose_reference(a.clamp(-1, 1), torch.tensor([[True, True, True]])).tolist(), choose_reference(a, torch.tensor([[True, False, False]])).tolist()
    ([2], [0])
    """
    B, C, S = audio.shape
    tokens = max(1, S // SAMPLES_PER_TOKEN)
    x = audio.float()[..., : tokens * SAMPLES_PER_TOKEN].reshape(B, C, tokens, -1)
    level = 10 * (x.square().mean(-1) + 1e-10).log10()
    score = level.quantile(0.8, dim=-1) - level.quantile(0.2, dim=-1)
    mask = mask.bool()
    clipped = (audio.abs() >= CLIP_LEVEL).float().mean(-1) > CLIP_SHARE
    all_clipped = (clipped | ~mask).all(1, keepdim=True)
    usable = mask & (~clipped | all_clipped)
    return score.masked_fill(~usable, -math.inf).argmax(1)


def fault(audio: torch.Tensor, channel: int, kind: str, seed: int = 0) -> torch.Tensor:
    """One microphone made bad, ``[C, S]``: ``noise`` adds white noise as strong as its signal, ``clip`` drives it ten times into ±1.

    >>> a = torch.full((2, 4), 0.2)
    >>> fault(a, 0, "clip")[0].tolist(), bool((fault(a, 1, "noise")[0] == a[0]).all())
    ([1.0, 1.0, 1.0, 1.0], True)
    """
    out = audio.clone()
    x = out[channel]
    if kind == "noise":
        g = torch.Generator(device="cpu").manual_seed(seed)
        out[channel] = x + torch.randn(x.shape, generator=g).to(x) * x.float().square().mean().sqrt().to(x.dtype)
    elif kind == "clip":
        out[channel] = (x * 10).clamp(-1, 1)
    else:
        raise ValueError(f"unknown fault {kind!r}")
    return out


def _stft(audio: torch.Tensor) -> torch.Tensor:
    """``[C, S]`` -> ``[C, F, tokens, FRAMES_PER_TOKEN]`` as :func:`meeting.model.pair_delays` frames it."""
    tokens = audio.shape[-1] // SAMPLES_PER_TOKEN
    x = F.pad(audio.float()[..., : tokens * SAMPLES_PER_TOKEN], (N_FFT // 2, N_FFT // 2))
    X = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT, device=audio.device), center=False, return_complex=True)
    return X[..., : tokens * FRAMES_PER_TOKEN].reshape(audio.shape[0], X.shape[1], tokens, FRAMES_PER_TOKEN)


def solvable(activity: torch.Tensor) -> torch.Tensor:
    """``[K, T]`` -> ``[K]``: whose covariance the fit can tell apart.

    >>> a = torch.zeros(3, 30, dtype=torch.bool); a[0, :20] = a[1, 10:] = a[2, :20] = True
    >>> solvable(a).tolist()
    [False, True, False]
    """
    a = activity.bool()
    ok = (a.sum(1) >= MIN_TOKENS) & ((~a).sum(1) >= MIN_TOKENS)
    differs = (a[:, None] ^ a[None]).sum(-1) >= MIN_TOKENS
    differs.fill_diagonal_(True)
    return ok & differs.all(1)


def talker_covariances(audio: torch.Tensor, activity: torch.Tensor, ridge: float = 1e-3) -> torch.Tensor:
    """Each talker's spatial covariance ``[K, F, C, C]`` from ``audio [C, S]`` and who speaks ``activity [K, T]`` (0.125 s)."""
    X = _stft(audio)  # [C, F, T, frames]
    C, Fq, T, _ = X.shape
    R = torch.einsum("aftn,bftn->tfab", X, X.conj()) / X.shape[-1]  # [T, F, C, C]
    a = activity.float()[:, :T]
    a = F.pad(a, (0, T - a.shape[1]))
    A = torch.cat([a.T, torch.ones(T, 1, device=a.device)], dim=1)  # the last column is the noise, always on
    G = A.T @ A
    G = G + ridge * G.diagonal().mean() * torch.eye(len(G), device=G.device)
    out = torch.linalg.solve(G.to(R.dtype), A.T.to(R.dtype) @ R.reshape(T, -1))
    return out[:-1].reshape(-1, Fq, C, C)


def signature_features(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Covariances ``[K, F, 4, 4]`` -> what :func:`pair_delays` and :func:`pair_raw` would give for a talker alone:
    ``gcc [12, K, N_LAGS]`` and ``raw [12, K, sum(RAW_SIZE)]`` (levels zero; they are always hidden)."""
    K, Fq = cov.shape[:2]
    device = cov.device
    power = cov.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-10)  # [K, F, C]
    freqs = torch.arange(Fq, device=device, dtype=torch.float32) / N_FFT
    band = ((freqs * SR >= MIN_HZ) & (freqs * SR < SR / 2)).float()
    lags = torch.arange(N_LAGS, device=device, dtype=torch.float32) * LAG_STEP - MAX_LAG
    steer = torch.polar(torch.ones(N_LAGS, Fq, device=device), 2 * math.pi * lags[:, None] * freqs[None])
    bank = mel_bank(device)
    weight = bank / bank.sum(1, keepdim=True).clamp_min(1e-6)
    level = 10 * (power.transpose(1, 2) @ weight.T + 1e-10).log10()  # [K, C, mels]
    gcc, raw = [], []
    for i, j in PAIRS:
        coherence = cov[..., i, j] / (power[..., i] * power[..., j]).sqrt()
        coherence = coherence / coherence.abs().clamp_min(1.0)  # at most one, as an average of unit cross-spectra is
        gcc.append(torch.einsum("kf,lf->kl", coherence * band, steer).real / band.sum())
        cross = coherence @ weight.T.to(coherence.dtype)  # [K, mels]
        diff = (level[:, i] - level[:, j]).clamp(-40, 40) / 10.0
        raw.append(torch.cat([cross.real, cross.imag, diff, torch.zeros_like(diff)], dim=-1))
    return torch.stack(gcc), torch.stack(raw)


class PairEncoder(nn.Module):
    """The pair tokens of a trained ``meeting`` model, frozen: ``[B, T, 13, d_pair]`` (the always-valid summary first)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.pair_in, self.raw_in, self.raw_hidden = model.pair_in, model.raw_in, model.raw_hidden
        self.pair_cls, self.pair_layers = model.pair_cls, model.pair_layers
        self.d_pair = int(model.pair_cls.shape[0])
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "PairEncoder":  # never: dropout would make the frozen tokens noisy
        return super().train(False)

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu") -> "PairEncoder":
        from meeting.config import MeetingConfig
        from meeting.model import MeetingModel

        weights = torch.load(path, map_location="cpu", weights_only=False)
        model = MeetingModel(MeetingConfig(**weights["config"]))
        model.load_state_dict(weights["model"])
        return cls(model).to(device)

    def forward(self, gcc: torch.Tensor, raw: torch.Tensor, mic_xy: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``gcc [B, 12, T, L]``, ``raw [B, 12, T, R]`` -> tokens ``[B, T, 13, d_pair]`` and which may be read ``[B, 13]``."""
        B, P, T, _ = gcc.shape
        active = torch.stack([mask[:, i] & mask[:, j] for i, j in PAIRS], dim=1).bool()
        dtype = self.pair_cls.dtype
        offset = pair_offsets(mic_xy.float())[:, :, None].expand(B, P, T, 2)
        x = self.pair_in(torch.cat([gcc.float() * 10.0, offset], dim=-1).to(dtype))
        for kind, part in zip(RAW_KINDS, raw.split(list(RAW_SIZE.values()), dim=-1)):
            if kind not in self.raw_in:
                continue
            x = x + (self.raw_hidden[kind].to(dtype) if kind == "level" else self.raw_in[kind](part.to(dtype)))
        x = torch.cat([self.pair_cls.expand(B, 1, T, -1), x], dim=1).permute(0, 2, 1, 3).reshape(B * T, P + 1, -1)
        keep = torch.cat([active.new_ones(B, 1), active], dim=1)
        for layer in self.pair_layers:
            x = layer(x, keep=keep[:, None].expand(B, T, P + 1).reshape(B * T, P + 1))
        return x.reshape(B, T, P + 1, -1), keep


def on_tokens(x: torch.Tensor, n_tokens: int, step_sec: float = SAMPLES_PER_TOKEN / SR) -> torch.Tensor:
    """``[B, T, ...]`` every ``step_sec`` -> ``[B, n_tokens, ...]`` at the transcriber's 13 tokens a second (the step at each token's centre)."""
    centre = (torch.arange(n_tokens, device=x.device) + 0.5) / 13
    return x[:, (centre / step_sec).long().clamp(max=x.shape[1] - 1)]


@torch.no_grad()
def spatial_inputs(pairs: PairEncoder, audio: torch.Tensor, mic_xy: torch.Tensor, mask: torch.Tensor, told: list[torch.Tensor],
                   n_tokens: int) -> dict[str, torch.Tensor]:
    """What :class:`trackc2.model.SpaceMix` reads.

    ``audio [B, 4, S]``, ``mic_xy [B, 4, 2]``, ``mask [B, 4]``, and per recording who speaks ``[K_b, T]`` every 0.125 s,
    in the order of the rows.  Returns ``pairs [B, n_tokens, 13, d]``, ``keep [B, 13]``, ``signature [rows, 13, d]`` and
    ``solved [rows]``.
    """
    mask = mask.bool()
    audio = audio * mask[..., None].to(audio.dtype)
    tokens, keep = pairs(pair_delays(audio), pair_raw(audio), mic_xy, mask)
    signature, solved = [], []
    for b, activity in enumerate(told):
        if len(activity) == 0:
            continue
        gcc, raw = signature_features(talker_covariances(audio[b], activity))
        s, _ = pairs(gcc[None], raw[None], mic_xy[b : b + 1], mask[b : b + 1])
        signature.append(s[0])
        solved.append(solvable(activity))
    return {"pairs": on_tokens(tokens, n_tokens), "keep": keep, "signature": torch.cat(signature), "solved": torch.cat(solved)}


__all__ = ["N_PAIR_TOKENS", "PairEncoder", "choose_reference", "fault", "on_tokens", "signature_features", "solvable",
           "spatial_inputs", "talker_covariances"]
