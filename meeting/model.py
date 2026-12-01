"""Position tokens, voice tokens and talker queries.

Position stream
    The phase transform of every active microphone pair (PHAT cross-spectrum,
    averaged over a token of 0.125 s, read out on a grid of delays) with the
    pair's offset.  Two more inputs: the direction map a formula reads off those
    delays (steered response power on azimuths, summed over the pairs), and raw
    microphone features per mel band (phase difference, level difference, level).
    Attention over the pairs of one instant, then over time.  The delays and the
    map hold no magnitude (per-bin coherence still follows the signal-to-noise
    ratio, so a trace of the talker's spectrum can remain).  The raw features do
    come in three kinds, each with its own training drop: phase differences, level
    differences, and each microphone's own level.  The last holds the voice, so it
    disappears wherever the voice is hidden.  At inference everything is on.
    With one microphone there is no pair and the stream is a learned constant.
Voice stream
    Frozen ECAPA embeddings of the reference microphone and a small log-mel
    network.  Spans, or the whole stream, can be hidden in training.
Queries
    Eight learned queries read, by cross-attention, the two streams added per
    instant (so the voice and the place of one moment stay together).  Each
    answers whether it is a talker, when that talker speaks, and from where.
    How many exist is the number of talkers.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

import spec
from meeting.config import FRAMES_PER_TOKEN, HOP, N_FFT, SAMPLES_PER_TOKEN, MeetingConfig

SR = spec.SAMPLE_RATE_HZ
MAX_LAG = 14
LAG_STEP = 0.5
N_LAGS = int(2 * MAX_LAG / LAG_STEP) + 1
VOICE_WINDOW_SEC, VOICE_HOP_SEC = 1.5, 0.5
VOICE_DIM = 192
N_MELS = 40
MIN_HZ = 100.0
OFFSET_SCALE_M = 0.1
PAIRS = [(i, j) for i in range(spec.N_CHANNELS_MAX) for j in range(spec.N_CHANNELS_MAX) if i != j]


def rotary(x: torch.Tensor) -> torch.Tensor:
    """Rotary position code on ``[B, heads, T, d]``: attention sees relative time, so any length works."""
    d, T = x.shape[-1], x.shape[-2]
    freq = 10000.0 ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angle = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freq[None]
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float, rope: bool = False) -> None:
        super().__init__()
        self.heads, self.dropout, self.rope = heads, dropout, rope
        self.q, self.kv, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None, keep: torch.Tensor | None = None) -> torch.Tensor:
        """``keep`` ``[B, memory length]``: what may be attended to."""
        m = x if memory is None else memory
        split = lambda t: t.reshape(*t.shape[:2], self.heads, -1).transpose(1, 2)  # noqa: E731
        q = split(self.q(x))
        k, v = (split(t) for t in self.kv(m).chunk(2, dim=-1))
        if self.rope:
            q, k = rotary(q), rotary(k)
        mask = None if keep is None else keep[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).flatten(2))


class Block(nn.Module):
    """Pre-norm self-attention (and optional cross-attention) with a feed-forward layer."""

    def __init__(self, d: int, heads: int, dropout: float, rope: bool = False, cross: bool = False) -> None:
        super().__init__()
        self.n1, self.att = nn.LayerNorm(d), Attention(d, heads, dropout, rope)
        self.nx, self.cross = (nn.LayerNorm(d), Attention(d, heads, dropout)) if cross else (None, None)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None, keep: torch.Tensor | None = None) -> torch.Tensor:
        if self.cross is not None:
            x = x + self.drop(self.cross(self.nx(x), memory))
        x = x + self.drop(self.att(self.n1(x), keep=keep))
        return x + self.drop(self.ff(self.n2(x)))


def pair_delays(audio: torch.Tensor) -> torch.Tensor:
    """PHAT correlation on a delay grid, ``[B, 4, S]`` -> ``[B, 12, tokens, N_LAGS]`` (no learned parts).

    A positive delay at index ``MAX_LAG / LAG_STEP + d`` means the sound reaches the pair's first
    microphone later than its second.
    """
    B, C, S = audio.shape
    tokens = S // SAMPLES_PER_TOKEN
    with torch.autocast(device_type=audio.device.type, enabled=False):
        window = torch.hann_window(N_FFT, device=audio.device)
        x = F.pad(audio.float()[..., : tokens * SAMPLES_PER_TOKEN], (N_FFT // 2, N_FFT // 2))
        X = torch.stft(x.reshape(B * C, -1), N_FFT, HOP, window=window, center=False, return_complex=True)
        X = X[..., : tokens * FRAMES_PER_TOKEN].reshape(B, C, -1, tokens, FRAMES_PER_TOKEN)
        U = X / X.abs().clamp_min(1e-7)  # [B, C, F, tokens, frames]
        freqs = torch.arange(X.shape[2], device=audio.device, dtype=torch.float32) / N_FFT
        band = (freqs * SR >= MIN_HZ) & (freqs * SR < SR / 2)  # no DC, rumble or Nyquist
        U = U * band[None, None, :, None, None]
        lags = torch.arange(N_LAGS, device=audio.device, dtype=torch.float32) * LAG_STEP - MAX_LAG
        steer = torch.polar(torch.ones(N_LAGS, len(freqs), device=audio.device), 2 * math.pi * lags[:, None] * freqs[None])
        gcc: dict[tuple[int, int], torch.Tensor] = {}
        for i, j in PAIRS:
            if i < j:
                cross = (U[:, i] * U[:, j].conj()).mean(-1)  # [B, F, tokens]
                # x_i(t) = x_j(t - d) has phase -2 pi f d, so steering by +2 pi f d peaks at d
                gcc[i, j] = torch.einsum("bft,lf->btl", cross, steer).real / band.sum()
                gcc[j, i] = gcc[i, j].flip(-1)
        return torch.stack([gcc[p] for p in PAIRS], dim=1)


RAW_KINDS = ("phase", "difference", "level")
RAW_SIZE = {"phase": 2 * N_MELS, "difference": N_MELS, "level": N_MELS}
N_RAW = sum(RAW_SIZE.values())
LEVEL_RANGE_DB = 60.0


def pair_raw(audio: torch.Tensor) -> torch.Tensor:
    """Raw features of every ordered pair, ``[B, 4, S]`` -> ``[B, 12, tokens, 4 * N_MELS]``.

    Per mel band: the phase difference (cosine and sine of the unit cross-spectrum, weighted by the mel band and
    averaged), the level difference in dB / 10, and the second microphone's level (normalised per microphone, so no microphone's
    features depend on another that is off).
    """
    B, C, S = audio.shape
    tokens = S // SAMPLES_PER_TOKEN
    with torch.autocast(device_type=audio.device.type, enabled=False):
        window = torch.hann_window(N_FFT, device=audio.device)
        x = F.pad(audio.float()[..., : tokens * SAMPLES_PER_TOKEN], (N_FFT // 2, N_FFT // 2))
        X = torch.stft(x.reshape(B * C, -1), N_FFT, HOP, window=window, center=False, return_complex=True)
        X = X[..., : tokens * FRAMES_PER_TOKEN].reshape(B, C, -1, tokens, FRAMES_PER_TOKEN)
        bank = mel_bank(audio.device)
        weight = bank / bank.sum(1, keepdim=True).clamp_min(1e-6)
        U = X / X.abs().clamp_min(1e-7)
        power = X.abs().square().mean(-1)  # [B, C, F, tokens]
        level = (torch.einsum("mf,bcft->bcmt", weight, power) + 1e-10).log10() * 10.0
        heard = torch.maximum(level, level.amax((2, 3), keepdim=True) - LEVEL_RANGE_DB)  # digital silence must not set the scale
        norm = (heard - heard.mean((2, 3), keepdim=True)) / heard.std((2, 3), keepdim=True).clamp_min(1e-2)  # per microphone: never reads another
        out: dict[tuple[int, int], torch.Tensor] = {}
        for i, j in PAIRS:
            cross = torch.einsum("mf,bft->bmt", weight.to(torch.complex64), (U[:, i] * U[:, j].conj()).mean(-1))
            diff = (level[:, i] - level[:, j]).clamp(-40, 40) / 10.0
            out[i, j] = torch.cat([cross.real, cross.imag, diff, norm[:, j]], dim=1).transpose(1, 2)
        return torch.stack([out[p] for p in PAIRS], dim=1)


def direction_map(gcc: torch.Tensor, mic_xy: torch.Tensor, mask: torch.Tensor, n_azimuth: int) -> torch.Tensor:
    """Steered response power: every active pair's delay pattern read where a far source at each azimuth would put it.

    ``gcc [B, 12, T, L]`` -> ``[B, T, n_azimuth]`` (mean over pairs; zero where fewer than two microphones are active).
    Two microphones leave the two mirror directions as equals; the map says so instead of picking one.
    """
    with torch.autocast(device_type=gcc.device.type, enabled=False):  # bfloat16 would round the delays
        gcc, mic_xy = gcc.float(), mic_xy.float()
        az = -math.pi + (torch.arange(n_azimuth, device=gcc.device) + 0.5) * 2 * math.pi / n_azimuth
        u = torch.stack([az.cos(), az.sin()], dim=-1)
        out = gcc.new_zeros(gcc.shape[0], gcc.shape[2], n_azimuth)
        count = gcc.new_zeros(gcc.shape[0], 1, 1)
        for k, (i, j) in enumerate(PAIRS):
            active = (mask[:, i] & mask[:, j]).to(gcc.dtype)[:, None, None]
            # a plane wave reaches microphone i later than j by (p_j - p_i) . u / c
            lag = (mic_xy[:, j] - mic_xy[:, i]) @ u.T / spec.SPEED_OF_SOUND_M_S * SR
            where = ((lag + MAX_LAG) / LAG_STEP).clamp(0, N_LAGS - 1.001)
            low, frac = where.floor().long(), where - where.floor()
            idx = low[:, None].expand(-1, gcc.shape[2], -1)
            value = torch.gather(gcc[:, k], 2, idx) * (1 - frac[:, None]) + torch.gather(gcc[:, k], 2, idx + 1) * frac[:, None]
            out = out + value * active
            count = count + active
        return out / count.clamp_min(1.0)


def pair_offsets(mic_xy: torch.Tensor) -> torch.Tensor:
    """Offset of each pair's second microphone from its first, ``[B, 12, 2]``."""
    return torch.stack([mic_xy[:, j] - mic_xy[:, i] for i, j in PAIRS], dim=1) / OFFSET_SCALE_M


def log_mel(wave: torch.Tensor) -> torch.Tensor:
    """``[B, S]`` -> ``[B, tokens, FRAMES_PER_TOKEN * N_MELS]``, level-normalised per recording."""
    tokens = wave.shape[-1] // SAMPLES_PER_TOKEN
    with torch.autocast(device_type=wave.device.type, enabled=False):
        x = F.pad(wave.float()[:, : tokens * SAMPLES_PER_TOKEN], (N_FFT // 2, N_FFT // 2))
        P = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT, device=wave.device), center=False,
                       return_complex=True).abs().square()[..., : tokens * FRAMES_PER_TOKEN]
        mel = (mel_bank(P.device) @ P + 1e-8).log()
        mel = torch.maximum(mel, mel.amax((1, 2), keepdim=True) - LEVEL_RANGE_DB * math.log(10) / 10)  # as in pair_raw
        mel = (mel - mel.mean((1, 2), keepdim=True)) / mel.std((1, 2), keepdim=True).clamp_min(1e-3)
    return mel.transpose(1, 2).reshape(len(wave), tokens, -1)


def mel_bank(device: torch.device) -> torch.Tensor:
    hz = torch.linspace(0, SR / 2, N_FFT // 2 + 1, device=device)
    top = 2595 * math.log10(1 + SR / 2 / 700)
    centre = 700 * (10 ** (torch.linspace(0, top, N_MELS + 2, device=device) / 2595) - 1)
    up = (hz[None] - centre[:-2, None]) / (centre[1:-1] - centre[:-2])[:, None]
    down = (centre[2:, None] - hz[None]) / (centre[2:] - centre[1:-1])[:, None]
    return torch.minimum(up, down).clamp_min(0)


def token_energy(wave: torch.Tensor) -> torch.Tensor:
    """Level per token in dB below the recording's loudest, scaled, ``[B, tokens, 1]``."""
    tokens = wave.shape[-1] // SAMPLES_PER_TOKEN
    rms = wave.float()[:, : tokens * SAMPLES_PER_TOKEN].reshape(len(wave), tokens, -1).square().mean(-1).sqrt()
    db = 20 * (rms.clamp_min(1e-6) / rms.amax(1, keepdim=True).clamp_min(1e-6)).log10()
    return (db.clamp_min(-60.0) / 30.0 + 1.0)[..., None]


class VoiceEncoder:
    """Frozen voice embeddings every ``VOICE_HOP_SEC``; not a module, so never trained or checkpointed."""

    def __init__(self, kind: str, device: str, savedir: str | None = None, asr: str = "") -> None:
        self.kind, self.device = kind, device
        self.asr = None
        if asr:
            from meeting.asr import AsrEncoder

            self.asr = AsrEncoder(asr, device)
        if kind == "ecapa":
            from models.common import FrozenECAPA

            self.model = FrozenECAPA("speechbrain/spkrec-ecapa-voxceleb", savedir, device).model
        elif kind == "stub":
            g = torch.Generator().manual_seed(0)
            self.matrix = torch.randn(N_FFT // 2 + 1, VOICE_DIM, generator=g, device="cpu").to(device)
        else:
            raise ValueError(kind)

    @torch.no_grad()
    def __call__(self, wave: torch.Tensor, batch: int = 512) -> torch.Tensor:
        """``[B, S]`` -> ``[B, windows, 192]`` unit vectors; window ``k`` is centred at ``(k + 0.5) * hop``, to the end of the recording."""
        n, hop = int(VOICE_WINDOW_SEC * SR), int(VOICE_HOP_SEC * SR)
        count = -(-wave.shape[-1] // hop)
        x = F.pad(wave.float(), ((n - hop) // 2, n))
        chunks = x.unfold(-1, n, hop)[:, :count].reshape(-1, n)
        with torch.autocast(device_type=wave.device.type, enabled=False):
            if self.kind == "ecapa":
                out = torch.cat([self.model.encode_batch(chunks[a : a + batch]).squeeze(1) for a in range(0, len(chunks), batch)])
            else:
                spectra = torch.stft(chunks, N_FFT, HOP, window=torch.hann_window(N_FFT, device=wave.device),
                                     return_complex=True).abs().add(1e-5).log().mean(-1)
                out = (spectra - spectra.mean(1, keepdim=True)) @ self.matrix
        return F.normalize(out.float(), dim=-1).reshape(len(wave), count, VOICE_DIM)


def voice_at_tokens(voice: torch.Tensor, tokens: int) -> torch.Tensor:
    """``[B, windows, D]`` every ``VOICE_HOP_SEC`` -> ``[B, tokens, D]``, linear in true time (ends are held).

    Stretching the windows over the tokens would shift them whenever the recording is not a whole number of windows long.
    """
    at = (torch.arange(tokens, device=voice.device, dtype=torch.float32) + 0.5) * (SAMPLES_PER_TOKEN / SR) / VOICE_HOP_SEC - 0.5
    at = at.clamp(0, voice.shape[1] - 1)
    low = at.floor().long().clamp(max=voice.shape[1] - 1)
    high = (low + 1).clamp(max=voice.shape[1] - 1)
    w = (at - low)[None, :, None].to(voice.dtype)
    return voice[:, low] * (1 - w) + voice[:, high] * w


class MeetingModel(nn.Module):
    def __init__(self, cfg: MeetingConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, p, h, drop = cfg.d_model, cfg.d_pair, cfg.n_heads, cfg.dropout
        self.pair_in = nn.Sequential(nn.Linear(N_LAGS + 2, p), nn.LayerNorm(p), nn.GELU(), nn.Linear(p, p))
        used = [k for k in RAW_KINDS if getattr(cfg, f"use_{k}")]
        self.raw_in = nn.ModuleDict({k: nn.Sequential(nn.Linear(RAW_SIZE[k], p), nn.LayerNorm(p), nn.GELU(), nn.Linear(p, p))
                                     for k in used})
        self.raw_hidden = nn.ParameterDict({k: nn.Parameter(torch.randn(p) * 0.02) for k in used})
        self.srp_in = nn.Sequential(nn.Linear(cfg.n_azimuth, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.pair_cls = nn.Parameter(torch.randn(p) * 0.02)
        self.no_space = nn.Parameter(torch.randn(d) * 0.02)
        self.pair_layers = nn.ModuleList([Block(p, 4, drop) for _ in range(cfg.n_pair_layers)])
        self.pair_out = nn.Sequential(nn.LayerNorm(p), nn.Linear(p, d))
        self.space_layers = nn.ModuleList([Block(d, h, drop, rope=True) for _ in range(cfg.n_space_layers)])
        self.ecapa_in = nn.Sequential(nn.Linear(VOICE_DIM, d), nn.LayerNorm(d))
        self.mel_in = nn.Sequential(nn.Linear(FRAMES_PER_TOKEN * N_MELS, d), nn.LayerNorm(d))
        self.voice_in = nn.Sequential(nn.GELU(), nn.Linear(d, d))
        self.voice_hidden = nn.Parameter(torch.randn(d) * 0.02)
        if cfg.asr:
            from meeting.asr import ASR_DIM, ASR_LAYERS

            width, states = (ASR_DIM, len(ASR_LAYERS)) if cfg.asr == "qwen" else (32, 3)
            self.asr_mix = nn.Parameter(torch.zeros(states))
            self.asr_in = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d))
            nn.init.zeros_(self.asr_in[1].weight)  # starts as the model without it
            nn.init.zeros_(self.asr_in[1].bias)
        self.voice_layers = nn.ModuleList([Block(d, h, drop, rope=True) for _ in range(cfg.n_voice_layers)])
        self.space_norm, self.voice_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.energy_in = nn.Linear(1, d)
        self.fusion_layers = nn.ModuleList([Block(d, h, drop, rope=True) for _ in range(cfg.n_fusion_layers)])
        self.fusion_norm = nn.LayerNorm(d)
        self.queries = nn.Parameter(torch.randn(cfg.n_queries, d) * 0.02)
        self.decoder = nn.ModuleList([Block(d, h, drop, cross=True) for _ in range(cfg.n_decoder_layers)])
        self.query_norm = nn.LayerNorm(d)
        self.frame_out, self.query_out = nn.Linear(d, d), nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.activity_bias = nn.Parameter(torch.tensor(-1.0))
        self.exist = nn.Linear(d, 1)
        self.azimuth, self.distance = nn.Linear(d, cfg.n_azimuth), nn.Linear(d, cfg.n_distance)
        self.token_azimuth = nn.Linear(d, cfg.n_azimuth)
        self.contrast = nn.Linear(d, 128)
        self.mic_out = nn.Sequential(nn.Linear(d + 2, d), nn.GELU(), nn.Linear(d, N_LAGS))

    def position_tokens(self, gcc: torch.Tensor, mic_xy: torch.Tensor, mask: torch.Tensor, raw: torch.Tensor | None = None,
                        raw_hidden: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """``gcc [B, 12, T, L]`` and ``raw [B, 12, T, R]``; only pairs of active microphones are read.

        ``raw_hidden`` maps a kind of :data:`RAW_KINDS` to the tokens ``[B, T]`` whose features are replaced by a learned vector.
        """
        B, P, T, _ = gcc.shape
        if not self.cfg.use_space:
            return self.no_space.expand(B, T, -1)
        active = torch.stack([mask[:, i] & mask[:, j] for i, j in PAIRS], dim=1)  # [B, 12]
        offset = pair_offsets(mic_xy)[:, :, None].expand(B, P, T, 2)
        dtype = self.pair_cls.dtype
        x = self.pair_in(torch.cat([gcc * 10.0, offset], dim=-1).to(dtype))
        if raw is not None:
            for kind, part in zip(RAW_KINDS, raw.split(list(RAW_SIZE.values()), dim=-1)):
                if kind not in self.raw_in:
                    continue
                r = self.raw_in[kind](part.to(dtype))
                gone = None if raw_hidden is None else raw_hidden.get(kind)
                if gone is not None:
                    r = torch.where(gone[:, None, :, None], self.raw_hidden[kind].to(r.dtype), r)
                x = x + r
        x = torch.cat([self.pair_cls.expand(B, 1, T, -1), x], dim=1)  # an always-valid token collects the pairs
        x = x.permute(0, 2, 1, 3).reshape(B * T, P + 1, -1)
        keep = torch.cat([active.new_ones(B, 1), active], dim=1)[:, None].expand(B, T, P + 1).reshape(B * T, P + 1)
        for layer in self.pair_layers:
            x = layer(x, keep=keep)
        x = self.pair_out(x[:, 0]).reshape(B, T, -1)
        if self.cfg.use_srp:
            srp = direction_map(gcc, mic_xy, mask, self.cfg.n_azimuth) * 10.0
            some = active.any(1)[:, None, None]
            x = x + self.srp_in(srp.to(dtype)) * some.to(dtype)
        for layer in self.space_layers:
            x = layer(x)
        x = self.space_norm(x)
        # without a pair there is nothing to say: one vector, not the dropout noise of the layers above
        return torch.where(active.any(1)[:, None, None], x, self.no_space.to(x.dtype))

    def voice_tokens(self, voice: torch.Tensor, mel: torch.Tensor, hidden: torch.Tensor | None) -> torch.Tensor:
        T = mel.shape[1]
        if not self.cfg.use_voice:
            hidden = torch.ones(mel.shape[:2], dtype=torch.bool, device=mel.device)
        v = voice_at_tokens(voice, T)
        x = self.voice_in(self.ecapa_in(v.to(self.voice_hidden.dtype)) + self.mel_in(mel.to(self.voice_hidden.dtype)))
        if hidden is not None:
            x = torch.where(hidden[..., None], self.voice_hidden.to(x.dtype), x)
        for layer in self.voice_layers:
            x = layer(x)
        return self.voice_norm(x)

    def forward(self, gcc: torch.Tensor, mic_xy: torch.Tensor, mask: torch.Tensor, voice: torch.Tensor,
                mel: torch.Tensor, energy: torch.Tensor, voice_hidden: torch.Tensor | None = None,
                raw: torch.Tensor | None = None, raw_hidden: dict[str, torch.Tensor] | None = None,
                asr: torch.Tensor | None = None) -> dict[str, Any]:
        if voice_hidden is not None:  # the microphones' levels hold the voice too: hidden with it
            raw_hidden = dict(raw_hidden or {})
            level = raw_hidden.get("level")
            raw_hidden["level"] = voice_hidden if level is None else level | voice_hidden
        s = self.position_tokens(gcc, mic_xy, mask, raw, raw_hidden)
        v = self.voice_tokens(voice, mel, voice_hidden)
        frames = s + v + self.energy_in(energy.to(s.dtype))
        if self.cfg.asr and asr is not None:
            mixed = torch.einsum("bktd,k->btd", asr.float(), self.asr_mix.float().softmax(0))
            heard = self.asr_in(mixed.to(self.asr_mix.dtype))
            frames = frames + (heard if voice_hidden is None else heard * ~voice_hidden[..., None])  # it holds the voice
        for layer in self.fusion_layers:
            frames = layer(frames)
        frames = self.fusion_norm(frames)
        per_frame = self.frame_out(frames)
        q = self.queries.expand(len(s), -1, -1)
        layers = []
        for layer in self.decoder:
            q = layer(q, frames)
            n = self.query_norm(q)
            logits = torch.einsum("bqd,btd->bqt", self.query_out(n), per_frame) / math.sqrt(per_frame.shape[-1])
            layers.append({"activity": (logits + self.activity_bias).float(), "exist": self.exist(n)[..., 0].float(),
                           "azimuth": self.azimuth(n).float(), "distance": self.distance(n).float()})
        return {"layers": layers, "position_tokens": s, "token_azimuth": self.token_azimuth(s).float(),
                "frame_embedding": F.normalize(self.contrast(frames).float(), dim=-1)}

    def predict_hidden_mic(self, tokens: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Delay pattern between the reference and a microphone that was not given, ``[B, T, N_LAGS]``."""
        o = offset[:, None].expand(*tokens.shape[:2], 2).to(tokens.dtype)
        return self.mic_out(torch.cat([tokens, o], dim=-1)).float()


def features(audio: torch.Tensor, mask: torch.Tensor, encoder: VoiceEncoder | None) -> dict[str, torch.Tensor]:
    """Inputs of :meth:`MeetingModel.forward` from all four channels; ``mask`` picks the reference microphone."""
    ref = mask.float().argmax(1)
    wave = audio[torch.arange(len(audio), device=audio.device), ref]
    mel = log_mel(wave)
    windows = max(1, -(-audio.shape[-1] // int(VOICE_HOP_SEC * SR)))
    voice = encoder(wave) if encoder is not None else mel.new_zeros(len(audio), windows, VOICE_DIM)
    return {"gcc": pair_delays(audio), "raw": pair_raw(audio), "mel": mel, "energy": token_energy(wave), "voice": voice,
            **({"asr": encoder.asr(wave, mel.shape[1])} if encoder is not None and encoder.asr is not None else {})}


def circular_peak(p: torch.Tensor, around: int = 2) -> torch.Tensor:
    """Direction in degrees of the highest peak of ``[..., n]`` probabilities over the circle.

    The circular mean of the bins within ``around`` of the best one: finer than a bin, unbroken across 180 degrees, and
    still one of two mirror peaks rather than something between them.

    >>> one = torch.zeros(36); one[[35, 0]] = 0.5
    >>> round(abs(float(circular_peak(one))), 1)
    180.0
    """
    n = p.shape[-1]
    best = p.argmax(-1, keepdim=True)
    near = (torch.arange(n, device=p.device) - best + n // 2) % n - n // 2
    q = torch.where(near.abs() <= around, p, torch.zeros_like(p))
    angle = -math.pi + (torch.arange(n, device=p.device, dtype=p.dtype) + 0.5) * 2 * math.pi / n
    return torch.rad2deg(torch.atan2((q * angle.sin()).sum(-1), (q * angle.cos()).sum(-1)))


DUPLICATE_IOU = 0.7


def decode(output: dict[str, Any], exist_at: float = 0.0, speak_at: float = 0.5) -> list[dict[str, Any]]:
    """Talker per 0.25 s window, the number of talkers and their positions, per recording.

    ``exist_at`` is the logit above which a query counts as a talker and ``speak_at`` the
    probability above which it speaks; both are chosen on validation sessions of their own.
    A window speaks if either of its two tokens does, as in the reference labels.  A talker must
    speak in two windows; one who never speaks alone (always overlapped) stays, unless the times
    are another talker's (a second query for the same person).
    """
    last = output["layers"][-1]
    results = []
    for b in range(len(last["exist"])):
        act = last["activity"][b].sigmoid()
        act = act[:, : act.shape[1] // 2 * 2].reshape(len(act), -1, 2)
        mean, peak = act.mean(-1), act.amax(-1)  # 0.25 s windows
        alive = (last["exist"][b] > exist_at).nonzero().flatten()
        if len(alive) == 0:
            alive = last["exist"][b].argmax()[None]
        speaks = peak[alive] > speak_at
        winner = mean[alive].argmax(0)
        wins = torch.bincount(winner[mean[alive].amax(0) > speak_at], minlength=len(alive))
        keep = wins >= 2
        for k in (~keep & (speaks.sum(1) >= 2)).nonzero().flatten().tolist():
            iou = [(speaks[k] & speaks[o]).sum() / (speaks[k] | speaks[o]).sum() for o in keep.nonzero().flatten().tolist()]
            if not iou or max(iou) < DUPLICATE_IOU:
                keep[k] = True
        used = alive[keep] if bool(keep.any()) else alive[mean[alive].sum(1).argmax()][None]
        pred = mean[used].argmax(0)
        az = circular_peak(last["azimuth"][b][used].softmax(-1))
        results.append({"talkers": pred.cpu().numpy(), "n": int(len(used)), "azimuth_deg": az.cpu().numpy(),
                        "speaking": (peak[used] > speak_at).cpu().numpy()})
    return results
