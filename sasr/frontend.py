"""Neural Spatial-Voice Separator and Spatial Aux-Map constructor.

Following cross-review:
1. ``extract_voice_signatures`` evaluates solo purity over the **entire 1.5 s ECAPA window** (not just its midpoint),
   preventing overlapped boundary windows from polluting ``v_q``.
2. ``SpatialVoiceSeparator`` outputs clean ``wave_hat``, ``wave_ref``, and linear ``[0, 1]`` Mel coherence/state maps
   ``spatial_aux_mel3 [R, 3, 128, T]`` (``[Mel(C_target), Mel(C_interf), state_bias]``) alongside default ``mel4``,
   allowing each ASR backbone adapter to compute **its own native differentiable Mel features** for Channels 0 & 1
   (`wave_hat` and `wave_ref`) and achieve exact 0-step equivalence with the unmodified pretrained model!
3. Returns ``conf_logits`` so ``conf_head`` is directly supervised by :func:`sasr.loss.confidence_calibration_loss`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from meeting.model import VOICE_DIM, VOICE_HOP_SEC, VOICE_WINDOW_SEC, VoiceEncoder
from sasr.config import SasrConfig
from sasr.physics import HOP, N_FREQ, SR, istft_10ms

N_MELS = 128
N_IN_CHANNELS = 9


def mel_filterbank_128(device: torch.device) -> torch.Tensor:
    """Slaney-normalised ``[128, 257]`` mel filterbank for ``N_FFT=512, SR=16000``."""
    def to_mel(f: float) -> float:
        return f / (200.0 / 3.0) if f < 1000.0 else 15.0 + math.log(f / 1000.0) * 27.0 / math.log(6.4)

    mels = torch.linspace(0.0, to_mel(SR / 2.0), N_MELS + 2, dtype=torch.float64)
    hz = torch.where(mels < 15.0, mels * (200.0 / 3.0), 1000.0 * torch.exp(math.log(6.4) / 27.0 * (mels - 15.0)))
    freqs = torch.linspace(0.0, SR / 2.0, N_FREQ, dtype=torch.float64)
    up = (freqs[None] - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None]
    down = (hz[2:, None] - freqs[None]) / (hz[2:] - hz[1:-1])[:, None]
    bank = torch.minimum(up, down).clamp_min(0.0) * (2.0 / (hz[2:] - hz[:-2]))[:, None]
    return bank.float().to(device)


def power_to_log_mel(power: torch.Tensor, bank: torch.Tensor, frame_lens: torch.Tensor | None = None) -> torch.Tensor:
    """``[R, F=257, T]`` power -> valid-length normalised ``[R, 128, T]`` log-mel (zero on padded frames)."""
    mel = torch.einsum("mf,rft->rmt", bank, power.float()).clamp_min(1e-10).log()
    if frame_lens is None:
        mean = mel.mean(dim=-1, keepdim=True)
        std = mel.std(dim=-1, keepdim=True).clamp_min(1e-5)
        return (mel - mean) / std
    valid = (torch.arange(mel.shape[-1], device=mel.device)[None, :] < frame_lens[:, None])[:, None, :].float()
    counts = frame_lens[:, None, None].float().clamp_min(1.0)
    mean = (mel * valid).sum(dim=-1, keepdim=True) / counts
    var = (((mel - mean) * valid).square().sum(dim=-1, keepdim=True) / (counts - 1.0).clamp_min(1.0)).clamp_min(1e-10)
    return ((mel - mean) / (var.sqrt() + 1e-5)) * valid


@torch.no_grad()
def extract_voice_signatures(
    wave_ref: torch.Tensor,
    activity: torch.Tensor,
    voice_encoder: VoiceEncoder | None,
    step_sec: float = 0.125,
) -> torch.Tensor:
    """Compute L2-normalised ``[K, 192]`` voice signatures integrating purity over the full 1.5 s ECAPA window."""
    K, Ta = activity.shape
    device = wave_ref.device
    if K == 0 or voice_encoder is None:
        return torch.zeros((K, VOICE_DIM), device=device, dtype=torch.float32)

    emb = voice_encoder(wave_ref.unsqueeze(0))[0]  # [W, 192], window w centred at (w + 0.5) * VOICE_HOP_SEC
    W = emb.shape[0]
    half_win = 0.5 * VOICE_WINDOW_SEC
    centres = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) * VOICE_HOP_SEC  # [W]
    tok_t = (torch.arange(Ta, device=device, dtype=torch.float32) + 0.5) * step_sec  # [Ta]
    in_win = (tok_t[None, :] >= (centres[:, None] - half_win)) & (tok_t[None, :] <= (centres[:, None] + half_win))  # [W, Ta]
    win_norm = in_win.float() / in_win.float().sum(dim=-1, keepdim=True).clamp_min(1.0)  # [W, Ta]

    act_f = (activity > 0.5).float()  # [K, Ta]
    others_f = (act_f.sum(dim=0, keepdim=True) - act_f).clamp_min(0.0)
    solo_tok = act_f * (others_f < 0.5).float()  # [K, Ta]
    ov_tok = (act_f - solo_tok).clamp_min(0.0)

    # Window-integrated solo occupancy & interferer contamination
    solo_occ = solo_tok @ win_norm.T  # [K, W]
    ov_occ = ov_tok @ win_norm.T      # [K, W]
    other_only_occ = ((others_f > 0.5).float() * (1.0 - act_f)) @ win_norm.T  # [K, W]

    # Pure solo windows (high solo_occ, zero other_only_occ) get strong priority; fallback to overlapped if never solo
    pure_w = solo_occ.square() * (1.0 - other_only_occ).clamp_min(0.0)
    fallback_w = 0.15 * ov_occ * (1.0 - 0.5 * other_only_occ).clamp_min(0.0)
    has_pure = pure_w.sum(dim=-1, keepdim=True) > 0.15
    weights = torch.where(has_pure, pure_w, pure_w + fallback_w)  # [K, W]

    denom = weights.sum(dim=-1, keepdim=True)
    pooled = (weights @ emb.float()) / denom.clamp_min(1e-6)
    return torch.where(denom > 1e-5, F.normalize(pooled, dim=-1), torch.zeros_like(pooled))


class MaskedGroupNorm(nn.Module):
    """Padding-invariant GroupNorm over ``[R, C, B_sub, T]`` keeping ``weight``/``bias`` names identical to ``nn.GroupNorm``."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        if valid is None:
            return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        R, C, B_sub, T = x.shape
        G = self.num_groups
        vf = valid.float()
        xg = (x.float() * vf).view(R, G, C // G, B_sub, T)
        vg = vf.view(R, 1, 1, 1, T)
        count = (vg.sum(dim=-1, keepdim=True) * ((C // G) * B_sub)).clamp_min(1.0)
        mean = xg.sum(dim=(2, 3, 4), keepdim=True) / count
        var = (((xg - mean) * vg).square().sum(dim=(2, 3, 4), keepdim=True) / count)
        normed = ((xg - mean) / torch.sqrt(var + self.eps)).view(R, C, B_sub, T)
        out = normed * self.weight.float()[None, :, None, None] + self.bias.float()[None, :, None, None]
        return (out * vf).to(x.dtype)


class DualPathFiLMBlock(nn.Module):
    """Subband Frequency BiGRU + Frame Time BiGRU conditioned on talker voice embedding ``v_q`` via FiLM."""

    def __init__(self, d: int, d_voice: int = VOICE_DIM, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm_f = MaskedGroupNorm(8, d)
        self.gru_f = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.proj_f = nn.Linear(d, d)

        self.norm_t = MaskedGroupNorm(8, d)
        self.gru_t = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.proj_t = nn.Linear(d, d)

        self.film = nn.Sequential(nn.Linear(d_voice, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * d))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, v_q: torch.Tensor, frame_lens: torch.Tensor | None = None) -> torch.Tensor:
        R, d, B_sub, T = x.shape
        gamma, beta = self.film(v_q).chunk(2, dim=-1)
        valid = (
            (torch.arange(T, device=x.device)[None, :] < frame_lens[:, None])[:, None, None, :].to(x.dtype)
            if frame_lens is not None
            else None
        )
        if valid is not None:
            x = x * valid

        h = self.norm_f(x, valid) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        if valid is not None:
            h = h * valid
        hf = h.permute(0, 3, 2, 1).reshape(R * T, B_sub, d)
        hf, _ = self.gru_f(hf)
        hf = self.proj_f(self.drop(hf)).reshape(R, T, B_sub, d).permute(0, 3, 2, 1)
        x = (x + hf) * valid if valid is not None else (x + hf)

        ht = self.norm_t(x, valid).permute(0, 2, 3, 1).reshape(R * B_sub, T, d)
        if frame_lens is not None and bool((frame_lens < T).any()):
            rep_lens = frame_lens.clamp(1, T).repeat_interleave(B_sub).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(ht, rep_lens, batch_first=True, enforce_sorted=False)
            packed_out, _ = self.gru_t(packed)
            ht, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=T)
        else:
            ht, _ = self.gru_t(ht)
        ht = self.proj_t(self.drop(ht)).reshape(R, B_sub, T, d).permute(0, 3, 1, 2)
        return (x + ht) * valid if valid is not None else (x + ht)


class SpatialVoiceSeparator(nn.Module):
    """Lightweight (~2.1M) complex STFT target-talker separator + spatial Mel map constructor."""

    def __init__(self, cfg: SasrConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_sep
        self.freq_down = nn.Sequential(
            nn.Conv2d(N_IN_CHANNELS, d // 2, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.GELU(),
            nn.Conv2d(d // 2, d, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([DualPathFiLMBlock(d, VOICE_DIM) for _ in range(cfg.n_sep_blocks)])
        self.freq_up = nn.Sequential(
            nn.ConvTranspose2d(d, d // 2, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.GELU(),
            nn.ConvTranspose2d(d // 2, d // 2, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.GELU(),
        )
        self.mask_head = nn.Conv2d(d // 2, 5, kernel_size=1)
        nn.init.zeros_(self.mask_head.weight)
        nn.init.zeros_(self.mask_head.bias)

        self.conf_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.state_mel_bias = nn.Parameter(torch.tensor([-0.5, 0.5, -0.5, 0.25], dtype=torch.float32))

    def forward(
        self,
        X_ref: torch.Tensor,
        Y_mvdr: torch.Tensor,
        C_target: torch.Tensor,
        C_interf: torch.Tensor,
        state: torch.Tensor,
        has_space: torch.Tensor,
        v_q: torch.Tensor,
        length: int,
        frame_lens: torch.Tensor | None = None,
        sample_lens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        R, Fq, T = X_ref.shape
        if not self.cfg.use_space:
            Y_mvdr = X_ref
            C_target = torch.zeros_like(C_target)
            C_interf = torch.zeros_like(C_interf)
            has_space = torch.zeros_like(has_space)
        if not self.cfg.use_voice_film:
            v_q = torch.zeros_like(v_q)

        valid_4d = (
            (torch.arange(T, device=X_ref.device)[None, :] < frame_lens[:, None])[:, None, None, :]
            if frame_lens is not None
            else None
        )

        with torch.autocast(device_type=X_ref.device.type, enabled=False):
            mag_ref = X_ref.abs().clamp_min(1e-7)
            mag_mvdr = Y_mvdr.abs().clamp_min(1e-7)
            log_ref = (mag_ref.log10() + 2.0) / 3.0
            log_mvdr = (mag_mvdr.log10() + 2.0) / 3.0
            cross_unit = (Y_mvdr * X_ref.conj()) / (mag_mvdr * mag_ref)
            is_solo = (state == 1).float()[:, None, :].expand(R, Fq, T)
            is_ov = (state == 3).float()[:, None, :].expand(R, Fq, T)
            space_flag = has_space.float()[:, None, None].expand(R, Fq, T)

            feats = torch.stack(
                [log_ref, log_mvdr, cross_unit.real, cross_unit.imag, C_target.float(), C_interf.float(), is_solo, is_ov, space_flag],
                dim=1,
            )
            if valid_4d is not None:
                feats = feats * valid_4d.float()

        h = feats.to(self.mask_head.weight.dtype)
        for mod in self.freq_down:
            h = mod(h)
            if valid_4d is not None:
                h = h * valid_4d.to(h.dtype)

        v_in = v_q.to(h.dtype)
        for block in self.blocks:
            h = block(h, v_in, frame_lens=frame_lens)

        conf_logits = self.conf_head(h.mean(dim=2).transpose(1, 2)).squeeze(-1).float()  # [R, T]
        up = h
        for mod in self.freq_up:
            up = mod(up)
            if valid_4d is not None:
                up = up * valid_4d.to(up.dtype)
        up = up[..., :Fq, :T]
        raw_m = self.mask_head(up).float()
        if valid_4d is not None:
            raw_m = raw_m * valid_4d.float()

        with torch.autocast(device_type=X_ref.device.type, enabled=False):
            bias0 = 2.2
            sig0 = 1.0 / (1.0 + math.exp(-bias0))
            base_gate = torch.sigmoid(raw_m[:, 0] + bias0) / sig0
            res_mvdr = torch.complex(torch.tanh(raw_m[:, 1]), torch.tanh(raw_m[:, 2])) * 0.5
            res_ref = torch.complex(torch.tanh(raw_m[:, 3]), torch.tanh(raw_m[:, 4])) * 0.5
            Y_hat = (base_gate + res_mvdr) * Y_mvdr + res_ref * X_ref
            if frame_lens is not None:
                v_c = (torch.arange(T, device=X_ref.device)[None, :] < frame_lens[:, None])[:, None, :]
                Y_hat = torch.where(v_c, Y_hat, torch.zeros_like(Y_hat))

            if frame_lens is not None and bool((frame_lens < T).any()):
                wh_rows, wr_rows = [], []
                for r in range(R):
                    fl_r = max(2, min(T, int(frame_lens[r].item())))
                    sl_r = (
                        max(160, min(length, int(sample_lens[r].item())))
                        if sample_lens is not None
                        else max(160, min(length, (fl_r - 1) * 160))
                    )
                    wh_r = istft_10ms(Y_hat[r : r + 1, :, :fl_r], length=sl_r).squeeze(0)
                    wr_r = istft_10ms(X_ref[r : r + 1, :, :fl_r], length=sl_r).squeeze(0)
                    wh_rows.append(F.pad(wh_r, (0, length - sl_r)))
                    wr_rows.append(F.pad(wr_r, (0, length - sl_r)))
                wave_hat = torch.stack(wh_rows, dim=0)
                wave_ref = torch.stack(wr_rows, dim=0)
            else:
                wave_hat = istft_10ms(Y_hat, length=length)
                wave_ref = istft_10ms(X_ref, length=length)

            bank = mel_filterbank_128(X_ref.device)
            mel_enh = power_to_log_mel(Y_hat.abs().square(), bank, frame_lens=frame_lens)
            if self.cfg.use_spatial_stem:
                mel_raw = power_to_log_mel(X_ref.abs().square(), bank, frame_lens=frame_lens)
                # Linear weighted average of [0, 1] coherence maps per Mel filterband
                bank_norm = bank / bank.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                mel_ct = torch.einsum("mf,rft->rmt", bank_norm, C_target.float()) * has_space.float()[:, None, None]
                mel_ci = torch.einsum("mf,rft->rmt", bank_norm, C_interf.float()) * has_space.float()[:, None, None]
                mel_state = mel_ci + self.state_mel_bias.float()[state.clamp(0, 3)][:, None, :]
                if frame_lens is not None:
                    v_m = (torch.arange(T, device=X_ref.device)[None, :] < frame_lens[:, None])[:, None, :].float()
                    mel_ct = mel_ct * v_m
                    mel_state = mel_state * v_m
            else:
                mel_raw = torch.zeros_like(mel_enh)
                mel_ct = torch.zeros_like(mel_enh)
                mel_state = torch.zeros_like(mel_enh)

            mel4 = torch.stack([mel_enh, mel_raw, mel_ct, mel_state], dim=1)
            phys_conf = torch.where(
                has_space[:, None],
                (0.5 + 0.5 * (C_target.mean(dim=1) - C_interf.mean(dim=1))).clamp(0.0, 1.0),
                torch.where(state == 3, torch.full_like(conf_logits, 0.45), torch.full_like(conf_logits, 0.85)),
            )
            sep_conf = 0.7 * torch.sigmoid(conf_logits) + 0.3 * phys_conf

        return {
            "Y_hat": Y_hat,
            "wave_hat": wave_hat,
            "wave_ref": wave_ref,
            "mel_ct": mel_ct,
            "mel_state": mel_state,
            "mel4": mel4,
            "conf_logits": conf_logits,
            "sep_conf": sep_conf,
        }
