"""Hidden layers of the frozen Qwen3-ASR audio encoder, on the meeting model's token grid.

The encoder is written out here in plain torch (from qwen-asr 0.0.6, Apache-2.0) and reads the published weights
directly, so no particular ``transformers`` is needed.  It turns each second of 100 log-mel frames into 13 tokens
(convolutions and positions start anew every second) and then attends over the whole recording, as the library
does with its default attention.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

ASR_MODEL, ASR_REVISION = "Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5"
ASR_SHARD = "model-00001-of-00002.safetensors"
PREFIX = "thinker.audio_tower."
ASR_LAYERS = (2, 4, 8, 12, 18, 24)
"""After which encoder layers the state is taken (denser early, where the voice is expected); the mixture is learned."""
ASR_DIM = 1024
ENCODERS = {
    "qwen": {"model": ASR_MODEL, "revision": ASR_REVISION, "shard": ASR_SHARD, "layers": ASR_LAYERS,
             "tower": {"d": 1024, "heads": 16, "ffn": 4096, "layers": 24, "out": 2048}},
    # the phone model (design/meeting_m.graph.yaml): the same encoder, smaller (config.json of this revision);
    # 9 of 18 layers stands where 12 of 24 had the largest learned weight
    "qwen0.6": {"model": "Qwen/Qwen3-ASR-0.6B", "revision": "5eb144179a02acc5e5ba31e748d22b0cf3e303b0", "shard": "model.safetensors",
                "layers": (2, 3, 6, 9, 14, 18), "tower": {"d": 896, "heads": 14, "ffn": 3584, "layers": 18, "out": 1024}},
}
STUB = {"layers": (2, 4, 6), "tower": {"d": 32, "heads": 2, "ffn": 64, "layers": 6, "conv": 4, "out": 8}}


def asr_shape(kind: str) -> tuple[int, int]:
    """``(width, states)`` of what :class:`AsrEncoder` of ``kind`` gives."""
    spec_ = STUB if kind == "stub" else ENCODERS[kind]
    return spec_["tower"]["d"], len(spec_["layers"])
MEL, N_FFT, HOP = 128, 400, 160
SR = 16000
TOKENS_PER_SEC = 13


def slaney_mel_bank(device: torch.device) -> torch.Tensor:
    """``[128, 201]``, Slaney scale and area normalisation, as Whisper's feature extractor."""
    def to_mel(f: float) -> float:
        return f / (200.0 / 3) if f < 1000 else 15.0 + math.log(f / 1000.0) * 27.0 / math.log(6.4)

    mels = torch.linspace(0.0, to_mel(SR / 2), MEL + 2, dtype=torch.float64)
    hz = torch.where(mels < 15.0, mels * 200.0 / 3, 1000.0 * torch.exp(math.log(6.4) / 27.0 * (mels - 15.0)))
    freqs = torch.linspace(0, SR / 2, N_FFT // 2 + 1, dtype=torch.float64)
    up = (freqs[None] - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None]
    down = (hz[2:, None] - freqs[None]) / (hz[2:] - hz[1:-1])[:, None]
    bank = torch.minimum(up, down).clamp_min(0) * (2.0 / (hz[2:] - hz[:-2]))[:, None]
    return bank.float().to(device)


def whisper_log_mel(wave: torch.Tensor) -> torch.Tensor:
    """``[B, S]`` -> ``[B, 128, S / 160]``."""
    with torch.autocast(device_type=wave.device.type, enabled=False):
        window = torch.hann_window(N_FFT, device=wave.device)
        power = torch.stft(wave.float(), N_FFT, HOP, window=window, return_complex=True)[..., :-1].abs().square()
        log = (slaney_mel_bank(wave.device) @ power).clamp_min(1e-10).log10()
        return (torch.maximum(log, log.amax((1, 2), keepdim=True) - 8.0) + 4.0) / 4.0


class _Attention(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.k_proj, self.v_proj, self.q_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        split = lambda t: t.reshape(*t.shape[:2], self.heads, -1).transpose(1, 2)  # noqa: E731
        y = F.scaled_dot_product_attention(split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x)))
        return self.out_proj(y.transpose(1, 2).flatten(2))


class _Layer(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int) -> None:
        super().__init__()
        self.self_attn = _Attention(d, heads)
        self.self_attn_layer_norm, self.final_layer_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.fc1, self.fc2 = nn.Linear(d, ffn), nn.Linear(ffn, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class AudioTower(nn.Module):
    """Qwen3-ASR's audio encoder; parameter names are those of the published weights."""

    def __init__(self, d: int = ASR_DIM, heads: int = 16, ffn: int = 4096, layers: int = 24, conv: int = 480, out: int = 2048) -> None:
        super().__init__()
        self.conv2d1 = nn.Conv2d(1, conv, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(conv, conv, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(conv, conv, 3, 2, padding=1)
        self.conv_out = nn.Linear(conv * 16, d, bias=False)
        self.layers = nn.ModuleList([_Layer(d, heads, ffn) for _ in range(layers)])
        self.ln_post, self.proj1, self.proj2 = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, out)
        scale = torch.exp(-math.log(10000) / (d // 2 - 1) * torch.arange(d // 2).float())
        angle = torch.arange(TOKENS_PER_SEC).float()[:, None] * scale[None]
        self.register_buffer("positions", torch.cat([angle.sin(), angle.cos()], dim=1), persistent=False)

    def embed(self, mel: torch.Tensor) -> torch.Tensor:
        """``[B, 128, 100 n]`` -> ``[B, 13 n, d]``."""
        B, _, frames = mel.shape
        x = mel.transpose(1, 2).reshape(-1, 100, MEL).transpose(1, 2)[:, None]
        x = torch.cat([F.gelu(self.conv2d3(F.gelu(self.conv2d2(F.gelu(self.conv2d1(c)))))) for c in x.split(500)])
        x = self.conv_out(x.permute(0, 3, 1, 2).flatten(2)) + self.positions.to(x.dtype)
        return x.reshape(B, frames // 100 * TOKENS_PER_SEC, -1)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj2(F.gelu(self.proj1(self.ln_post(x))))

    def load_published(self, path: str) -> None:
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            self.load_state_dict({k[len(PREFIX):]: f.get_tensor(k) for k in f.keys() if k.startswith(PREFIX)})


class AsrEncoder:
    """Frozen states of :data:`ASR_LAYERS` per token of 0.125 s; not a module, so never trained or checkpointed."""

    def __init__(self, kind: str, device: str) -> None:
        self.kind = kind
        if kind == "stub":
            torch_state = torch.get_rng_state()
            torch.manual_seed(0)
            tower = AudioTower(**STUB["tower"])
            torch.set_rng_state(torch_state)
            self.layers = STUB["layers"]
        elif kind in ENCODERS:
            from huggingface_hub import hf_hub_download

            e = ENCODERS[kind]
            with torch.device("meta"):
                tower = AudioTower(**e["tower"])
            tower = tower.to_empty(device="cpu")
            tower.positions = AudioTower(e["tower"]["d"], layers=0, conv=1).positions
            tower.load_published(hf_hub_download(e["model"], e["shard"], revision=e["revision"]))
            self.layers = e["layers"]
        else:
            raise ValueError(kind)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.tower = tower.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.dtype = dtype

    @torch.no_grad()
    def __call__(self, wave: torch.Tensor, tokens: int) -> torch.Tensor:
        """``[B, S]`` -> ``[B, states, tokens, d]``, each state normalised per token."""
        seconds = -(-wave.shape[-1] // SR)
        mel = whisper_log_mel(F.pad(wave.float(), (0, seconds * SR - wave.shape[-1]))).to(self.dtype)
        with torch.autocast(device_type=wave.device.type, enabled=False):
            x = self.tower.embed(mel)
            states = []
            for k, layer in enumerate(self.tower.layers, 1):
                x = layer(x)
                if k in self.layers:
                    states.append(F.layer_norm(x.float(), x.shape[-1:]))
        at = ((torch.arange(tokens, device=wave.device) + 0.5) * 0.125 * TOKENS_PER_SEC - 0.5).clamp(0, x.shape[1] - 1)
        low = at.floor().long()
        high, w = (low + 1).clamp(max=x.shape[1] - 1), (at - low)[None, :, None]
        return torch.stack([s[:, low] * (1 - w) + s[:, high] * w for s in states], dim=1).to(self.dtype)
