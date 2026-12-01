"""Configuration of a Track C2/C3 run."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OUTSIDE_FINGERPRINT = ("name", "max_steps", "num_workers", "val_every", "ckpt_every", "log_every", "n_val", "max_new_tokens")


@dataclass
class StreamConfig:
    name: str
    synthetic: bool = False
    train_roots: tuple[str, ...] = ("LibriSpeech/train-clean-100", "LibriSpeech/train-clean-360")
    val_root: str = "LibriSpeech/dev-clean"
    n_rooms_train: int = 800
    n_rooms_val: int = 64
    rir_engine: str = "pyroomacoustics"
    seconds: float = 40.0
    n_talkers: tuple[int, int] = (2, 6)
    overlap_prob: float = 0.7
    overlap_turns: float = 0.8
    overlap_sec: tuple[float, float] = (0.5, 2.5)
    noise_prob: float = 0.8
    snr_db: tuple[float, float] = (3.0, 25.0)
    disturb_prob: float = 0.5
    """Share of training meetings whose talker states carry a diarizer's mistakes."""
    mix_layers: tuple[int, ...] = ()
    """C3: after which of the last encoder layers (1 to ``fddt_layers``) the streams of one meeting attend to each other."""
    d_mix: int = 256
    fddt_layers: int = 6
    """State-dependent scale and shift before the last encoder layers and after the projection; those layers also have LoRA."""
    encoder_lora_r: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    state_weight: float = 0.2
    """Weight of telling the true states from the decoder's last hidden state at the audio tokens."""
    lr: float = 1e-4
    lr_new: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 2
    """Meetings; each gives one row per talker."""
    grad_accum: int = 2
    max_steps: int = 6000
    warmup_steps: int = 200
    grad_clip: float = 1.0
    max_new_tokens: int = 400
    val_every: int = 500
    n_val: int = 24
    ckpt_every: int = 100
    log_every: int = 10
    num_workers: int = 8
    seed: int = 1

    def __post_init__(self) -> None:
        for key in ("train_roots", "n_talkers", "snr_db", "mix_layers", "overlap_sec"):
            setattr(self, key, tuple(getattr(self, key)))
        if any(not 1 <= k <= self.fddt_layers for k in self.mix_layers):
            raise ValueError("mix_layers count the last fddt_layers encoder layers")

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> "StreamConfig":
        raw = {**json.loads(Path(path).read_text(encoding="utf-8")), **(overrides or {})}
        unknown = set(raw) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}")
        return cls(**raw)

    def fingerprint(self) -> str:
        fields = {k: v for k, v in dataclasses.asdict(self).items() if k not in OUTSIDE_FINGERPRINT}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
