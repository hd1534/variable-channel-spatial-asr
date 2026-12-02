"""Configuration of a Track C2/C3 run."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OUTSIDE_FINGERPRINT = ("name", "max_steps", "num_workers", "val_every", "ckpt_every", "log_every", "n_val", "max_new_tokens", "pair_from")
NEWER_FIELDS = ("space_layers", "enroll_layers", "d_pair", "d_space", "m_weights", "val_ms", "freeze_base")
"""C4's settings: left out of the fingerprint at their defaults, so that C2 and C3 keep theirs."""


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
    space_layers: tuple[int, ...] = ()
    """C4: before which of the last encoder layers (1 to ``fddt_layers``) each row reads the microphone pairs, beside its talker's own pattern."""
    enroll_layers: tuple[int, ...] = ()
    """C4: before which of them each row reads the shared encoder tokens where its talker speaks (alone or not)."""
    d_pair: int = 128
    """Width of the pair tokens of the ``meeting`` run in ``pair_from``."""
    d_space: int = 256
    pair_from: str = ""
    """``best.pt`` of the ``meeting`` run whose pair encoder (frozen) makes the pair tokens."""
    m_weights: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """How often 1, 2, 3 or 4 microphones are given in training.  C2 and C3 read one."""
    val_ms: tuple[int, ...] = ()
    """Validate with these numbers of microphones (one: the microphone C2 was validated on; more: it and others); empty: as drawn."""
    freeze_base: bool = False
    """Train only C4's new parts."""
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
        for key in ("train_roots", "n_talkers", "snr_db", "mix_layers", "overlap_sec", "space_layers", "enroll_layers", "m_weights", "val_ms"):
            setattr(self, key, tuple(getattr(self, key)))
        if any(not 1 <= k <= self.fddt_layers for k in self.mix_layers + self.space_layers + self.enroll_layers):
            raise ValueError("mix_layers, space_layers and enroll_layers count the last fddt_layers encoder layers")
        if len(self.m_weights) != 4 or min(self.m_weights) < 0 or sum(self.m_weights) <= 0:
            raise ValueError("m_weights are four weights of 1 to 4 microphones")
        if any(not 1 <= m <= 4 for m in self.val_ms):
            raise ValueError("val_ms are numbers of microphones")

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> "StreamConfig":
        raw = {**json.loads(Path(path).read_text(encoding="utf-8")), **(overrides or {})}
        unknown = set(raw) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}")
        return cls(**raw)

    @property
    def spatial(self) -> bool:
        return bool(self.space_layers)

    def fingerprint(self) -> str:
        """Hash of what decides what is trained; C4's settings count only when they differ from their defaults.

        >>> a, b = StreamConfig("a"), StreamConfig("b", max_steps=5, pair_from="x")
        >>> a.fingerprint() == b.fingerprint(), a.fingerprint() == StreamConfig("a", space_layers=(1,)).fingerprint()
        (True, False)
        """
        defaults = {f.name: f.default for f in dataclasses.fields(self)}
        fields = {k: v for k, v in dataclasses.asdict(self).items() if k not in OUTSIDE_FINGERPRINT
                  and not (k in NEWER_FIELDS and v == defaults[k])}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
