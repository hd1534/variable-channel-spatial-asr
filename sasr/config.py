"""Configuration for the 3x2 Multi-Backbone Spatial-ASR (SASR) suite."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BACKBONES = ("parakeet_0.6b", "cohere_nano", "moonshine_base", "sep_only", "stub_mel", "stub_wave")
MODES = ("turn", "full")
OUTSIDE_FINGERPRINT = (
    "name",
    "max_steps",
    "num_workers",
    "val_every",
    "ckpt_every",
    "log_every",
    "n_val",
    "max_new_tokens",
)


@dataclass
class SasrConfig:
    name: str
    backbone: str = "cohere_nano"
    """ASR backbone: ``parakeet_0.6b``, ``cohere_nano``, ``moonshine_base``, ``sep_only``, or test stubs."""
    mode: str = "turn"
    """``turn`` crops around each talker's active turns; ``full`` runs the entire session per talker, in windows of
    at most ``full_max_sec`` cut where that talker is silent."""
    model_id: str = ""
    """Optional Hugging Face / NeMo model identifier override."""
    language: str = "en"
    """Target transcription language (e.g. ``en``; ``ko`` for zero-shot demo on multilingual backbones)."""

    # Data & synthetic meeting mixture settings
    synthetic: bool = False
    train_roots: tuple[str, ...] = ("LibriSpeech/train-clean-100", "LibriSpeech/train-clean-360")
    val_root: str = "LibriSpeech/dev-clean"
    n_rooms_train: int = 800
    n_rooms_val: int = 64
    rir_engine: str = "pyroomacoustics"
    seconds: float = 40.0
    n_talkers: tuple[int, int] = (2, 6)
    m_weights: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
    val_ms: tuple[int, ...] = (1, 2, 3, 4)
    overlap_prob: float = 0.75
    overlap_turns: float = 0.8
    overlap_sec: tuple[float, float] = (0.5, 2.5)
    twin_prob: float = 0.15
    same_place_prob: float = 0.15
    noise_prob: float = 0.8
    snr_db: tuple[float, float] = (3.0, 25.0)
    disturb_prob: float = 0.5
    early_rir_ms: float = 50.0
    """Direct path + early reflections window (ms) for dereverberated clean separation targets."""

    # Turn-mode windowing
    turn_merge_gap_sec: float = 0.6
    turn_pad_sec: float = 0.35
    turn_max_sec: float = 20.0
    full_max_sec: float = 30.0
    """Longest ``full``-mode window handed to an ASR backbone.  Moonshine is trained on clips up to 30 s and the
    Cohere extractor splits anything longer; 0 keeps the session whole.  The separator-only run is never split."""

    max_row_frames: int = 8000
    """Training only: most separator input a micro-batch may hold on a GPU with 22 GiB of memory, counted as rows x
    frames of the longest row (10 ms frames, so 8000 is 80 s of row audio).  Training scales this number by the
    memory of the GPU it runs on (``sasr.train.row_budget``), so an 80 GiB card takes about 29000.  Measured on a
    22 GiB L4 at 8000: the separator alone peaked at 6.9 GB and the heaviest joint run (Parakeet, ``full``) at
    19.8 GB of 23.7 GB.  Rows over the budget are dropped at random for that step; 0 keeps every row.  Validation
    and scoring are never capped."""

    # Spatial-Voice Separator architecture
    d_sep: int = 96
    n_sep_blocks: int = 2
    n_subbands: int = 64
    use_space: bool = True
    use_voice_film: bool = True
    use_spatial_stem: bool = True

    # Backbone adaptation
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    freeze_decoder: bool = False
    """Allow lightweight decoder/joint LoRA by default so PnC models adapt cleanly to lowercase unpunctuated targets."""
    freeze_asr: bool = False
    """When True, only trains the SpatialVoiceSeparator (or stem) while keeping backbone weights fixed."""

    # Multi-task loss weights
    asr_weight: float = 1.0
    sep_overlap_weight: float = 0.45
    sep_solo_weight: float = 0.15
    sep_mute_weight: float = 0.20

    # Optimisation
    lr_sep: float = 3e-4
    lr_asr: float = 1e-4
    weight_decay: float = 0.01
    batch_size: int = 2
    grad_accum: int = 2
    max_steps: int = 6000
    warmup_steps: int = 250
    grad_clip: float = 1.0
    max_new_tokens: int = 448
    val_every: int = 500
    n_val: int = 12
    ckpt_every: int = 200
    log_every: int = 10
    num_workers: int = 4
    seed: int = 1

    def __post_init__(self) -> None:
        for key in ("train_roots", "n_talkers", "m_weights", "val_ms", "overlap_sec", "snr_db"):
            setattr(self, key, tuple(getattr(self, key)))
        if self.backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {self.backbone!r}; expected one of {BACKBONES}")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of {MODES}")
        if len(self.m_weights) != 4 or min(self.m_weights) < 0 or sum(self.m_weights) <= 0:
            raise ValueError("m_weights must be 4 non-negative numbers with positive sum")
        if any(not 1 <= m <= 4 for m in self.val_ms):
            raise ValueError("val_ms entries must be between 1 and 4")
        if 0 < self.full_max_sec <= 10.0:
            raise ValueError("full_max_sec must be 0 (no split) or more than 10 seconds")

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> "SasrConfig":
        raw = {**json.loads(Path(path).read_text(encoding="utf-8")), **(overrides or {})}
        unknown = set(raw) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown SasrConfig settings {sorted(unknown)}")
        return cls(**raw)

    def default_model_id(self) -> str:
        if self.model_id:
            return self.model_id
        return {
            "parakeet_0.6b": "nvidia/parakeet-tdt-0.6b-v2",
            "cohere_nano": "CohereLabs/cohere-transcribe-2.0-nano",
            "moonshine_base": "UsefulSensors/moonshine-base",
            "sep_only": "none",
            "stub_mel": "stub_mel",
            "stub_wave": "stub_wave",
        }[self.backbone]

    def fingerprint(self) -> str:
        """Stable 16-hex configuration digest excluding runtime/logging knobs.

        >>> a = SasrConfig("run_a", backbone="moonshine_base", mode="turn", max_steps=100)
        >>> b = SasrConfig("run_b", backbone="moonshine_base", mode="turn", max_steps=6000)
        >>> a.fingerprint() == b.fingerprint()
        True
        >>> a.fingerprint() == SasrConfig("run_a", backbone="moonshine_base", mode="full").fingerprint()
        False
        """
        fields = {k: v for k, v in dataclasses.asdict(self).items() if k not in OUTSIDE_FINGERPRINT}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
