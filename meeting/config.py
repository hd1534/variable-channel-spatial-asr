"""Configuration of a meeting run (plain dataclasses, JSON files in ``configs/meeting``)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import spec

TOKEN_SEC = 0.125
HOP = 250
FRAMES_PER_TOKEN = 8
N_FFT = 512
MAX_TALKERS = 6
MODEL_VERSION = 2
"""Raised whenever the same settings would build another model; runs of an older one are refused."""
NEWER_FIELDS = ("asr", "n_rooms_extra", "noise_root", "point_noise_prob", "point_noise_db", "same_place_prob", "distill", "distill_weight")
DATA_FIELDS_OUTSIDE_FINGERPRINT = ("name", "max_steps", "num_workers", "val_every", "ckpt_every", "log_every")


@dataclass
class MeetingConfig:
    name: str
    # -- data
    synthetic: bool = False
    train_roots: tuple[str, ...] = ("LibriSpeech/train-clean-100", "LibriSpeech/train-clean-360")
    val_root: str = "LibriSpeech/dev-clean"
    n_rooms_train: int = 800
    n_rooms_val: int = 64
    rir_engine: str = "pyroomacoustics"
    train_sec: float = 40.0
    val_sec: float = 60.0
    n_talkers: tuple[int, int] = (2, 6)
    turn_gain_jitter_db: float = 2.0
    """Training only: every turn is this much louder or softer at random, so loudness alone names nobody."""
    turn_max_sec: tuple[float, float] = (1.5, 6.0)
    """Longest turn of a training session, drawn per session.  Short turns make talkers come back
    often; where everyone speaks once, the order in time alone answers "who" and nothing
    about voice or position is learned."""
    overlap_prob: float = 0.3
    """Share of training sessions in which some turns start before the last one ended."""
    noise_prob: float = 0.8
    snr_db: tuple[float, float] = (3.0, 25.0)
    move_prob: float = 0.3
    """Share of training sessions whose talkers speak from a displaced copy of their position per turn."""
    twin_prob: float = 0.0
    similar_prob: float = 0.0
    """Share of sessions whose talkers all have the same sex (training only)."""
    same_place_prob: float = 0.0
    """Share of training sessions whose second talker sits on the first one's seat (another voice, one place).
    Never drawn together with a twin, who would then be told apart by nothing."""
    m_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    n_val: int = 60
    val_seed: int = 7
    num_workers: int = 8
    # -- masking
    voice_span_mask: float = 0.0
    """Share of voice tokens hidden in spans (sessions with two or more microphones)."""
    voice_full_mask_prob: float = 0.0
    clean_prob: float = 0.5
    """Share of training sessions in which nothing is hidden: the condition of inference.  The rates below and
    above apply to the other sessions."""
    drop_phase: float = 0.3
    drop_difference: float = 0.5
    drop_level: float = 0.7
    """How often each kind of raw microphone feature is taken away for a whole session.  The level of every
    microphone holds the voice, so it is also gone wherever the voice is hidden."""
    level_jitter_db: float = 3.0
    """Training only: each microphone gets its own random level and spectral tilt in the features, because a
    phone's gain control and noise reduction change levels in ways the room simulation does not."""
    mic_mask_weight: float = 0.0
    """Weight of telling which delay pattern a microphone that was not given has now, among
    patterns it has while other talkers of the same recording speak."""
    mic_negatives: int = 15
    mic_temperature: float = 0.1
    # -- model
    use_space: bool = True
    use_phase: bool = True
    use_difference: bool = True
    use_level: bool = True
    """Raw microphone features: phase and level differences per band, and each microphone's own level."""
    use_srp: bool = True
    use_voice: bool = True
    n_rooms_extra: int = 0
    """More training rooms (a second bank) for the enlarged run; a multiple of 20."""
    noise_root: str = ""
    """Folder under the data root whose ``.wav`` files are played from a free seat as noise, not as a talker."""
    point_noise_prob: float = 0.4
    point_noise_db: tuple[float, float] = (-20.0, 0.0)
    """Level of those noises against the talkers' average."""
    asr: str = ""
    """``"qwen"`` adds hidden states of the frozen Qwen3-ASR-1.7B encoder to the voice, ``"qwen0.6"`` those of
    Qwen3-ASR-0.6B (the phone model), ``"stub"`` a tiny random encoder for tests."""
    distill: str = ""
    """Training only, from a frozen teacher run given with ``--teacher``: ``"affinity"`` follows the teacher's
    "are these two instants the same talker" on one-microphone sessions (where each instant has one talker);
    ``"queries"`` follows the activity and existence of the teacher's queries, matched one-to-one, everywhere."""
    distill_weight: float = 0.5
    voice: str = "ecapa"
    d_model: int = 256
    d_pair: int = 128
    n_pair_layers: int = 2
    n_space_layers: int = 3
    n_voice_layers: int = 1
    n_fusion_layers: int = 3
    n_decoder_layers: int = 4
    n_heads: int = 8
    n_queries: int = 8
    n_azimuth: int = 36
    n_distance: int = 8
    dropout: float = 0.1
    # -- optimisation
    batch_size: int = 12
    lr: float = 3.0e-4
    weight_decay: float = 0.01
    max_steps: int = 30000
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    val_every: int = 2000
    ckpt_every: int = 500
    log_every: int = 50
    seed: int = 1

    def __post_init__(self) -> None:
        for key in ("train_roots", "n_talkers", "turn_max_sec", "snr_db", "m_weights", "point_noise_db"):
            setattr(self, key, tuple(getattr(self, key)))
        if not (2 <= self.n_talkers[0] <= self.n_talkers[1] <= MAX_TALKERS):
            raise ValueError("n_talkers must lie within 2..6")
        if any(not 0.0 <= p <= 1.0 for p in (self.clean_prob, self.drop_phase, self.drop_difference, self.drop_level)):
            raise ValueError("drop rates are probabilities")
        if self.n_rooms_extra % 20 or self.n_rooms_train % 20 and self.n_rooms_extra:
            raise ValueError("banks are joined by whole shards of 20 rooms")
        if not (self.use_space or self.use_voice):
            raise ValueError("a model needs space or voice")
        if self.asr not in ("", "qwen", "qwen0.6", "stub"):
            raise ValueError(f"unknown asr {self.asr!r}")
        if self.distill not in ("", "affinity", "queries"):
            raise ValueError(f"unknown distill {self.distill!r}")
        if not 0.0 <= self.same_place_prob <= 1.0:
            raise ValueError("same_place_prob is a probability")

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> "MeetingConfig":
        raw = {**json.loads(Path(path).read_text(encoding="utf-8")), **(overrides or {})}
        unknown = set(raw) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}")
        return cls(**raw)

    def fingerprint(self) -> str:
        """Hash of everything that decides what is trained, except how long.

        >>> a = MeetingConfig("a"); b = MeetingConfig("b", max_steps=5); c = MeetingConfig("a", lr=1.0)
        >>> a.fingerprint() == b.fingerprint(), a.fingerprint() == c.fingerprint()
        (True, False)
        """
        defaults = {f.name: f.default for f in dataclasses.fields(self)}
        fields = {k: v for k, v in dataclasses.asdict(self).items() if k not in DATA_FIELDS_OUTSIDE_FINGERPRINT
                  and not (k in NEWER_FIELDS and v == defaults[k])}  # the first runs must keep their fingerprint
        fields["model_version"] = MODEL_VERSION
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


SAMPLES_PER_TOKEN = int(round(TOKEN_SEC * spec.SAMPLE_RATE_HZ))
assert SAMPLES_PER_TOKEN == HOP * FRAMES_PER_TOKEN
