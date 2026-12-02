"""Meetings with words: the scenes of :mod:`meeting.scenes`, cut at words (:class:`trackc.scenes.AlignedReader`)."""

from __future__ import annotations

import random
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

import spec
from meeting.bank import Rooms
from meeting.config import MAX_TALKERS, MeetingConfig
from meeting.scenes import VAL_SNRS, draw
from trackc.scenes import AlignedReader
from trackc.text import normalise
from trackc2.config import StreamConfig

STATES = ("silence", "only this talker", "only others", "both")
STATE_SEC = 0.125


def scene_config(cfg: StreamConfig) -> MeetingConfig:
    """The meeting settings that :func:`meeting.scenes.draw` reads."""
    return MeetingConfig(cfg.name, synthetic=cfg.synthetic, train_sec=cfg.seconds, n_talkers=cfg.n_talkers)


def draw_words(rng: random.Random, corpus: Any, rooms: Rooms, cfg: StreamConfig, reader: AlignedReader, *, n_talkers: int,
               overlap: bool, snr_db: float, noisy: bool = True, attempts: int = 50) -> dict[str, Any]:
    """One meeting in which every talker says something, with ``words`` per talker."""
    for _ in range(attempts):
        item = draw(rng, corpus, rooms, scene_config(cfg), seconds=cfg.seconds, n_talkers=n_talkers, twin=False, noisy=noisy,
                    snr_db=snr_db, move=False, overlap=overlap, turn_max=rng.uniform(2.0, 6.0), gain_jitter_db=2.0, make_reader=reader,
                    overlap_sec=cfg.overlap_sec, overlap_turns=cfg.overlap_turns)
        turns = item.pop("turns")
        words = [" ".join(normalise(w) for k, _, _, w in sorted(turns, key=lambda t: t[1]) if k == j and w.strip()) for j in range(n_talkers)]
        if all(words) and item["present"][:n_talkers].all():
            item["words"] = words
            item["mask"] = draw_mask(rng, cfg.m_weights)
            return item
    raise RuntimeError("could not draw a meeting in which everyone speaks")


def draw_mask(rng: random.Random, weights: tuple[float, ...]) -> np.ndarray:
    """Which microphones are given; with C2's weights (one microphone) drawn exactly as C2 drew them.

    >>> int(draw_mask(random.Random(0), (1.0, 0.0, 0.0, 0.0)).sum()), int(draw_mask(random.Random(0), (0.0, 0.0, 0.0, 1.0)).sum())
    (1, 4)
    """
    mask = np.zeros(spec.N_CHANNELS_MAX, dtype=bool)
    if tuple(weights) == (1.0, 0.0, 0.0, 0.0):
        mask[rng.randrange(spec.N_CHANNELS_MAX)] = True
    else:
        m = rng.choices(range(1, spec.N_CHANNELS_MAX + 1), weights=weights)[0]
        mask[rng.sample(range(spec.N_CHANNELS_MAX), m)] = True
    return mask


def with_microphones(mask: np.ndarray, m: int, rng: random.Random) -> np.ndarray:
    """``m`` microphones that include the first one of ``mask`` (so one microphone is the one C2 was validated on).

    >>> with_microphones(np.array([False, False, True, False]), 2, random.Random(0)).nonzero()[0].tolist()
    [1, 2]
    """
    first = int(np.flatnonzero(mask)[0])
    rest = rng.sample([c for c in range(spec.N_CHANNELS_MAX) if c != first], m - 1)
    out = np.zeros_like(mask)
    out[[first, *rest]] = True
    return out



class WordStream(IterableDataset):
    """Endless training meetings; a resumed run draws fresh ones."""

    def __init__(self, cfg: StreamConfig, corpus: Any, bank: str, alignments: Mapping[str, Any], start_step: int = 0) -> None:
        self.cfg, self.corpus, self.bank, self.alignments, self.start = cfg, corpus, bank, alignments, start_step

    def __iter__(self):  # noqa: ANN204
        info = get_worker_info()
        rng = random.Random(f"trackc2:{self.cfg.seed}:{self.start}:{info.id if info else 0}")
        rooms, reader = Rooms(self.bank), AlignedReader(self.alignments)
        while True:
            yield draw_words(rng, self.corpus, rooms, self.cfg, reader, n_talkers=rng.randint(*self.cfg.n_talkers),
                             overlap=rng.random() < self.cfg.overlap_prob, snr_db=rng.uniform(*self.cfg.snr_db),
                             noisy=rng.random() < self.cfg.noise_prob)


class WordSessions(Dataset):
    """Fixed validation meetings, every other one with overlap."""

    def __init__(self, cfg: StreamConfig, corpus: Any, bank: str, alignments: Mapping[str, Any]) -> None:
        self.cfg, self.corpus, self.bank, self.alignments = cfg, corpus, bank, alignments

    def __len__(self) -> int:
        return self.cfg.n_val

    def __getitem__(self, i: int) -> dict[str, Any]:
        rng = random.Random(f"trackc2-val:{i}")
        lo, hi = self.cfg.n_talkers
        item = draw_words(rng, self.corpus, Rooms(self.bank), self.cfg, AlignedReader(self.alignments),
                          n_talkers=lo + (i // 2) % (hi - lo + 1), overlap=i % 2 == 1, snr_db=VAL_SNRS[i % 3])
        item["overlapped"] = i % 2 == 1
        return item


def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Tensors stacked, words kept as lists."""
    out: dict[str, Any] = {"words": [it["words"] for it in items], "overlapped": [it.get("overlapped") for it in items]}
    out.update({k: torch.as_tensor(np.stack([np.asarray(it[k]) for it in items])) for k in items[0] if k not in out})
    return out


def states(activity: torch.Tensor) -> torch.Tensor:
    """``[N, T]`` who speaks -> ``[N, T]`` of :data:`STATES`, seen from each talker.

    >>> states(torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1]], dtype=torch.bool)).tolist()
    [[0, 1, 3, 2], [0, 2, 3, 1]]
    """
    mine = activity.bool()
    others = (mine.sum(0, keepdim=True) - mine.long()) > 0
    return mine.long() + 2 * others.long()


def disturb(activity: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """What a diarizer gets wrong: edges moved, pieces lost, a stretch given to somebody else.  ``[N, T]`` booleans."""
    out = activity.clone().bool()
    N, T = out.shape
    for n in range(N):
        edges = (out[n, 1:] != out[n, :-1]).nonzero().flatten().tolist()
        for e in edges:
            shift = rng.randint(-2, 2)
            a, b = sorted((e + 1, max(0, min(T, e + 1 + shift))))
            out[n, a:b] = out[n, e if shift > 0 else min(e + 1, T - 1)].item()
    for _ in range(rng.randint(0, 2)):
        a = rng.randrange(T)
        out[rng.randrange(N), a : a + rng.randint(2, 8)] = False
    if N > 1 and rng.random() < 0.5:
        a, (i, j) = rng.randrange(T), rng.sample(range(N), 2)
        b = a + rng.randint(4, 16)
        out[[i, j], a:b] = out[[j, i], a:b]
    return out


def to_audio_tokens(state: torch.Tensor, n_tokens: int, step_sec: float = STATE_SEC) -> torch.Tensor:
    """``[N, T]`` states every ``step_sec`` -> ``[N, n_tokens]`` at 13 tokens a second (state at each token's centre).

    >>> to_audio_tokens(torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]), 13).tolist()
    [[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]]
    """
    centre = (torch.arange(n_tokens, device=state.device) + 0.5) / 13
    return state[:, (centre / step_sec).long().clamp(max=state.shape[1] - 1)]


__all__ = ["WordStream", "WordSessions", "collate", "draw_mask", "with_microphones", "states", "disturb", "to_audio_tokens", "MAX_TALKERS"]
