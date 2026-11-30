"""Training and validation meetings, drawn on the fly.

Workers decode speech and lay out turns; the room is applied on the training
device by :func:`training.render.render_batch`.  A twin is a second talker who
speaks with the first talker's voice from another position, so only position
separates the two; twins are drawn only for sessions with two or more microphones.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

import simulate
import spec
from meeting.bank import N_POSITIONS, Rooms
from meeting.config import MAX_TALKERS, SAMPLES_PER_TOKEN, MeetingConfig

SR = spec.SAMPLE_RATE_HZ
TURN_SEC = (1.0, 6.0)
GAP_SEC = (0.2, 0.9)
OVERLAP_SEC = (0.2, 1.2)
SPEAKER_GAIN_DB = 3.0
VAL_SNRS = (5.0, 10.0, 20.0)


def token_activity(dry: np.ndarray) -> np.ndarray:
    """``[N, S]`` dry talkers -> ``[N, tokens]`` speech activity (the ``spec`` level rule per token).

    >>> dry = np.zeros((2, 4000), dtype=np.float32); dry[0, :2000] = 0.1; dry[1, 2000:] = 0.1
    >>> token_activity(dry).tolist()
    [[True, False], [False, True]]
    """
    k = dry.shape[1] // SAMPLES_PER_TOKEN
    rms = np.sqrt((dry[:, : k * SAMPLES_PER_TOKEN].astype(np.float64).reshape(len(dry), k, -1) ** 2).mean(-1))
    out = np.zeros_like(rms, dtype=bool)
    for j, r in enumerate(rms):
        if (r > 0).any():
            out[j] = r > np.percentile(r[r > 0], spec.VAD_REF_PERCENTILE) * 10 ** (spec.VAD_REL_THRESHOLD_DB / 20)
    return out


def sample_mask(rng: random.Random, weights: tuple[float, ...]) -> np.ndarray:
    m = rng.choices(range(1, spec.N_CHANNELS_MAX + 1), weights=weights)[0]
    mask = np.zeros(spec.N_CHANNELS_MAX, dtype=bool)
    mask[rng.sample(range(spec.N_CHANNELS_MAX), m)] = True
    return mask


def draw(rng: random.Random, corpus: Any, rooms: Rooms, cfg: MeetingConfig, *, seconds: float, n_talkers: int,
         twin: bool, noisy: bool, snr_db: float, move: bool, overlap: bool, same_sex: bool = False, turn_max: float = TURN_SEC[1],
         same_place: bool = False, swap: bool = False) -> dict[str, Any]:
    """One meeting as :func:`training.render.render_batch` input plus its labels.

    ``same_place`` puts the second talker on the first one's seat (the opposite of a twin: only the
    voice differs).  ``swap`` draws a seat per turn, whoever speaks: the voice and the place then
    disagree about who is who.  ``activity`` and ``xy`` follow seats, ``voice_activity`` voices.
    """
    from training.scenes import DRY_RMS, _active_rms, _TalkerReader

    room = rng.randrange(len(rooms))
    positions = rng.sample(range(N_POSITIONS), n_talkers)
    if same_place:
        positions[1] = positions[0]
    pool = list(corpus.speakers)
    if same_sex and corpus.sex:
        sex = rng.choice(["F", "M"])
        chosen = [s for s in pool if corpus.sex.get(s) == sex]
        pool = chosen if len(chosen) >= n_talkers else pool
    voices = rng.sample(pool, n_talkers - 1 if twin else n_talkers)
    if twin:
        voices = [voices[0], voices[0], *voices[1:]]
    utts = [list(corpus.by_speaker[v]) for v in voices]
    if twin:
        rng.shuffle(utts[0])
        half = max(1, len(utts[0]) // 2)
        utts[0], utts[1] = utts[0][:half], utts[0][half:] or utts[0][:half]
    readers = [_TalkerReader(rng, corpus, u) for u in utts]
    gains = [10 ** (rng.uniform(-SPEAKER_GAIN_DB, SPEAKER_GAIN_DB) / 20) for _ in range(n_talkers)]
    n_samples = int(round(seconds * SR))
    dry = np.zeros((MAX_TALKERS, n_samples), dtype=np.float32)
    variant = np.zeros((MAX_TALKERS, n_samples), dtype=np.int8)
    voiced = np.zeros_like(dry) if swap else dry
    order = rng.sample(range(n_talkers), n_talkers)
    t, last, i = rng.uniform(0.2, 1.0), -1, 0
    budget = (seconds - 0.5 - t) / n_talkers - GAP_SEC[1]
    while True:
        talker = order[i] if i < n_talkers else rng.randrange(n_talkers)
        # everyone speaks at least once: the first round is cut short enough to fit the session
        length = rng.uniform(min(TURN_SEC[0], turn_max), min(turn_max, max(TURN_SEC[0] + 0.1, budget)) if i < n_talkers else turn_max)
        if t + length > seconds - 0.5:
            break
        _, seg = readers[talker].take(length)
        seg = seg / _active_rms(seg) * DRY_RMS * gains[talker]
        a = int(t * SR)
        b = min(n_samples, a + len(seg))
        seat = rng.randrange(n_talkers) if swap else talker
        dry[seat, a:b] += seg[: b - a].astype(np.float32)
        if swap:
            voiced[talker, a:b] += seg[: b - a].astype(np.float32)
        if move:
            variant[seat, a:b] = rng.randrange(2)
        end = b / SR
        if overlap and i + 1 >= n_talkers and rng.random() < 0.4 and talker != last:
            t = max(end - rng.uniform(*OVERLAP_SEC), a / SR + 0.5)
        else:
            t = end + rng.uniform(*GAP_SEC)
        last, i = talker, i + 1
    meta = rooms.meta[room]
    rir = np.zeros((MAX_TALKERS, *rooms.rirs(room, positions).shape[1:]), dtype=np.float16)
    rir[:n_talkers] = rooms.rirs(room, positions)
    xy = np.zeros((MAX_TALKERS, 2), dtype=np.float32)
    for j, p in enumerate(positions):
        xy[j] = meta["xy_m"][p][0]
    activity = token_activity(dry)
    present = activity.any(1)
    return {"dry": dry, "variant": variant, "rir": rir,
            "target_rms": np.float32(10 ** (rng.uniform(*simulate.SESSION_GAIN_DBFS_RANGE) / 20)),
            "channel_gain": np.asarray([10 ** (rng.uniform(-simulate.CHANNEL_GAIN_MISMATCH_DB,
                                                           simulate.CHANNEL_GAIN_MISMATCH_DB) / 20)
                                        for _ in range(spec.N_CHANNELS_MAX)], dtype=np.float32),
            "snr_db": np.float32(snr_db if noisy else math.nan), "noise_seed": np.int64(rng.getrandbits(31)),
            "mic_xy": np.asarray(meta["mic_xy_m"], dtype=np.float32), "activity": activity, "present": present, "xy": xy,
            "voice_activity": token_activity(voiced) if swap else activity}


class TrainStream(IterableDataset):
    """Endless training meetings; a resumed run draws fresh ones."""

    def __init__(self, cfg: MeetingConfig, corpus: Any, bank: str, start_step: int = 0) -> None:
        self.cfg, self.corpus, self.bank, self.start = cfg, corpus, bank, start_step

    def __iter__(self):  # noqa: ANN204
        info = get_worker_info()
        rng = random.Random(f"meeting:{self.cfg.seed}:{self.start}:{info.id if info else 0}")
        rooms = Rooms(self.bank)
        cfg = self.cfg
        while True:
            mask = sample_mask(rng, cfg.m_weights)
            n = rng.randint(*cfg.n_talkers)
            item = draw(rng, self.corpus, rooms, cfg, seconds=cfg.train_sec, n_talkers=n,
                        twin=mask.sum() >= 2 and rng.random() < cfg.twin_prob, noisy=rng.random() < cfg.noise_prob,
                        snr_db=rng.uniform(*cfg.snr_db), move=rng.random() < cfg.move_prob,
                        overlap=rng.random() < cfg.overlap_prob, same_sex=rng.random() < cfg.similar_prob,
                        turn_max=rng.uniform(*cfg.turn_max_sec))
            item["mask"] = mask
            item["dry"] = item["dry"].astype(np.float16)  # half the bytes to move; the render is float32
            yield item


class ValSessions(Dataset):
    """Fixed still meetings: the same sessions for every run and every microphone subset."""

    same_place = swap = False

    def __init__(self, cfg: MeetingConfig, corpus: Any, bank: str, twin: bool, overlap: bool = False,
                 seed_shift: int = 0, same_place: bool = False, swap: bool = False) -> None:
        self.same_place, self.swap = same_place, swap
        self.cfg, self.corpus, self.bank, self.twin = cfg, corpus, bank, twin
        self.overlap, self.seed = overlap, cfg.val_seed + seed_shift
        self.rooms: Rooms | None = None

    def __len__(self) -> int:
        return self.cfg.n_val

    def __getitem__(self, i: int) -> dict[str, Any]:
        if self.rooms is None:
            self.rooms = Rooms(self.bank)
        rng = random.Random(f"meeting-val:{self.seed}:{self.twin}:{i}" + (":place" if self.same_place else ":swap" if self.swap else ""))
        lo, hi = self.cfg.n_talkers
        item = draw(rng, self.corpus, self.rooms, self.cfg, seconds=self.cfg.val_sec, n_talkers=lo + i % (hi - lo + 1),
                    twin=self.twin, noisy=True, snr_db=VAL_SNRS[(i // 5) % 3], move=False, overlap=self.overlap, same_place=self.same_place, swap=self.swap)
        item["mask"] = np.ones(spec.N_CHANNELS_MAX, dtype=bool)
        return item


def collate(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(np.stack([np.asarray(it[k]) for it in items])) for k in items[0]}
