"""Training and validation meetings, drawn on the fly.

Workers decode speech and lay out turns; the room is applied on the training
device by :func:`training.render.render_batch`.  A twin is a second talker who
speaks with the first talker's voice from another position, so only position
separates the two; twins are drawn only for sessions with two or more microphones.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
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
OVERLAP_SEC = (0.3, 2.0)
OVERLAP_TURNS = 0.5
"""Share of turns in an overlapping meeting that start before the last one ended (never more than two at once)."""
SPEAKER_GAIN_DB = 3.0
SWAP_TURN_SEC = 2.0
"""Short turns in seat-swapping sessions: a talker heard once has one seat and one voice, and tells nothing."""
VAL_SNRS = (5.0, 10.0, 20.0)


SILENT_RMS = 1e-4
"""-80 dBFS: below this a piece of a recording holds no speech and another one is read."""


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


def read_noise(rng: random.Random, files: list[str], seconds: float) -> np.ndarray:
    """A piece of a noise recording at unit level, faded at both ends."""
    import soundfile as sf

    path = rng.choice(files)
    info = sf.info(path)
    n = min(info.frames, int(seconds * SR))
    x = sf.read(path, start=rng.randrange(info.frames - n + 1), frames=n, dtype="float32", always_2d=True)[0][:, 0]
    fade = min(400, len(x) // 2)
    if fade:
        x[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        x[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return x / max(float(np.sqrt((x**2).mean())), 1e-4)


def noise_files(folder: str | Path) -> list[str]:
    """The 16 kHz ``.wav`` files under ``folder``."""
    import soundfile as sf

    files = sorted(str(p) for p in Path(folder).rglob("*.wav"))
    if not files:
        raise ValueError(f"no noise recordings under {folder}")
    if sf.info(files[0]).samplerate != SR:
        raise ValueError("noise recordings must have a rate of 16 kHz")
    return files


def sample_mask(rng: random.Random, weights: tuple[float, ...]) -> np.ndarray:
    m = rng.choices(range(1, spec.N_CHANNELS_MAX + 1), weights=weights)[0]
    mask = np.zeros(spec.N_CHANNELS_MAX, dtype=bool)
    mask[rng.sample(range(spec.N_CHANNELS_MAX), m)] = True
    return mask


def draw(rng: random.Random, corpus: Any, rooms: Rooms, cfg: MeetingConfig, *, seconds: float, n_talkers: int,
         twin: bool, noisy: bool, snr_db: float, move: bool, overlap: bool, same_sex: bool = False, turn_max: float = TURN_SEC[1],
         same_place: bool = False, swap: bool = False, gain_jitter_db: float = 0.0, make_reader: Any = None,
         overlap_sec: tuple[float, float] = OVERLAP_SEC, overlap_turns: float = OVERLAP_TURNS,
         noises: list[str] | None = None) -> dict[str, Any]:
    """One meeting as :func:`training.render.render_batch` input plus its labels.

    ``same_place`` puts the second talker on the first one's seat (the opposite of a twin: only the
    voice differs).  ``swap`` draws a seat per turn, whoever speaks: the voice and the place then
    disagree about who is who.  ``activity`` and ``xy`` follow seats, ``voice_activity`` voices.

    ``token_xy`` is where the (last) talker of each token stands, with the displaced copies of a moving
    session; ``xy`` is each seat's average over its own turns.  Every turn reads a fresh utterance, as in the
    evaluation set: the pieces of one recording would carry its room tone and intonation from turn to turn.
    """
    from training.scenes import DRY_RMS, _active_rms, _TalkerReader

    # make_reader (trackc2): readers that cut at words and tell them; a turn is then never cut short,
    # and the result has "turns" of (seat, first sample, last sample, words)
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
    readers = [(make_reader or _TalkerReader)(rng, corpus, u) for u in utts]
    turns_said: list[tuple[int, int, int, str]] = []
    free_at = [0.0] * n_talkers
    ends: list[float] = []
    gains = [10 ** (rng.uniform(-SPEAKER_GAIN_DB, SPEAKER_GAIN_DB) / 20) for _ in range(n_talkers)]
    if twin and same_place:  # nothing may tell these two apart, loudness included
        gains[1] = gains[0]
    n_samples = int(round(seconds * SR))
    dry = np.zeros((MAX_TALKERS, n_samples), dtype=np.float32)
    variant = np.zeros((MAX_TALKERS, n_samples), dtype=np.int8)
    voiced = np.zeros_like(dry) if swap else dry
    order = rng.sample(range(n_talkers), n_talkers)
    spoken = [0] * n_talkers
    placed: list[tuple[int, int, int, int]] = []  # seat, copy, first and last sample
    t, i = rng.uniform(0.2, 1.0), 0
    budget = (seconds - 0.5 - t) / n_talkers - GAP_SEC[1]
    while True:
        # later turns favour whoever has spoken least, so that few talkers are heard only once
        talker = order[i] if i < n_talkers else rng.choices(range(n_talkers), [1.0 / (1 + c) for c in spoken])[0]
        # everyone speaks at least once: the first round is cut short enough to fit the session
        length = rng.uniform(min(TURN_SEC[0], turn_max), min(turn_max, max(TURN_SEC[0] + 0.1, budget)) if i < n_talkers else turn_max)
        t = max(t, free_at[talker])  # nobody talks over themselves
        if t + length > seconds - 0.5:
            break
        for _ in range(20):  # some recordings hold digital silence: scaling it to speech level would overflow
            readers[talker].utt = None
            _, seg = readers[talker].take(length)
            level = _active_rms(seg)
            if level >= SILENT_RMS:
                break
        jitter = 10 ** (rng.uniform(-gain_jitter_db, gain_jitter_db) / 20)
        seg = seg / max(level, SILENT_RMS) * DRY_RMS * gains[talker] * jitter
        a = int(t * SR)
        if make_reader is not None:
            if a + len(seg) > n_samples:
                break
            turns_said.append((talker, a, a + len(seg), readers[talker].last_text))
        b = min(n_samples, a + len(seg))
        free_at[talker] = b / SR + GAP_SEC[0]
        seat = rng.randrange(n_talkers) if swap else talker
        dry[seat, a:b] += seg[: b - a].astype(np.float32)
        if swap:
            voiced[talker, a:b] += seg[: b - a].astype(np.float32)
        copy = rng.randrange(2) if move else 0
        variant[seat, a:b] = copy
        placed.append((seat, copy, a, b))
        spoken[talker] += 1
        end = b / SR
        before = max(ends, default=0.0)
        ends.append(end)
        if overlap and rng.random() < overlap_turns:
            t = max(end - rng.uniform(*overlap_sec), a / SR + 0.5, before)
        else:
            t = max(ends) + rng.uniform(*GAP_SEC)
        i += 1
    meta = rooms.meta[room]
    rir = np.zeros((MAX_TALKERS, *rooms.rirs(room, positions).shape[1:]), dtype=np.float16)
    rir[:n_talkers] = rooms.rirs(room, positions)
    xy = np.zeros((MAX_TALKERS, 2), dtype=np.float32)
    for j, p in enumerate(positions):
        turns = [(c, b - a) for seat, c, a, b in placed if seat == j] or [(0, 1)]
        xy[j] = np.average([meta["xy_m"][p][c] for c, _ in turns], axis=0, weights=[n for _, n in turns])
    activity = token_activity(dry)
    seat_xy = np.zeros((*activity.shape, 2), dtype=np.float32)
    for seat, c, a, b in placed:
        seat_xy[seat, a // SAMPLES_PER_TOKEN : -(-b // SAMPLES_PER_TOKEN)] = meta["xy_m"][positions[seat]][c]
    token_xy = seat_xy[activity.argmax(0), np.arange(activity.shape[1])]  # of whoever is heard, also near an overlap
    present = activity.any(1)
    if noises:  # a row of its own, so that six talkers do not mean "no noise"
        dry, variant, rir = (np.concatenate([a, np.zeros_like(a[:1])]) for a in (dry, variant, rir))
    if noises and rng.random() < cfg.point_noise_prob:  # sound from a seat, but nobody's voice
        free = [p for p in range(N_POSITIONS) if p not in positions]
        rir[MAX_TALKERS] = rooms.rirs(room, [rng.choice(free)])[0]
        for _ in range(rng.randint(1, 4)):
            burst = read_noise(rng, noises, rng.uniform(1.0, 8.0))
            a = rng.randrange(max(1, n_samples - len(burst)))
            b = min(n_samples, a + len(burst))
            dry[MAX_TALKERS, a:b] += burst[: b - a] * DRY_RMS * 10 ** (rng.uniform(*cfg.point_noise_db) / 20)
    said = {} if make_reader is None else {"turns": turns_said}
    return {**said, "dry": dry, "variant": variant, "rir": rir,
            "target_rms": np.float32(10 ** (rng.uniform(*simulate.SESSION_GAIN_DBFS_RANGE) / 20)),
            "channel_gain": np.asarray([10 ** (rng.uniform(-simulate.CHANNEL_GAIN_MISMATCH_DB,
                                                           simulate.CHANNEL_GAIN_MISMATCH_DB) / 20)
                                        for _ in range(spec.N_CHANNELS_MAX)], dtype=np.float32),
            "snr_db": np.float32(snr_db if noisy else math.nan), "noise_seed": np.int64(rng.getrandbits(31)),
            "mic_xy": np.asarray(meta["mic_xy_m"], dtype=np.float32), "activity": activity, "present": present, "xy": xy,
            "token_xy": token_xy,
            "voice_activity": token_activity(voiced) if swap else activity}


class TrainStream(IterableDataset):
    """Endless training meetings; a resumed run draws fresh ones."""

    def __init__(self, cfg: MeetingConfig, corpus: Any, bank: str | list[str], start_step: int = 0, noises: list[str] | None = None) -> None:
        self.cfg, self.corpus, self.bank, self.start, self.noises = cfg, corpus, bank, start_step, noises

    def __iter__(self):  # noqa: ANN204
        info = get_worker_info()
        return self.items(info.id if info else 0)

    def items(self, worker: int):  # noqa: ANN201
        """What loader worker ``worker`` yields, in order (:mod:`meeting.export` writes these to disk)."""
        rng = random.Random(f"meeting:{self.cfg.seed}:{self.start}:{worker}")
        rooms = Rooms(self.bank)
        cfg = self.cfg
        while True:
            mask = sample_mask(rng, cfg.m_weights)
            n = rng.randint(*cfg.n_talkers)
            # drawn in this order, so that a run without same_place draws the very sessions it drew before
            twin = mask.sum() >= 2 and rng.random() < cfg.twin_prob
            noisy, snr_db, move = rng.random() < cfg.noise_prob, rng.uniform(*cfg.snr_db), rng.random() < cfg.move_prob
            overlap, same_sex, turn_max = rng.random() < cfg.overlap_prob, rng.random() < cfg.similar_prob, rng.uniform(*cfg.turn_max_sec)
            same_place = cfg.same_place_prob > 0 and not twin and rng.random() < cfg.same_place_prob
            item = draw(rng, self.corpus, rooms, cfg, seconds=cfg.train_sec, n_talkers=n, twin=twin, noisy=noisy, snr_db=snr_db,
                        move=move, overlap=overlap, same_sex=same_sex, turn_max=turn_max, same_place=same_place,
                        gain_jitter_db=cfg.turn_gain_jitter_db, noises=self.noises)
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
                    twin=self.twin, noisy=True, snr_db=VAL_SNRS[(i // 5) % 3], move=False, overlap=self.overlap, same_place=self.same_place, swap=self.swap,
                    turn_max=SWAP_TURN_SEC if self.swap else TURN_SEC[1])
        item["mask"] = np.ones(spec.N_CHANNELS_MAX, dtype=bool)
        return item


def collate(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(np.stack([np.asarray(it[k]) for it in items])) for k in items[0]}
