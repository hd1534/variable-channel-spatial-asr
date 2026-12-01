"""Rooms with eight talker positions for training and validation meetings.

The two-talker bank (:mod:`training.rirbank`) holds four positions per room; a
meeting needs six.  Arrays, room sizes and the simulator are the same.  Every
position has a displaced copy, for the sessions in which talkers move.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import simulate
import spec

N_POSITIONS = 8
N_COPIES = 2
RIR_SEC = 0.6
DISTANCE_M = (0.5, 3.5)
MIN_AZIMUTH_GAP_DEG = 12.0
JITTER_M = (0.10, 0.50)
RT60_SEC = (0.15, 0.8)
SHARD = 20
VERSION = 1


@dataclass(frozen=True)
class MeetingBank:
    seed: int
    n_rooms: int
    engine: str

    @property
    def dirname(self) -> str:
        return f"meetingbank_v{VERSION}_{self.engine}_s{self.seed}_n{self.n_rooms}"


def _build_room(args: tuple[MeetingBank, int]) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    import make_eval_t2 as t2
    from training.rirbank import _rirs_pyroomacoustics_multi

    bank, index = args
    rng = random.Random(f"{bank.seed}:meeting-room:{index}")
    while True:
        geometry = simulate.make_mic_array(rng)
        azimuths: list[float] = []
        while len(azimuths) < N_POSITIONS:
            az = rng.uniform(-180.0, 180.0)
            if all(abs((az - o + 180.0) % 360.0 - 180.0) >= MIN_AZIMUTH_GAP_DEG for o in azimuths):
                azimuths.append(az)
        base = [t2._polar(az, math.exp(rng.uniform(math.log(DISTANCE_M[0]), math.log(DISTANCE_M[1])))) for az in azimuths]
        try:
            dims, center = simulate._fit_room_to_block(rng, geometry,
                                                       {f"p{i}": t2._placement(f"p{i}", f"p{i}", *b) for i, b in enumerate(base)})
            break
        except ValueError:
            continue
    rt60 = rng.uniform(*RT60_SEC)
    xy: list[list[tuple[float, float]]] = []
    for x, y in base:
        copies = [(x, y)]
        for _ in range(N_COPIES - 1):
            for _ in range(100):
                r, a = rng.uniform(*JITTER_M), rng.uniform(0.0, 2.0 * math.pi)
                cx, cy = x + r * math.cos(a), y + r * math.sin(a)
                if (math.hypot(cx, cy) >= 0.4 and 0.2 <= center[0] + cx <= dims[0] - 0.2
                        and 0.2 <= center[1] + cy <= dims[1] - 0.2):
                    break
            else:
                cx, cy = x, y
            copies.append((cx, cy))
        xy.append(copies)
    sources = {f"p{i}v{v}": _loose_placement(f"p{i}v{v}", *c) for i, copies in enumerate(xy) for v, c in enumerate(copies)}
    block = simulate.RoomBlock(f"meeting_{index:05d}", dims, center, geometry, sources, {"requested": rt60})
    keys = list(sources)
    if bank.engine == "pyroomacoustics":
        flat = _rirs_pyroomacoustics_multi(block, rt60, keys)
    else:
        flat = [simulate._rirs_fallback_ism(block, k, rt60, spec.SAMPLE_RATE_HZ)[0] for k in keys]
    taps = int(RIR_SEC * spec.SAMPLE_RATE_HZ)
    out = np.zeros((N_POSITIONS, N_COPIES, spec.N_CHANNELS_MAX, taps), dtype=np.float16)
    for k, mics in enumerate(flat):
        for m, h in enumerate(mics):
            n = min(taps, len(h))
            out[k // N_COPIES, k % N_COPIES, m, :n] = np.asarray(h[:n])
    return out, {"mic_xy_m": [list(p) for p in geometry.positions_xy], "xy_m": xy, "rt60_s": rt60}


def _loose_placement(key: str, x: float, y: float) -> simulate.SourcePlacement:
    """A position whose distance may fall just outside the official evaluated range."""
    az = math.degrees(math.atan2(y, x))
    az = az - 360.0 if az >= 180.0 else az
    return simulate.SourcePlacement(key, key, az, math.hypot(x, y), 0, 0)


def _worker() -> None:
    try:
        import pyroomacoustics as pra

        pra.constants.set("num_threads", 1)
    except ImportError:  # pragma: no cover - fallback engine
        pass


def build(bank: MeetingBank, root: Path, workers: int = 0, log=print) -> Path:  # noqa: ANN001
    """Build the missing shards (each written whole, then renamed) and return the bank's directory."""
    import numpy as np

    folder = Path(root) / bank.dirname
    folder.mkdir(parents=True, exist_ok=True)
    if bank.engine == "pyroomacoustics":
        _check_version(folder)
    todo = [s for s in range(math.ceil(bank.n_rooms / SHARD)) if not _shard_ok(folder, bank, s)]
    if todo:
        import multiprocessing as mp

        log(f"[meeting bank] building {len(todo)} shards of {SHARD} rooms in {folder}")
        with mp.get_context("spawn").Pool(workers or os.cpu_count() or 1, initializer=_worker) as pool:
            for s in todo:
                rooms = range(s * SHARD, min(bank.n_rooms, (s + 1) * SHARD))
                results = pool.map(_build_room, [(bank, i) for i in rooms])
                (folder / f"rooms_{s:04d}.json").write_text(json.dumps([m for _, m in results]), encoding="utf-8")
                tmp = folder / f"rirs_{s:04d}.{os.getpid()}.tmp.npy"
                np.save(tmp, np.stack([r for r, _ in results]))
                os.replace(tmp, folder / f"rirs_{s:04d}.npy")
                log(f"[meeting bank] {min(bank.n_rooms, (s + 1) * SHARD)}/{bank.n_rooms} rooms")
    return folder


def _check_version(folder: Path) -> None:
    """Refuse to mix shards made by different simulator versions."""
    try:
        import pyroomacoustics

        version = pyroomacoustics.__version__
    except ImportError:
        return  # nothing can be built; a finished bank needs no simulator
    path = folder / "bank.json"
    known = json.loads(path.read_text(encoding="utf-8")).get("pyroomacoustics") if path.is_file() else None
    if known is not None and known != version:
        raise ValueError(f"{folder} was built with pyroomacoustics {known}, this is {version}")
    path.write_text(json.dumps({"pyroomacoustics": version}), encoding="utf-8")


def _shard_ok(folder: Path, bank: MeetingBank, s: int) -> bool:
    import numpy as np

    n = min(bank.n_rooms, (s + 1) * SHARD) - s * SHARD
    try:
        shape = np.load(folder / f"rirs_{s:04d}.npy", mmap_mode="r").shape
        return shape[0] == n and len(json.loads((folder / f"rooms_{s:04d}.json").read_text())) == n
    except (OSError, ValueError):
        return False


class Rooms:
    """Memory-mapped access to a finished bank, or to several (all but the last in whole shards)."""

    def __init__(self, folder: str | Path | list[str]) -> None:
        import numpy as np

        self.meta: list[dict[str, Any]] = []
        self.arrays = []
        for path in [p for f in (folder if isinstance(folder, list) else [folder]) for p in sorted(Path(f).glob("rooms_*.json"))]:
            self.meta += json.loads(path.read_text(encoding="utf-8"))
            self.arrays.append(np.load(path.parent / path.name.replace("rooms_", "rirs_").replace(".json", ".npy"), mmap_mode="r"))

    def __len__(self) -> int:
        return len(self.meta)

    def rirs(self, room: int, positions: list[int]):  # noqa: ANN201
        """``[len(positions), copies, 4, taps]`` float16."""
        import numpy as np

        return np.asarray(self.arrays[room // SHARD][room % SHARD][positions])
