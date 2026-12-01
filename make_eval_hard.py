#!/usr/bin/env python3
"""Meetings of 2-6 still talkers whose voices can be hard to tell apart (``full_audio``, not official).

Usage::

    python3 make_eval_hard.py --out data/eval-hard --librispeech-root <LibriSpeech test-clean root>
    python3 make_eval_hard.py --out <scratch> --synthetic --rir-engine fallback_ism --n-sessions 5 --workers 1

Separate from the official two-talker, 20 s contract of ``spec.py``: sessions last
60 s, hold 2, 3, 4, 5 or 6 talkers (evenly), nobody moves, one person speaks at a
time (except in ``overlap``), and every turn is one whole utterance, so each reference transcript is exact.
Score with ``eval_hard.py``.

Rooms, arrays, positions, the order in which talkers are called and the noise level
come from the seed alone and are the *same* for every pair type (the number and
timing of turns follow the utterances, which differ):

``easy``     different people;
``similar``  everyone has the same sex, and the others are the people whose ECAPA
             embeddings are closest to the first talker's;
``twin``     the first two talkers are the *same* recorded person at two positions,
             saying different utterances; the others are different people.

``together``  the first two talkers are different people on the *same* seat (two remote
             participants on one loudspeaker, say): only the voice separates them.

``overlap``   the people and utterances of ``easy``, but many turns start before the last one ended
             (never more than two at once).

Every pair type is written clean and with diffuse pink noise (5, 10 or 20 dB):
``<out>-<pair>-clean`` and ``<out>-<pair>-noisy``.  Positions are 0.5-3 m from the
array and at least 20 degrees apart.  An utterance is never used twice in a session.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, "") and str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_eval_t2 as t2  # noqa: E402
import simulate  # noqa: E402
import spec  # noqa: E402

PAIRS = ("easy", "similar", "twin", "together", "overlap")
NOISES = ("clean", "noisy")
TALKER_COUNTS = (2, 3, 4, 5, 6)
SESSION_SEC = 60.0
N_FRAMES = int(round(SESSION_SEC / spec.DELTA_T_SEC))
TURN_SEC = (1.5, 6.0)
DISTANCE_M = (0.5, 3.0)
MIN_AZIMUTH_GAP_DEG = 20.0
OVERLAP_PROB = 0.5
OVERLAP_SEC = (0.5, 2.0)
UTTERANCES_PER_SPEAKER = 8
"""Utterances averaged into one speaker embedding when ranking similar voices."""

SYNTHETIC_TURN_SEC = 3.0

VERSION = 3
"""Raised whenever the same seed would give other sessions."""

Row = tuple  # (utterance id, path, transcript)


@dataclass(frozen=True)
class Plan:
    index: int
    session_id: str
    geometry: simulate.MicArrayGeometry
    dims_xyz_m: tuple[float, float, float]
    array_center_xy_m: tuple[float, float]
    positions: tuple[simulate.SourcePlacement, ...]
    gains_db: tuple[float, ...]
    rt60_requested_s: float
    snr_db: float
    call_order: tuple[int, ...]
    """Who is called next: everyone once first, then at random."""
    lead_in_sec: float
    gaps_sec: tuple[float, ...]
    common_gain_dbfs: float
    channel_gain_db: tuple[float, ...]
    first_speaker: str
    speakers: tuple[str, ...]
    """One voice per position (``easy``)."""

    @property
    def n_talkers(self) -> int:
        return len(self.positions)


def _azimuth_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def place_talkers(rng: random.Random, n: int) -> list[simulate.SourcePlacement]:
    """``n`` positions at least ``MIN_AZIMUTH_GAP_DEG`` apart around the array.

    >>> p = place_talkers(random.Random(0), 6)
    >>> min(_azimuth_gap(a.azimuth_deg, b.azimuth_deg) for a in p for b in p if a is not b) >= MIN_AZIMUTH_GAP_DEG
    True
    """
    azimuths: list[float] = []
    while len(azimuths) < n:
        az = rng.uniform(-180.0, 180.0)
        if all(_azimuth_gap(az, other) >= MIN_AZIMUTH_GAP_DEG for other in azimuths):
            azimuths.append(az)
    return [t2._placement(f"t{i}", f"t{i}", *t2._polar(az, rng.uniform(*DISTANCE_M))) for i, az in enumerate(azimuths)]


def build_plan(n_sessions: int, seed: int, speakers: Sequence[str],
               counts: Sequence[int] = TALKER_COUNTS) -> list[Plan]:
    """Every session, from the seed alone.

    >>> plans = build_plan(10, 1, [f"s{i}" for i in range(8)])
    >>> sorted(p.n_talkers for p in plans)
    [2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    """
    if len(set(speakers)) < max(counts):
        raise ValueError(f"need at least {max(counts)} speakers")
    rng = random.Random(f"{seed}:hard-plan")
    talkers = t2._balanced(rng, counts, n_sessions)
    snr = t2._balanced(rng, t2.SNR_LEVELS_DB, n_sessions)
    absorption = t2._balanced(rng, t2.ABSORPTION_LEVELS, n_sessions)
    plans = []
    for i in range(n_sessions):
        r = random.Random(f"{seed}:hard-session:{i}")
        n = talkers[i]
        geometry = simulate.make_mic_array(r)
        positions = place_talkers(r, n)
        dims, center = simulate._fit_room_to_block(r, geometry, {p.position_id: p for p in positions})
        order = r.sample(range(n), n) + [r.randrange(n) for _ in range(60)]
        voices = r.sample(sorted(set(speakers)), n)
        plans.append(Plan(
            index=i, session_id=f"hard_{i:04d}", geometry=geometry, dims_xyz_m=tuple(dims),
            array_center_xy_m=tuple(center), positions=tuple(positions),
            gains_db=tuple(r.uniform(-t2.SPEAKER_GAIN_DB, t2.SPEAKER_GAIN_DB) for _ in range(n)),
            rt60_requested_s=r.uniform(*t2.RT60_RANGES_SEC[absorption[i]]), snr_db=snr[i], call_order=tuple(order),
            lead_in_sec=r.uniform(*t2.LEAD_IN_RANGE_SEC),
            gaps_sec=tuple(r.uniform(*t2.TURN_GAP_RANGE_SEC) for _ in order),
            common_gain_dbfs=r.uniform(*simulate.SESSION_GAIN_DBFS_RANGE),
            channel_gain_db=tuple(r.uniform(-simulate.CHANNEL_GAIN_MISMATCH_DB, simulate.CHANNEL_GAIN_MISMATCH_DB)
                                  for _ in range(spec.N_CHANNELS_MAX)),
            first_speaker=voices[0], speakers=tuple(voices)))
    return plans


def seats_for(plan: Plan, pair: str) -> Plan:
    """The plan with its first two talkers on one seat for ``together``, unchanged otherwise."""
    if pair != "together":
        return plan
    first, second, *others = plan.positions
    return dataclasses.replace(plan, positions=(first, dataclasses.replace(first, position_id=second.position_id), *others))


def split_twin(rows: Sequence[Row], speaker: str, seed: int) -> tuple[list[Row], list[Row]]:
    """A speaker's utterances as two disjoint halves.

    >>> a, b = split_twin([(f"u{i}", None, "") for i in range(6)], "s", 0)
    >>> len(a), {r[0] for r in a} & {r[0] for r in b}
    (3, set())
    """
    rows = list(rows)
    random.Random(f"{seed}:twin:{speaker}").shuffle(rows)
    return rows[::2], rows[1::2]


def closest_same_sex(speaker: str, similarity: dict[str, dict[str, float]], sex: dict[str, str], n: int) -> list[str]:
    """The ``n`` most similar other speakers of the same sex, closest first.

    >>> sim = {"a": {"b": 0.2, "c": 0.9, "d": 0.5}}
    >>> closest_same_sex("a", sim, {"a": "F", "b": "F", "c": "M", "d": "F"}, 2)
    ['d', 'b']
    """
    others = [s for s in similarity[speaker] if s != speaker and sex.get(s) == sex.get(speaker)]
    if len(others) < n:
        raise ValueError(f"only {len(others)} other speakers of the sex of {speaker}")
    return sorted(others, key=lambda s: (-similarity[speaker][s], s))[:n]


def voices_for(plan: Plan, pair: str, index: dict[str, list[Row]], similarity: dict[str, dict[str, float]],
               sex: dict[str, str], seed: int) -> list[tuple[str, list[Row]]]:
    """``(speaker, utterances)`` of every talker."""
    if pair == "similar":
        names = [plan.first_speaker, *closest_same_sex(plan.first_speaker, similarity, sex, plan.n_talkers - 1)]
        return [(s, list(index[s])) for s in names]
    if pair in ("easy", "together", "overlap"):
        return [(s, list(index[s])) for s in plan.speakers]
    first, second = split_twin(index[plan.first_speaker], plan.first_speaker, seed)
    return [(plan.first_speaker, first), (plan.first_speaker, second)] + [(s, list(index[s])) for s in plan.speakers[2:]]


def schedule(plan: Plan, voices: Sequence[tuple[str, list[Row]]], duration, seed: int, pair: str) -> list[dict[str, Any]]:  # noqa: ANN001
    """Turns ``{talker, row, start_sample}`` filling the session, one whole utterance each."""
    # easy and together are the same recording of the same people, but for where the second one sits
    rng = random.Random(f"{seed}:hard-turns:{'easy' if pair in ('together', 'overlap') else pair}:{plan.index}")
    lap = random.Random(f"{seed}:hard-overlap:{plan.index}")
    pools = []
    for _, rows in voices:
        fit = [r for r in rows if TURN_SEC[0] <= duration(r[1]) <= TURN_SEC[1]]
        rng.shuffle(fit)
        pools.append(fit)
    sr, grid = spec.SAMPLE_RATE_HZ, int(round(spec.DELTA_T_SEC * spec.SAMPLE_RATE_HZ))
    limit = int(round((SESSION_SEC - t2.TAIL_SEC) * sr))
    turns: list[dict[str, Any]] = []
    ends: list[int] = []
    own_end: dict[int, int] = {}
    cursor = simulate._dither_off_grid(int(round(plan.lead_in_sec * sr)), grid, limit)
    for i, talker in enumerate(plan.call_order):
        if not pools[talker]:
            if i < plan.n_talkers:
                raise RuntimeError(f"{plan.session_id}: talker {talker} has no utterance of {TURN_SEC} s")
            continue
        row = pools[talker].pop()
        length = int(math.ceil(duration(row[1]) * sr))
        if cursor < own_end.get(talker, 0):  # nobody talks over themselves
            cursor = simulate._dither_off_grid(own_end[talker], grid, limit)
        if cursor + length > limit:
            if i < plan.n_talkers:
                raise RuntimeError(f"{plan.session_id}: not everyone fits")
            break
        turns.append({"talker": talker, "row": row, "start_sample": cursor})
        before = max(ends, default=0)
        ends.append(cursor + length)
        own_end[talker] = cursor + length
        if pair == "overlap" and plan.call_order[i + 1 : i + 2] != (talker,) and lap.random() < OVERLAP_PROB:
            back = int(lap.uniform(*OVERLAP_SEC) * sr)
            cursor = simulate._dither_off_grid(max(cursor + sr // 2, cursor + length - back, before + grid), grid, limit)
            continue
        cursor = simulate._dither_off_grid(max(ends) + int(round(plan.gaps_sec[i] * sr)), grid, limit)
    return turns


def speaker_similarity(index: dict[str, list[Row]], seed: int) -> dict[str, dict[str, float]]:
    """Cosine of mean ECAPA embeddings between all speakers (clean, dry utterances)."""
    import numpy as np
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=os.environ.get("VCSASR_ECAPA_DIR"),
                                             run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"})
    means = {}
    for speaker, rows in sorted(index.items()):
        rows = random.Random(f"{seed}:similar:{speaker}").sample(rows, min(UTTERANCES_PER_SPEAKER, len(rows)))
        vectors = []
        for _, path, _ in rows:
            wave = torch.tensor(np.asarray(t2._librispeech_reader(path)), dtype=torch.float32)[None]
            v = encoder.encode_batch(wave).squeeze().cpu().numpy()
            vectors.append(v / np.linalg.norm(v))
        m = np.mean(vectors, axis=0)
        means[speaker] = m / np.linalg.norm(m)
    return {a: {b: float(means[a] @ means[b]) for b in means} for a in means}


def frame_truth(dry) -> Any:  # noqa: ANN001
    """Talker per 0.25 s window of ``[N, S]`` dry tracks, ``-1`` where nobody speaks (``spec`` label rule).

    >>> import numpy as np
    >>> dry = np.zeros((2, 16000)); dry[0, :8000] = 0.1; dry[1, 12000:] = 0.1
    >>> frame_truth(dry).tolist()
    [0, 0, -1, 1]
    """
    import numpy as np

    active, rms = frame_active(dry)
    return np.where(active.any(0), np.argmax(np.where(active, rms, -1.0), axis=0), -1)


def frame_active(dry) -> tuple[Any, Any]:  # noqa: ANN001
    """Who speaks in each window, ``[N, windows]`` booleans (several may), and their levels."""
    import numpy as np

    grid = int(round(spec.DELTA_T_SEC * spec.SAMPLE_RATE_HZ))
    k = dry.shape[1] // grid
    rms = np.sqrt((dry[:, : k * grid].reshape(dry.shape[0], k, grid) ** 2).mean(-1))
    active = np.zeros_like(rms, dtype=bool)
    for j in range(len(rms)):
        voiced = rms[j][rms[j] > 0]
        if voiced.size:
            active[j] = rms[j] > np.percentile(voiced, spec.VAD_REF_PERCENTILE) * 10 ** (spec.VAD_REL_THRESHOLD_DB / 20)
    return active, rms


def _session_job(args: tuple[Any, ...]) -> dict[str, Any]:
    import numpy as np

    from training.scenes import DRY_RMS, _active_rms, diffuse_noise_numpy, render_arrays

    plan, turns, names, seed, engine, synthetic, outs, sex, pair = args
    reader, _ = t2._readers(synthetic)
    sr, n = spec.SAMPLE_RATE_HZ, plan.n_talkers
    dry = np.zeros((n, int(round(SESSION_SEC * sr))))
    for turn in turns:
        signal = np.asarray(reader(turn["row"][1]), dtype=np.float64)
        if synthetic:
            signal = signal[: int(SYNTHETIC_TURN_SEC * sr)]
        signal = signal * DRY_RMS * 10 ** (plan.gains_db[turn["talker"]] / 20) / _active_rms(signal)
        end = turn["end_sample"] = min(dry.shape[1], turn["start_sample"] + len(signal))
        dry[turn["talker"], turn["start_sample"]:end] += signal[: end - turn["start_sample"]]
    keys = [p.position_id for p in plan.positions]
    block = simulate.RoomBlock(f"room_{plan.session_id}", plan.dims_xyz_m, plan.array_center_xy_m, plan.geometry,
                               {p.position_id: p for p in plan.positions}, {"requested": plan.rt60_requested_s})
    if engine == "pyroomacoustics":
        from training.rirbank import _rirs_pyroomacoustics_multi

        flat = _rirs_pyroomacoustics_multi(block, plan.rt60_requested_s, keys)
    else:
        flat = [simulate._rirs_fallback_ism(block, key, plan.rt60_requested_s, sr)[0] for key in keys]
    rirs = [[r] for r in flat]
    still = np.zeros(dry.shape, dtype=np.int8)
    gain = 10 ** (plan.common_gain_dbfs / 20)
    channel_gain = [10 ** (g / 20) for g in plan.channel_gain_db]
    noise = diffuse_noise_numpy(plan.geometry.positions_xy, dry.shape[1],
                                seed=random.Random(f"{seed}:hard-noise:{plan.index}").getrandbits(31))
    audio = {"clean": render_arrays(dry, still, rirs, gain, channel_gain, quantize=False),
             "noisy": render_arrays(dry, still, rirs, gain, channel_gain, plan.snr_db, noise, quantize=False)}
    first = list(dict.fromkeys(t["talker"] for t in turns))
    slot = {t: spec.speaker_slot(i) for i, t in enumerate(first)}
    frames = [{"eval_time_sec": k * spec.DELTA_T_SEC, "speaker": slot[int(t)]}
              for k, t in enumerate(frame_truth(dry)) if t >= 0]
    texts = {slot[t]: " ".join(x["row"][2] for x in turns if x["talker"] == t) for t in first}
    heard = frame_active(dry)[0]
    active = {slot[t]: "".join("01"[int(v)] for v in heard[t]) for t in first}
    rows: dict[str, Any] = {}
    for kind, out in outs.items():
        rel = f"audio/{plan.session_id}.wav"
        simulate.write_wav_pcm16(Path(out) / rel, np.ascontiguousarray(audio[kind].T))
        meta, truth = [], []
        for mask in spec.EVAL_MASKS:
            channels = spec.mask_to_channels(mask)
            case = {"case_id": spec.make_case_id(plan.session_id, mask), "session_id": plan.session_id, "mask_bits": mask}
            meta.append({**case, "active_channels": list(channels), "session_length_sec": SESSION_SEC,
                         "n_grid_points": N_FRAMES, "audio": {"path": rel, "n_samples": dry.shape[1],
                                                              "channels_in_file": spec.N_CHANNELS_MAX,
                                                              "sample_rate_hz": sr},
                         "mic_positions_xy_m": [list(p) for p in plan.geometry.positions_xy]})
            truth.append({**case, "pair": pair, "noise": kind, "n_talkers": n,
                          "snr_db": plan.snr_db if kind == "noisy" else None,
                          "rt60_requested_s": plan.rt60_requested_s, "room_dims_xyz_m": list(plan.dims_xyz_m),
                          "final_transcripts_reference": texts, "frames": frames, "active": active,
                          "talkers": {slot[t]: {"speaker_id": names[t], "sex": sex.get(names[t]),
                                                "position": plan.positions[t].position_id,
                                                "azimuth_deg": plan.positions[t].azimuth_deg,
                                                "distance_m": plan.positions[t].distance_m} for t in first},
                          "turns": [{"speaker": slot[x["talker"]], "utt_id": x["row"][0],
                                     "start_sec": x["start_sample"] / sr, "end_sec": x["end_sample"] / sr}
                                    for x in turns]})
        rows[kind] = (meta, truth)
    return rows


def generate(out: Path, n_sessions: int, seed: int, root: Path | None, engine: str, synthetic: bool, workers: int,
             pairs: Sequence[str] = PAIRS, counts: Sequence[int] = TALKER_COUNTS, log=print) -> dict[str, Path]:  # noqa: ANN001
    """Write one directory per pair type and noise condition; returns ``{"<pair>-<noise>": directory}``."""
    import functools

    import make_eval_dev
    from training.corpus import _read_sex, committed_eval_speakers

    if synthetic:
        index = {s: rows for s, rows in t2._synthetic_index(n_speakers=16).items()}
        sex = {s: "F" if i % 2 else "M" for i, s in enumerate(sorted(index))}
        similarity = {a: {b: -abs(i - j) for j, b in enumerate(sorted(index))} for i, a in enumerate(sorted(index))}
        duration = lambda path: SYNTHETIC_TURN_SEC  # noqa: E731
    else:
        import soundfile as sf

        if root is None:
            raise SystemExit("--librispeech-root <LibriSpeech test-clean root> is required (or --synthetic)")
        index = make_eval_dev.scan_librispeech(root)
        if not index:
            raise SystemExit(f"no LibriSpeech utterances under {root}")
        if set(index) & committed_eval_speakers():
            raise SystemExit("the corpus holds pre-measurement eval talkers; use test-clean")
        sex = _read_sex(Path(root).parent / "SPEAKERS.TXT")
        if "similar" in pairs and not sex:
            raise SystemExit("SPEAKERS.TXT (sex of each speaker) is needed beside the corpus for the similar pairs")
        similarity = speaker_similarity(index, seed) if "similar" in pairs else {}
        duration = functools.lru_cache(maxsize=None)(lambda path: sf.info(str(path)).duration)
    base = build_plan(n_sessions, seed, sorted(index), counts)
    written: dict[str, Path] = {}
    for pair in pairs:
        outs = {kind: out.with_name(f"{out.name}-{pair}-{kind}") for kind in NOISES}
        for target in outs.values():
            make_eval_dev.refuse_to_replace_official(target)
            (target / "audio").mkdir(parents=True, exist_ok=True)
        jobs, names = [], []
        for plan in base:
            voices = voices_for(plan, pair, index, similarity, sex, seed)
            names.append([v[0] for v in voices])
            jobs.append((seats_for(plan, pair), schedule(plan, voices, duration, seed, pair), names[-1], seed, engine, synthetic,
                         {k: str(v) for k, v in outs.items()}, sex, pair))
        if workers <= 1:
            t2._worker_init()
            results = [_session_job(job) for job in jobs]
        else:
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(workers, initializer=t2._worker_init) as pool:
                results = list(pool.imap(_session_job, jobs))
        for kind, target in outs.items():
            meta = [r for res in results for r in res[kind][0]]
            make_eval_dev.write_jsonl(target / "meta.jsonl", meta)
            make_eval_dev.write_jsonl(target / "ground_truth.jsonl", [r for res in results for r in res[kind][1]])
            manifest = {"generator": "make_eval_hard", "version": VERSION, "official": False, "pair": pair, "noise": kind, "seed": seed,
                        "n_sessions": len(base), "n_cases": len(meta), "rir_engine": engine,
                        "talker_counts": list(counts), "session_sec": SESSION_SEC, "talkers_move": False,
                        "corpus": "synthetic" if synthetic else Path(root).name, "speakers": names,
                        "similarity_to_first": [[similarity[n[0]][s] for s in n[1:]] for n in names]
                        if similarity and pair == "similar" else None}
            (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            written[f"{pair}-{kind}"] = target
        log(f"  {pair}: {len(base)} sessions x {len(NOISES)} conditions")
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="data/eval-hard")
    parser.add_argument("--librispeech-root")
    parser.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS))
    parser.add_argument("--talkers", nargs="+", type=int, choices=TALKER_COUNTS, default=list(TALKER_COUNTS))
    parser.add_argument("--n-sessions", type=int, default=100, help="spread evenly over --talkers")
    parser.add_argument("--seed", type=int, default=t2.DEFAULT_SEED + 1)
    parser.add_argument("--rir-engine", choices=simulate.RIR_ENGINES, default="pyroomacoustics")
    parser.add_argument("--synthetic", action="store_true", help="placeholder speech, for tests")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    generate(Path(args.out), args.n_sessions, args.seed, Path(args.librispeech_root) if args.librispeech_root else None,
             args.rir_engine, args.synthetic, args.workers, args.pairs, sorted(set(args.talkers)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
