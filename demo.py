#!/usr/bin/env python3
"""The meeting demo of the web page (chapter 13): one meeting whose stretches show the five kinds of the evaluation set.

    python3 demo.py build --librispeech-root <test-clean root> --run runs/meeting_b --work /tmp/demo --out demo.json
    python3 demo.py inject --json demo.json --html docs/index.html ../submission/Team_황재현_202126887.html
    python3 demo.py build --synthetic --rir-engine fallback_ism --no-models --work /tmp/demo --out demo.json   # test

``build`` writes one 60 s meeting of five people with the generator of the evaluation set (``make_eval_hard``: same
rooms, array, rendering and noise rules) and a fixed cast, so that its stretches are, in order,

    easy      A and B take turns (different people);
    similar   B and C (same sex, C is the test-clean voice closest to B by ECAPA);
    twin      A and D (the same recorded person, different utterances, different seats);
    together  A and E (different people on the same seat);
    overlap   A and B, turns starting before the last one ended.

It then runs the trained model (``--run``) with 1, 2 and 4 microphones and the two untrained baselines of the
leaderboard (voice only: ECAPA clustering of microphone 0; position only: SRP-PHAT clustering of all four), and keeps
who spoke when, the score of every stretch and the audio of microphone 0 (32 kbit/s MP3) in one JSON.  Every system
matches its talkers to the true ones once over the whole meeting (as ``Spk Acc`` does), so a stretch is scored with
the matching the system made for the meeting, not one chosen for that stretch.  The meeting is not part of the
evaluation set.

``asr`` adds what was said: the model's talkers cut (one microphone) or separated by GSS (two or more) and
transcribed by the frozen Qwen3-ASR (``meeting_asr.py``), and public models that find talkers and write words in one
pass (MOSS-Transcribe-Diarize, VibeVoice-ASR; ``modern_asr.py``, microphone 0).  cpWER is over the whole meeting.

``inject`` writes the JSON between the ``demo-data`` markers of the pages, so that the page stays one file.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, "") and str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import spec  # noqa: E402

VERSION = 2
LETTERS = "ABCDE"
SEGMENTS = (("easy", 0, 1), ("similar", 1, 2), ("twin", 0, 3), ("together", 0, 4), ("overlap", 0, 1))
SEATS = ((40.0, 1.3), (150.0, 1.6), (-105.0, 1.1), (-35.0, 1.5))
"""(azimuth, distance) of the four seats; E sits on A's seat."""
SEAT_OF = (0, 1, 2, 3, 0)
MASKS = ("1000", "1010", "1110", "1111")  # M = 1, 2, 3, 4
SNR_DB = 10.0
SEED = 20261211
N_PEAKS = 480
START, END = "<script type=\"application/json\" id=\"demo-data\">", "</script><!-- /demo-data -->"


def who(labels) -> str:  # noqa: ANN001
    """Talker per window as text: ``.`` for nobody, ``0``-``9`` then ``a``-``z``.

    >>> who([-1, 0, 0, 11])
    '.00b'
    """
    return "".join("." if k < 0 else "0123456789abcdefghijklmnopqrstuvwxyz"[k] for k in labels)


def second(primary, speaking) -> list[int]:  # noqa: ANN001
    """Another talker speaking in each window besides ``primary`` (``-1`` if none), from ``speaking`` = {talker: [bool]}.
    Talkers are tried in numeric order, so in a window of three the second shown is the lowest other number.

    >>> second([0, 0, 1, -1], {0: [1, 1, 0, 0], 1: [0, 1, 1, 0], 2: [0, 0, 1, 0]})
    [-1, 1, 2, -1]
    """
    out = []
    for w, p in enumerate(primary):
        out.append(next((k for k in sorted(speaking) if k != p and p >= 0 and speaking[k][w]), -1))
    return out


def matched(truth, pred):  # noqa: ANN001, ANN201
    """``pred`` renamed so that each found talker has the number of the true talker it best matches (as Spk Acc pairs
    them); found talkers left over get numbers after the true ones.

    >>> import numpy as np
    >>> matched(np.array([0, 0, 1, 1, -1]), np.array([4, 4, 2, 7, 4])).tolist()
    [0, 0, 1, 2, 0]
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    t_ids, p_ids = sorted(set(truth[truth >= 0].tolist())), sorted(set(pred[pred >= 0].tolist()))
    overlap = np.array([[np.sum((truth == t) & (pred == p)) for p in p_ids] for t in t_ids]).reshape(len(t_ids), len(p_ids))
    rows, cols = linear_sum_assignment(-overlap) if overlap.size else ([], [])
    name = {p_ids[c]: t_ids[r] for r, c in zip(rows, cols)}
    extra = iter(range(max(t_ids, default=-1) + 1, 36))
    for p in p_ids:
        if p not in name:
            name[p] = next(extra)
    return np.array([name.get(int(p), -1) if p >= 0 else -1 for p in pred])


def mp3(wave, sr: int) -> str:  # noqa: ANN001
    import numpy as np

    pcm = (np.clip(wave / max(float(np.abs(wave).max()), 1e-6) * 0.9, -1, 1) * 32767).astype("<i2").tobytes()
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "-", "-b:a", "32k", "-f", "mp3", "-"],
                         input=pcm, capture_output=True, check=True).stdout
    return "data:audio/mpeg;base64," + base64.b64encode(out).decode()


def peaks(wave, n: int = N_PEAKS) -> str:  # noqa: ANN001
    """Loudest sample of ``n`` equal pieces, as characters ``0`` (silence) to ``l`` (the loudest piece)."""
    import numpy as np

    k = len(wave) // n
    p = np.abs(wave[: k * n]).reshape(n, k).max(1)
    return "".join(chr(48 + int(round(v))) for v in np.sqrt(p / max(float(p.max()), 1e-9)) * 60)


def cast(index, sex, similarity, seed: int):  # noqa: ANN001, ANN201
    """The five voices ``[(speaker, utterances)]`` (A, B, C, D, E) and the speaker names."""
    import make_eval_hard as hard

    r = random.Random(f"{seed}:demo-cast")
    names = sorted(s for s in index if len(index[s]) >= 16)
    a = r.choice(names)
    b = r.choice([s for s in names if s != a])
    same = sum(1 for s in names if s != b and sex.get(s) == sex.get(b))
    c = next(s for s in hard.closest_same_sex(b, similarity, sex, same) if s != a)
    e = r.choice([s for s in names if s not in (a, b, c)])
    first, second = hard.split_twin(index[a], a, seed)
    return [(a, first), (b, list(index[b])), (c, list(index[c])), (a, second), (e, list(index[e]))]


def plan_for(voices, seed: int):  # noqa: ANN001, ANN201
    import make_eval_hard as hard
    import make_eval_t2 as t2
    import simulate

    r = random.Random(f"{seed}:demo-room")
    geometry = simulate.make_mic_array(r)
    seats = [t2._placement(f"t{i}", f"t{i}", *t2._polar(az, d)) for i, (az, d) in enumerate(SEATS)]
    positions = [seats[k] if i == k else dataclasses.replace(seats[k], position_id=f"t{i}") for i, k in enumerate(SEAT_OF)]
    dims, center = simulate._fit_room_to_block(r, geometry, {p.position_id: p for p in positions})
    return hard.Plan(index=0, session_id="demo_0000", geometry=geometry, dims_xyz_m=tuple(dims), array_center_xy_m=tuple(center),
                     positions=tuple(positions), gains_db=(0.0,) * len(positions),
                     rt60_requested_s=r.uniform(*t2.RT60_RANGES_SEC["low_rt60"]), snr_db=SNR_DB, call_order=(), lead_in_sec=0.5,
                     gaps_sec=(), common_gain_dbfs=r.uniform(*simulate.SESSION_GAIN_DBFS_RANGE),
                     channel_gain_db=tuple(r.uniform(-simulate.CHANNEL_GAIN_MISMATCH_DB, simulate.CHANNEL_GAIN_MISMATCH_DB)
                                           for _ in range(spec.N_CHANNELS_MAX)),
                     first_speaker=voices[0][0], speakers=tuple(v[0] for v in voices))


def turns_for(voices, duration, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:  # noqa: ANN001
    """Turns ``{talker, row, start_sample}`` and the stretches ``{name, talkers, start, end}`` (seconds).

    Every stretch gets about a fifth of the meeting; its two talkers alternate with whole utterances that fit.
    """
    import make_eval_hard as hard
    import make_eval_t2 as t2
    import simulate

    r = random.Random(f"{seed}:demo-turns")
    sr, grid = spec.SAMPLE_RATE_HZ, int(round(spec.DELTA_T_SEC * spec.SAMPLE_RATE_HZ))
    limit = int(round((hard.SESSION_SEC - t2.TAIL_SEC) * sr))
    pools = []
    for _, rows in voices:
        fit = [row for row in rows if hard.TURN_SEC[0] <= duration(row[1]) <= hard.TURN_SEC[1]]
        r.shuffle(fit)
        pools.append(fit)
    lead = int(0.5 * sr)
    share = (limit - lead) / len(SEGMENTS)
    cursor = simulate._dither_off_grid(lead, grid, limit)
    turns, stretches, own_end = [], [], {}
    for s, (name, a, b) in enumerate(SEGMENTS):
        goal = lead + (s + 1) * share
        first, k = None, 0
        while True:
            talker = (a, b)[k % 2]
            room = max(goal - cursor, hard.TURN_SEC[0] * sr)
            pool = pools[talker]
            fits = [row for row in pool if duration(row[1]) * sr <= room]
            row = fits[0] if fits else min(pool, key=lambda x: duration(x[1]))
            pool.remove(row)
            length = int(math.ceil(duration(row[1]) * sr))
            start = simulate._dither_off_grid(max(cursor, own_end.get(talker, 0)), grid, limit)
            if start + length > limit:
                if k < 2:
                    raise RuntimeError(f"stretch {name} does not fit")
                break
            turns.append({"talker": talker, "row": row, "start_sample": start})
            own_end[talker] = start + length
            first = start if first is None else first
            k += 1
            last_end = max(own_end[a], own_end.get(b, 0))
            if k >= 2 and last_end >= goal - hard.TURN_SEC[0] * sr:
                break
            if name == "overlap":  # the other one starts 0.5-2 s before this turn ends (never more than two at once)
                cursor = max(start + sr // 2, start + length - int(r.uniform(*hard.OVERLAP_SEC) * sr))
            else:
                cursor = start + length + int(r.uniform(*t2.TURN_GAP_RANGE_SEC) * sr)
        stretches.append({"name": name, "talkers": [a, b], "start": round(first / sr, 2), "end": round(last_end / sr, 2)})
        cursor = last_end + int(r.uniform(*t2.TURN_GAP_RANGE_SEC) * sr)
    return turns, stretches


def write_meeting(work: Path, plan, turns, names, sex, engine: str, synthetic: bool, seed: int) -> Path:  # noqa: ANN001
    """The meeting as a one-session set in the format of the evaluation set (noisy only)."""
    import make_eval_dev
    import make_eval_hard as hard
    import make_eval_t2 as t2

    out = work / "demo-noisy"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    t2._worker_init()
    rows = hard._session_job((plan, turns, names, seed, engine, synthetic, {"noisy": str(out)}, sex, "demo"))
    make_eval_dev.write_jsonl(out / "meta.jsonl", rows["noisy"][0])
    make_eval_dev.write_jsonl(out / "ground_truth.jsonl", rows["noisy"][1])
    return out


def stretch_scores(truth, pred, bounds) -> list[float | None]:  # noqa: ANN001
    """Share of labelled windows of each stretch whose (matched) talker is right.

    >>> import numpy as np
    >>> stretch_scores(np.array([0, 0, 1, -1, 1, 1]), np.array([0, 1, 1, 0, 1, 0]), [(0, 3), (3, 6)])
    [0.6667, 0.5]
    """
    import numpy as np

    out = []
    for lo, hi in bounds:
        t, p = truth[lo:hi], pred[lo:hi]
        keep = t >= 0
        out.append(round(float((t[keep] == p[keep]).mean()), 4) if keep.any() else None)
    return out


def build(out: Path, work: Path, runs: Sequence[Path], root: Path | None, device: str, engine: str = "pyroomacoustics",
          synthetic: bool = False, ecapa_dir: str | None = None, seed: int = SEED, log=print) -> dict[str, Any]:  # noqa: ANN001
    import numpy as np
    import soundfile as sf

    import make_eval_hard as hard
    import make_eval_t2 as t2
    from eval_hard import read_set, run_cluster, speaker_accuracy, truth_labels

    if synthetic:
        index = t2._synthetic_index(n_speakers=8)
        sex = {s: "F" if i % 2 else "M" for i, s in enumerate(sorted(index))}
        similarity = {a: {b: -abs(i - j) for j, b in enumerate(sorted(index))} for i, a in enumerate(sorted(index))}
        duration = lambda path: hard.SYNTHETIC_TURN_SEC  # noqa: E731
    else:
        import functools

        import make_eval_dev
        from training.corpus import _read_sex

        index = make_eval_dev.scan_librispeech(root)
        sex = _read_sex(Path(root).parent / "SPEAKERS.TXT")
        similarity = hard.speaker_similarity(index, seed)
        duration = functools.lru_cache(maxsize=None)(lambda path: sf.info(str(path)).duration)
    voices = cast(index, sex, similarity, seed)
    plan = plan_for(voices, seed)
    turns, stretches = turns_for(voices, duration, seed)
    names = [v[0] for v in voices]
    set_dir = write_meeting(work, plan, turns, names, sex, engine, synthetic, seed)
    truth_rows, meta = read_set(set_dir)
    row = {r["mask_bits"]: r for r in truth_rows}
    m = meta[row["1111"]["case_id"]]
    T = m["n_grid_points"]
    labels = truth_labels(row["1111"], T)
    # the truth numbers talkers by first appearance; the cast letters follow SEGMENTS, so map slot -> cast index
    slot_of = {int(k.split("_")[-1]): int(v["position"][1:]) for k, v in row["1111"]["talkers"].items()}
    truth = np.array([slot_of.get(int(x), -1) if x >= 0 else -1 for x in labels])
    # the truth labels name one talker per window; where two speak, the other comes from each talker's activity
    from eval_hard import truth_activity
    act = truth_activity(row["1111"])[:, :T]
    truth_also = second(truth.tolist(), {slot_of[k]: act[k].tolist() for k in range(len(act)) if k in slot_of})
    bounds = []
    for i, s in enumerate(stretches):
        lo = int(round(s["start"] / spec.DELTA_T_SEC)) if i else 0
        hi = int(round(stretches[i + 1]["start"] / spec.DELTA_T_SEC)) if i + 1 < len(stretches) else T
        bounds.append((lo, hi))
        s["windows"] = [lo, hi]

    def entry(*a, **k):  # noqa: ANN002, ANN003, ANN202
        return system_entry(truth, bounds, T, *a, **k)

    systems = []
    window = 1.5
    for system, mask, label, sub in (("voice", "1000", "목소리만", "ECAPA 군집 · 학습 없음"),
                                     ("space", "1111", "위상만", "SRP-PHAT 군집 · 학습 없음")):
        t0 = time.time()
        got = {r["case_id"]: r for r in run_cluster(set_dir, system, "auto", window, with_pred=True)}
        systems.append(entry(label, sub, system, "none", mask, got[row[mask]["case_id"]]["pred"]))
        log(f"[demo] {system} cluster: {time.time() - t0:.0f} s")
    models, found = model_entries(set_dir, runs, device, ecapa_dir, entry, log)
    systems += found
    wave = sf.read(set_dir / m["audio"]["path"], dtype="float32", always_2d=True)[0][:, 0]
    people = [{"letter": LETTERS[i], "speaker": names[i], "sex": sex.get(names[i]), "seat": SEAT_OF[i],
               "azimuth_deg": SEATS[SEAT_OF[i]][0], "distance_m": SEATS[SEAT_OF[i]][1]} for i in range(len(names))]
    said = [{"talker": t["talker"], "start": round(t["start_sample"] / spec.SAMPLE_RATE_HZ, 2),
             "end": round(t["end_sample"] / spec.SAMPLE_RATE_HZ, 2), "text": t["row"][2]} for t in turns]
    data = {"version": VERSION, "commit": _commit(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "synthetic": synthetic, "seconds": hard.SESSION_SEC, "window_sec": spec.DELTA_T_SEC, "snr_db": SNR_DB,
            "rt60_s": round(plan.rt60_requested_s, 2), "mic_xy_m": [list(p) for p in plan.geometry.positions_xy],
            "people": people, "stretches": stretches, "turns": said, "truth": who(truth), "truth_also": who(truth_also), "models": models, "masks": list(MASKS),
            "systems": systems, "peaks": peaks(wave), "audio": mp3(wave, spec.SAMPLE_RATE_HZ)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"[demo] {out}: {out.stat().st_size / 1e6:.2f} MB; stretches " + ", ".join(f"{s['name']} {s['start']}-{s['end']} s" for s in stretches))
    return data



def system_entry(truth, bounds, T: int, label: str, sub: str, kind: str, group: str, mask: str, pred, speaking=None) -> dict[str, Any]:  # noqa: ANN001
    """One strip of the demo: who the system picked in every window, matched to the truth's letters, and its scores."""
    import numpy as np

    from eval_hard import speaker_accuracy

    pred = np.asarray(pred)[:T]
    named = matched(truth, pred)
    rename = {str(int(p)): int(n) for p, n in zip(pred, named) if p >= 0}
    extra = {}
    if speaking is not None:
        extra["active_talkers"] = [k for k in range(len(speaking)) if np.asarray(speaking[k]).any()]
        name = {int(p): int(n) for p, n in zip(pred, named) if p >= 0}
        spare = iter(range(max(name.values(), default=-1) + 1, 36))
        # a talker the model keeps but who never wins a window (always overlapped) still gets a number of its own
        on = {name[k] if k in name else next(spare): np.asarray(speaking[k])[:T].tolist() for k in range(len(speaking))}
        extra["also"] = who(second(named.tolist(), on))
    return {"label": label, "sub": sub, "kind": kind, "group": group, "mask": mask, "who": who(named), "rename": rename, **extra,
            "acc": round(float(speaker_accuracy(truth, pred)), 4), "found": int(len(set(pred[pred >= 0].tolist()))),
            "stretches": stretch_scores(truth, named, bounds)}


def model_entries(set_dir: Path, runs: Sequence[Path], device: str, ecapa_dir: str | None, entry, log=print) -> tuple[list, list]:  # noqa: ANN001
    """Every trained run on the meeting with 1, 2, 3 and 4 microphones (``MASKS``)."""
    import time

    models, systems = [], []
    if runs:
        from eval_hard import finished_run, trained_answers
    for run in runs:
        masks = MASKS
        config = Path(__file__).resolve().parent / "configs" / "meeting" / f"{run.name}.json"
        uses_asr = config.is_file() and bool(json.loads(config.read_text(encoding="utf-8")).get("asr"))
        group, sub = ("hidden", "회의 모델 · 동결 ASR 인코더 은닉층 사용") if uses_asr else ("none", "회의 모델 · ASR 안 씀")
        models.append({"run": run.name, "group": group, **finished_run(run)})
        t0 = time.time()
        got_rows = sorted(trained_answers(set_dir, run, device, 0, ecapa_dir, masks), key=lambda x: masks.index(x[0]["mask_bits"]))
        for r, _, got in got_rows:
            systems.append(entry(run.name, sub, "model", group, r["mask_bits"], got["talkers"], got["speaking"]))
        log(f"[demo] {run.name}: {time.time() - t0:.0f} s")
    return models, systems


def redo_models(data_path: Path, set_dir: Path, runs: Sequence[Path], device: str, ecapa_dir: str | None, log=print) -> None:
    """Score the trained runs again on the meeting already built (same audio), now with every mask in ``MASKS``."""
    import numpy as np

    data = json.loads(data_path.read_text(encoding="utf-8"))
    truth = np.array([-1 if c == "." else int(c, 36) for c in data["truth"]])
    bounds = [tuple(s["windows"]) for s in data["stretches"]]

    def entry(*a, **k):  # noqa: ANN002, ANN003, ANN202
        return system_entry(truth, bounds, len(truth), *a, **k)

    models, found = model_entries(set_dir, runs, device, ecapa_dir, entry, log)
    names = {m["run"] for m in models}
    at = next((i for i, s in enumerate(data["systems"]) if s["kind"] == "model" and s["label"] in names), len(data["systems"]))
    kept = [s for s in data["systems"] if not (s["kind"] == "model" and s["label"] in names)]
    at = min(at, len(kept))
    data["systems"] = kept[:at] + found + kept[at:]
    new = {m["run"]: m for m in models}  # keep the first (main) run first: transcribers write words for its talkers
    data["models"] = [new.pop(m["run"], m) for m in data.get("models", [])] + list(new.values())
    data["masks"] = list(MASKS)
    data_path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"[demo] {data_path}: " + ", ".join(f"{s['label']} {s['mask']} {s['acc']}" for s in found))


PUBLIC = {"moss": ("MOSS-Transcribe-Diarize", "공개 모델 · 화자 구분 + 전사, 녹음 전체"),
          "vibevoice": ("VibeVoice-ASR", "공개 모델 · 화자 구분 + 전사, 녹음 전체")}


def add_asr(data_path: Path, set_dir: Path, texts: Path | None, works: Sequence[Path], public: Sequence[Path],
            sasr: Sequence[Path] = (), log=print, talkers_of_run: str | None = None) -> dict[str, Any]:  # noqa: ANN001
    """Put what was said into the demo JSON, in ``transcribers`` (no talker strip of their own: they write words for the
    talkers of the first meeting run) and on public systems (which also find talkers):

    - ``works``: ``meeting_asr.py pieces`` folders transcribed by the frozen Qwen3-ASR into ``texts`` (ASR surface only);
    - ``sasr``: ``sasr.train --eval-set ... --keep-turns`` reports named ``<run>.json`` (separator + fine-tuned light ASR),
      or ``trackc2.train --eval-set ... --keep-turns`` reports (C2·C3: a line per talker);
    - ``public``: ``eval_hard.py segments --with-pred`` reports named ``<backend>.json`` (one model finds talkers and words).
    """
    import numpy as np

    data = json.loads(data_path.read_text(encoding="utf-8"))
    truth = np.array([-1 if c == "." else int(c, 36) for c in data["truth"]])
    bounds = [tuple(s["windows"]) for s in data["stretches"]]
    first = talkers_of_run or (data["models"][0]["run"] if data.get("models") else None)
    data["transcribers"] = []
    for s in data["systems"]:
        s.pop("asr", None)

    def talkers_of(mask: str):  # noqa: ANN202
        return next((s for s in data["systems"] if s["kind"] == "model" and s["label"] == first and s["mask"] == mask), None)

    def strip_of(ref):  # noqa: ANN001, ANN202
        """Transcribers write words for the talkers the first run found, so they show its strip and scores."""
        return {k: ref[k] for k in ("who", "also", "acc", "found", "stretches") if k in ref}

    if works:
        from meeting_asr import read_texts, score

        words = read_texts(texts)
        for work in works:
            report = score(work, set_dir, texts)
            method = json.loads((work / "source.json").read_text())["method"]
            cases = {c["case_id"]: c for c in report["cases"]}
            for line in (work / "pieces.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                mask = row["case_id"].rsplit("__m", 1)[1]
                ref = talkers_of(mask)
                if ref is None:
                    continue
                case = cases[row["case_id"]]
                data["transcribers"].append({
                    **strip_of(ref), "label": f"{first} + {report['recogniser']}", "group": "surface", "mask": mask,
                    "sub": ("GSS로 나눈 뒤" if method == "gss" else "구간을 잘라") + " 동결 전사기 그대로",
                    "cpwer": round(case["errors"] / max(case["words"], 1), 4),
                    "said": [{"talker": ref["rename"].get(str(p["talker"]), -1), "start": p["start"], "end": p["end"], "text": words[p["key"]]}
                             for p in sorted(row["pieces"], key=lambda p: p["start"])]})
                log(f"[demo] {data['transcribers'][-1]['label']} {mask}: cpWER {data['transcribers'][-1]['cpwer']}")
    for path in sasr:
        report = json.loads(path.read_text(encoding="utf-8"))
        for case in report["cases"]:
            mask = case["case_id"].rsplit("__m", 1)[1]
            ref = talkers_of(mask)
            if ref is None or "turns" not in case:
                continue
            raw = ref.get("active_talkers", [])
            data["transcribers"].append({
                **strip_of(ref), "label": path.stem, "group": "finetune", "mask": mask,
                "sub": (f"{first}의 화자 → Qwen3-ASR + LoRA가 화자마다 한 줄로 적음" if "ref" in report  # trackc2 (C2·C3) report
                        else f"{first}의 화자 → 분리기 → 경량 전사 백본(LoRA로 학습)"),
                "cpwer": round(case["errors"] / max(case["words"], 1), 4),
                "said": [{"talker": ref["rename"].get(str(raw[t["talker"]]), -1) if t["talker"] < len(raw) else -1,
                          "start": t["start"], "end": t["end"], "text": t["text"]} for t in sorted(case["turns"], key=lambda t: t["start"])]})
            log(f"[demo] {path.stem} {mask}: cpWER {data['transcribers'][-1]['cpwer']}")
    data["systems"] = [s for s in data["systems"] if s["kind"] != "public"]
    for path in public:
        case = json.loads(path.read_text(encoding="utf-8"))["cases"][0]
        pred = np.asarray(case["pred"])[: len(truth)]
        named = matched(truth, pred)
        rename = {int(p): int(n) for p, n in zip(pred, named) if p >= 0}
        label, sub = PUBLIC.get(path.stem, (path.stem, "공개 모델"))
        mask = case["case_id"].rsplit("__m", 1)[1]
        step = data["window_sec"]
        on: dict[int, list[bool]] = {}
        for seg in case["segments"]:  # windows each found talker speaks in, to show where it puts two at once
            n = rename.get(seg["talker"])
            if n is None:
                continue
            row_on = on.setdefault(n, [False] * len(truth))
            for w in range(max(0, int(seg["start"] / step)), min(len(truth), int(np.ceil(seg["end"] / step)))):
                row_on[w] = True
        data["systems"].append({"label": label, "sub": sub, "kind": "public", "group": "public", "mask": mask, "who": who(named),
                                "also": who(second(named.tolist(), on)),
                                "acc": round(float(case["spk_acc"]), 4), "found": int(case["found"]), "stretches": stretch_scores(truth, named, bounds),
                                "asr": {"cpwer": round(case["errors"] / max(case["words"], 1), 4) if "errors" in case else None,
                                        "said": [{**s, "talker": rename.get(s["talker"], -1)} for s in case["segments"] if s["text"]]}})
        log(f"[demo] {label}: Spk Acc {case['spk_acc']:.3f}, cpWER {data['systems'][-1]['asr']['cpwer']}")
    data_path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return data


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def inject(data_path: Path | None, pages: Sequence[Path]) -> None:
    """Put the demo JSON (``None``: empty) into every page between the markers."""
    text = "null" if data_path is None else json.dumps(json.loads(data_path.read_text(encoding="utf-8")), ensure_ascii=False, separators=(",", ":"))
    text = text.replace("</", "<\\/")  # never closes the script element early
    for page in pages:
        html = page.read_text(encoding="utf-8")
        a, b = html.index(START) + len(START), html.index(END)
        page.write_text(html[:a] + text + html[b:], encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--librispeech-root", type=Path, help="LibriSpeech test-clean folder (SPEAKERS.TXT beside it)")
    b.add_argument("--run", type=Path, nargs="+", help="finished meeting runs; the first is shown with 1, 2 and 4 microphones, the others with 4")
    b.add_argument("--no-models", action="store_true", help="baselines only (test)")
    b.add_argument("--work", type=Path, required=True, help="scratch folder for the rendered meeting")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--rir-engine", default="pyroomacoustics")
    b.add_argument("--synthetic", action="store_true", help="placeholder speech, for tests")
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--device", default=None)
    b.add_argument("--ecapa-dir", default=None)
    t = sub.add_parser("asr", help="add transcripts to a built demo JSON")
    t.add_argument("--json", type=Path, required=True, help="demo JSON from build (rewritten in place)")
    t.add_argument("--set", type=Path, required=True, help="the rendered meeting (<work>/demo-noisy)")
    t.add_argument("--works", type=Path, nargs="*", default=[], help="meeting_asr.py pieces folders")
    t.add_argument("--texts", type=Path, default=None, help="meeting_asr.py transcribe output")
    t.add_argument("--public", type=Path, nargs="*", default=[], help="eval_hard.py segments --with-pred reports, <backend>.json")
    t.add_argument("--sasr", type=Path, nargs="*", default=[], help="sasr.train or trackc2.train --eval-set --keep-turns reports, <run>.json")
    t.add_argument("--talkers-of", default=None, help="the run whose talkers the transcripts were made from (default: the first in the JSON)")
    r = sub.add_parser("models", help="score the trained runs again on a built demo, with every mask in MASKS")
    r.add_argument("--json", type=Path, required=True, help="demo JSON (rewritten in place; transcripts kept)")
    r.add_argument("--set", type=Path, required=True, help="the rendered meeting (<work>/demo-noisy)")
    r.add_argument("--run", type=Path, nargs="+", required=True)
    r.add_argument("--device", default=None)
    r.add_argument("--ecapa-dir", default=None)
    i = sub.add_parser("inject")
    i.add_argument("--json", type=Path, default=None, help="leave out to empty the demo")
    i.add_argument("--html", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        if not args.synthetic and args.librispeech_root is None:
            parser.error("--librispeech-root is required (or --synthetic)")
        if not args.no_models and args.run is None:
            parser.error("--run is required (or --no-models)")
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        build(args.out, args.work, [] if args.no_models else args.run, args.librispeech_root, device, args.rir_engine,
              args.synthetic, args.ecapa_dir, args.seed)
    elif args.cmd == "asr":
        if args.works and args.texts is None:
            parser.error("--texts is required with --works")
        add_asr(args.json, args.set, args.texts, args.works, args.public, args.sasr, talkers_of_run=args.talkers_of)
    elif args.cmd == "models":
        import torch

        redo_models(args.json, args.set, args.run, args.device or ("cuda" if torch.cuda.is_available() else "cpu"), args.ecapa_dir)
    else:
        inject(args.json, args.html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
