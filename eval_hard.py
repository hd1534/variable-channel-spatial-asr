#!/usr/bin/env python3
"""Score any number of talkers on the ``make_eval_hard.py`` sets (``full_audio``, not official).

Usage::

    python3 eval_hard.py cluster --set data/eval-hard-twin-noisy --system space --out runs/hard/space.json
    python3 eval_hard.py segments --set data/eval-hard-twin-noisy --segments <native_segments.jsonl> --out ...
    python3 eval_hard.py model --set data/eval-hard-twin-noisy --run runs/meeting_b --out runs/hard/meeting_b.json
    python3 eval_hard.py jobs --sets eval-hard-twin-noisy --backend moss --out <jobs.jsonl>

``cluster`` runs the untrained systems on whole sessions: ``voice`` (frozen ECAPA of
the reference microphone), ``space`` (SRP-PHAT of the active microphones) or
``fusion`` (both, equal weight), grouped by spherical k-means.  The number of
talkers is either estimated (``--count auto``, best silhouette over 2-8) or given
(``--count known``).  ``model`` runs a trained ``meeting`` run, which finds
the talkers itself.  ``segments`` scores diarizing ASR output with its own speaker
ids: nothing is folded into two slots.  ``jobs`` writes the worker's job file.

``Spk Acc``: share of labelled 0.25 s windows with the right talker under the best
one-to-one mapping; a system talker without a partner is always wrong.  ``cpWER``:
the mapping with the fewest word errors, unmatched talkers counting as insertions or
deletions.  ``count`` is the share of sessions with exactly the right number of talkers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in (None, "") and str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import spec  # noqa: E402

MAX_TALKERS = 8
WINDOW_SEC = 1.0
VAD_DB = -30.0
FLOOR_PERCENTILE, FLOOR_MARGIN_DB = 10.0, 3.0
"""Chosen on synthetic meetings (speech found 0.93, noise taken for speech 0.12), never on an evaluation set."""
MIN_TALK_SEC = 0.5
"""A system talker with less speech than this does not count (``meeting.model.decode`` asks for two windows, too)."""


SCORING = 2
"""2: overlap DER pairs the talkers once, over the whole meeting. Older model reports are scored again."""


def read_set(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = lambda name: [json.loads(x) for x in (path / name).read_text(encoding="utf-8").splitlines() if x]  # noqa: E731
    return rows("ground_truth.jsonl"), {m["case_id"]: m for m in rows("meta.jsonl")}


def truth_labels(row: Mapping[str, Any], n_frames: int):  # noqa: ANN201
    """Talker index per window, ``-1`` where unlabelled."""
    import numpy as np

    out = np.full(n_frames, -1, dtype=np.int64)
    for f in row["frames"]:
        out[int(round(f["eval_time_sec"] / spec.DELTA_T_SEC))] = int(f["speaker"].split("_")[-1])
    return out


def speaker_accuracy(truth, pred) -> float | None:  # noqa: ANN001
    """Best one-to-one mapping between any numbers of talkers.

    >>> import numpy as np
    >>> speaker_accuracy(np.array([0, 0, 1, 1, 2, -1]), np.array([5, 5, 3, 3, 3, 9]))
    0.8
    >>> speaker_accuracy(np.array([0, 0, 1, 1]), np.array([0, 1, 2, 2]))
    0.75
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    keep = truth >= 0
    if not keep.any():
        return None
    t, p = np.unique(truth[keep], return_inverse=True)[1], np.unique(pred[keep], return_inverse=True)[1]
    table = np.zeros((t.max() + 1, p.max() + 1), dtype=np.int64)
    np.add.at(table, (t, p), 1)
    i, j = linear_sum_assignment(-table)
    return float(table[i, j].sum() / keep.sum())


def diarization_error(reference, hypothesis, only=None) -> float | None:  # noqa: ANN001
    """Missed + false + confused talker time over reference talker time, ``[N, T]`` and ``[K, T]`` booleans.

    Windows with several talkers count each of them, which a one-talker-per-window score cannot see.

    >>> import numpy as np
    >>> ref = np.array([[1, 1, 1, 0], [0, 0, 1, 1]], bool)
    >>> diarization_error(ref, ref[::-1])
    0.0
    >>> diarization_error(ref, np.array([[1, 1, 1, 0], [0, 0, 0, 1]], bool))
    0.2

    ``only`` counts just those windows, with the talkers still paired over the whole meeting: a system that
    swaps two talkers where they overlap is confused there, however well the swap fits that stretch alone.

    >>> diarization_error(np.array([[1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 1, 1, 1, 1]], bool),
    ...                   np.array([[1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1]], bool), np.array([0, 0, 0, 1, 1, 0, 0], bool))
    0.5
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    counted = np.ones(reference.shape[1], dtype=bool) if only is None else only
    total = int(reference[:, counted].sum())
    if total == 0:
        return None
    overlap = reference.astype(int) @ hypothesis.astype(int).T
    i, j = linear_sum_assignment(-overlap)
    right = np.zeros(reference.shape[1], dtype=int)
    for r, h in zip(i, j):
        right += reference[r] & hypothesis[h]
    return float((np.maximum(reference.sum(0), hypothesis.sum(0)) - right)[counted].sum() / total)


def cp_word_errors(reference: Mapping[str, str], hypothesis: Mapping[str, str]) -> tuple[int, int]:
    """``(errors, reference words)`` under the cheapest mapping.

    >>> cp_word_errors({"a": "one two", "b": "red"}, {"x": "red", "y": "one two"})
    (0, 3)
    >>> cp_word_errors({"a": "one two", "b": "red"}, {"x": "one two red"})
    (2, 3)
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    from evaluate import levenshtein, tokenise

    ref, hyp = [tokenise(x) for x in reference.values()], [tokenise(x) for x in hypothesis.values()]
    n = max(len(ref), len(hyp))
    ref, hyp = ref + [tokenise("")] * (n - len(ref)), hyp + [tokenise("")] * (n - len(hyp))
    cost = np.array([[levenshtein(r, h) for h in hyp] for r in ref])
    i, j = linear_sum_assignment(cost)
    return int(cost[i, j].sum()), sum(len(r) for r in ref)


# -- untrained clustering ------------------------------------------------------


def kmeans(X, k: int, seed: int = 0, restarts: int = 10):  # noqa: ANN001, ANN201
    """Spherical k-means: labels of the best of ``restarts`` k-means++ starts."""
    import numpy as np

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        C = X[[int(rng.integers(len(X)))]]
        while len(C) < k:
            d = np.clip(1.0 - (X @ C.T).max(1), 0.0, None) + 1e-12
            C = np.vstack([C, X[int(rng.choice(len(X), p=d / d.sum()))]])
        for _ in range(50):
            lab = (X @ C.T).argmax(1)
            N = np.stack([X[lab == c].sum(0) if (lab == c).any() else C[c] for c in range(k)])
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            if np.allclose(N, C):
                break
            C = N
        score = float((X @ C.T).max(1).sum())
        if best is None or score > best[0]:
            best = (score, lab, C)
    return best[1], best[2]


def silhouette(X, lab) -> float:  # noqa: ANN001
    """Mean cosine silhouette."""
    import numpy as np

    D = 1.0 - X @ X.T
    ids = np.unique(lab)
    if len(ids) < 2:
        return -1.0
    total = np.stack([D[:, lab == c].sum(1) for c in ids], axis=1)
    size = np.array([(lab == c).sum() for c in ids])
    own = np.searchsorted(ids, lab)
    rows = np.arange(len(X))
    a = total[rows, own] / np.maximum(size[own] - 1, 1)
    other = total / size
    other[rows, own] = np.inf
    b = other.min(1)
    return float(np.where(size[own] > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0.0).mean())


def cluster(E, speech, n_talkers: int | None):  # noqa: ANN001, ANN201
    """Talker per window of unit embeddings ``[T, D]``; ``n_talkers=None`` estimates the number.

    >>> import numpy as np
    >>> e = np.eye(4)[[0] * 6 + [1] * 6 + [2] * 6] + 1e-3
    >>> e /= np.linalg.norm(e, axis=1, keepdims=True)
    >>> len(set(cluster(e, np.ones(18, bool), None).tolist()))
    3
    """
    import numpy as np

    X = E[speech] if speech.sum() >= MAX_TALKERS else E
    if n_talkers is None:
        n_talkers = max(range(2, min(MAX_TALKERS, len(X) - 1) + 1), key=lambda k: silhouette(X, kmeans(X, k)[0]))
    _, C = kmeans(X, n_talkers)
    return (E @ C.T).argmax(1)


def window_bounds(k: int, n_samples: int, sr: int, window_sec: float) -> tuple[int, int]:
    """Samples of the window centred on label window ``k``."""
    c = int((k + 0.5) * spec.DELTA_T_SEC * sr)
    return max(0, c - int(window_sec * sr / 2)), min(n_samples, c + int(window_sec * sr / 2))


def space_embeddings(x, channels: Sequence[int], mic_xy, n_frames: int, window_sec: float):  # noqa: ANN001, ANN201
    import numpy as np

    from baselines.dsp_srp_phat import response_to_distribution, srp_phat_response

    out = np.zeros((n_frames, spec.K_AZIMUTH))
    for k in range(n_frames):
        lo, hi = window_bounds(k, x.shape[1], spec.SAMPLE_RATE_HZ, window_sec)
        out[k] = np.sqrt(1.0 / spec.K_AZIMUTH) if len(channels) < 2 else np.sqrt(response_to_distribution(
            srp_phat_response(x[list(channels), lo:hi], mic_xy, tuple(channels), spec.SAMPLE_RATE_HZ), 1.0))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def voice_embeddings(wave, n_frames: int, window_sec: float, encoder):  # noqa: ANN001, ANN201
    import numpy as np
    import torch

    n = int(window_sec * spec.SAMPLE_RATE_HZ)
    chunks = np.zeros((n_frames, n), dtype=np.float32)
    share = np.ones(n_frames, dtype=np.float32)
    for k in range(n_frames):
        lo, hi = window_bounds(k, len(wave), spec.SAMPLE_RATE_HZ, window_sec)
        chunks[k, : hi - lo] = wave[lo:hi]
        share[k] = (hi - lo) / n
    out = []
    with torch.no_grad():
        for a in range(0, n_frames, 64):
            device = encoder.device
            out.append(encoder.encode_batch(torch.from_numpy(chunks[a : a + 64]).to(device),
                                            torch.from_numpy(share[a : a + 64]).to(device)).squeeze(1).cpu().numpy())
    E = np.concatenate(out)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def speech_windows(wave, n_frames: int):  # noqa: ANN001, ANN201
    """Windows with speech: within ``VAD_DB`` of the loudest, or ``FLOOR_MARGIN_DB`` above the floor where noise never falls that low.

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=16 * 4000) * 0.05; x[4 * 4000:12 * 4000] *= 6
    >>> speech_windows(x, 16).astype(int).tolist()
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    """
    import numpy as np

    g = int(round(spec.DELTA_T_SEC * spec.SAMPLE_RATE_HZ))
    rms = np.sqrt((wave[: n_frames * g].reshape(n_frames, g) ** 2).mean(1))
    cut = rms.max() * 10 ** (VAD_DB / 20)
    floor = np.percentile(rms, FLOOR_PERCENTILE)
    if floor > cut:
        cut = floor * 10 ** (FLOOR_MARGIN_DB / 20)
    return rms > cut


def _space_job(args: tuple[Any, ...]):  # noqa: ANN202
    import soundfile as sf

    path, channels, mic_xy, T, window_sec = args
    return space_embeddings(sf.read(path, dtype="float32", always_2d=True)[0].T, channels, mic_xy, T, window_sec)


def all_space_embeddings(set_dir: Path, window_sec: float, cases: Sequence[str], workers: int, cache: Path | None) -> dict[str, Any]:
    """Position embeddings of every case, in parallel; kept in ``cache`` so other settings reuse them."""
    import numpy as np

    _, meta = read_set(set_dir)
    if cache is not None and cache.is_file():
        data = np.load(cache)
        if set(cases) <= set(data.files):
            return {c: data[c] for c in cases}
    jobs = [(set_dir / meta[c]["audio"]["path"], meta[c]["active_channels"],
             [tuple(p) for p in meta[c]["mic_positions_xy_m"]], meta[c]["n_grid_points"], window_sec) for c in cases]
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers) as pool:
            out = pool.map(_space_job, jobs, chunksize=4)
    else:
        out = [_space_job(j) for j in jobs]
    result = dict(zip(cases, out))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{c: e.astype(np.float32) for c, e in result.items()})
    return result


def run_cluster(set_dir: Path, system: str, count: str, window_sec: float, limit: int = 0, workers: int = 1,
                cache_file: Path | None = None, vad: str = "energy", with_pred: bool = False) -> list[dict[str, Any]]:
    """One result per case; ``with_pred`` adds the talker chosen in every window (``pred``, for the demo)."""
    import numpy as np
    import soundfile as sf

    encoder = None
    if system != "space":
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=os.environ.get("VCSASR_ECAPA_DIR"),
                                                 run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"})
    truth, meta = read_set(set_dir)
    keep = set(list(dict.fromkeys(r["session_id"] for r in truth))[: limit or None])
    cache: dict[tuple[str, int], Any] = {}
    space = {} if system == "voice" else all_space_embeddings(
        set_dir, window_sec, [r["case_id"] for r in truth if r["session_id"] in keep], workers, cache_file)
    results = []
    for row in truth:
        if row["session_id"] not in keep:
            continue
        m = meta[row["case_id"]]
        channels, T = m["active_channels"], m["n_grid_points"]
        x = sf.read(set_dir / m["audio"]["path"], dtype="float32", always_2d=True)[0].T
        ref = min(channels)
        speech = speech_windows(x[ref], T) if vad == "energy" else truth_labels(row, T) >= 0
        parts = []
        if system != "voice":
            parts.append(space[row["case_id"]])
        if system != "space":
            key = (row["session_id"], ref)
            if key not in cache:
                cache[key] = voice_embeddings(x[ref], T, window_sec, encoder)
            parts.append(cache[key])
        E = np.concatenate([p / math.sqrt(len(parts)) for p in parts], axis=1)
        if system == "space" and len(channels) < 2:
            pred = np.zeros(T, dtype=np.int64)  # one microphone carries no direction: one talker
        else:
            pred = cluster(E, speech, row["n_talkers"] if count == "known" else None)
        results.append({"case_id": row["case_id"], "M": len(channels), "n_talkers": row["n_talkers"],
                        "spk_acc": speaker_accuracy(truth_labels(row, T), pred),
                        "found": int(len(set(pred[speech].tolist()))),
                        **({"pred": pred.tolist()} if with_pred else {})})
    return results


def truth_activity(row: Mapping[str, Any]):  # noqa: ANN201
    """``[N, windows]``: who speaks in each window, several where they overlap."""
    import numpy as np

    return np.array([[c == "1" for c in row["active"][f"spk_{k}"]] for k in range(len(row["active"]))])


def finished_run(run_dir: Path, step: int | None = None, fingerprint: str | None = None) -> dict[str, Any]:
    """Best step and the thresholds chosen on validation sessions *for those weights*; a run still training is refused.

    ``best.pt`` changes while a run trains and ``summary.json`` only when it ends, so the thresholds of an
    earlier end must not be put on newer weights."""
    try:
        s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit(f"{run_dir.name}: no summary.json, the run has not finished") from None
    if (step is not None and s["best_step"] != step) or (fingerprint is not None and s["fingerprint"] != fingerprint):
        raise SystemExit(f"{run_dir.name}: best.pt (step {step}) is not the one summary.json describes (step {s['best_step']}); finish the run")
    return {"best_step": s["best_step"], "thresholds": {k: s["thresholds"][k] for k in ("exist_at", "speak_at")}}


def trained_answers(set_dir: Path, run_dir: Path, device: str, limit: int = 0, ecapa_dir: str | None = None,
                    masks: Sequence[str] | None = None):  # noqa: ANN201
    """``(truth row, meta row, answer)`` of a trained ``meeting`` run for every case; it estimates the number of talkers itself."""
    import soundfile as sf
    import torch

    from meeting.model import VoiceEncoder, decode, features
    from meeting.train import autocast, load_best, run_model

    model, cfg, weights = load_best(run_dir, device)
    cut = finished_run(run_dir, weights["step"], cfg.fingerprint())["thresholds"]
    encoder = VoiceEncoder(cfg.voice, device, ecapa_dir, cfg.asr) if cfg.use_voice else None
    truth, meta = read_set(set_dir)
    keep = set(list(dict.fromkeys(r["session_id"] for r in truth))[: limit or None])
    for row in truth:
        if row["session_id"] not in keep or (masks and row["mask_bits"] not in masks):
            continue
        m = meta[row["case_id"]]
        audio = torch.from_numpy(sf.read(set_dir / m["audio"]["path"], dtype="float32", always_2d=True)[0].T)[None].to(device)
        mask = torch.zeros(1, spec.N_CHANNELS_MAX, dtype=torch.bool, device=device)
        mask[0, m["active_channels"]] = True
        mic_xy = torch.tensor([m["mic_positions_xy_m"]], dtype=torch.float32, device=device)
        with torch.no_grad():
            b = {**features(audio * mask[..., None], mask, encoder), "mic_xy": mic_xy, "mask": mask}
            with autocast(device):
                got = decode(run_model(model, b), **cut)[0]
        yield row, m, got


def run_trained(set_dir: Path, run_dir: Path, device: str, limit: int = 0, ecapa_dir: str | None = None) -> list[dict[str, Any]]:
    from meeting.train import azimuth_error

    results = []
    for row, m, got in trained_answers(set_dir, run_dir, device, limit, ecapa_dir):
        labels = truth_labels(row, m["n_grid_points"])[: len(got["talkers"])]
        result = {"case_id": row["case_id"], "M": len(m["active_channels"]), "n_talkers": row["n_talkers"],
                  "spk_acc": speaker_accuracy(labels, got["talkers"]), "found": got["n"]}
        if "active" in row:
            ref = truth_activity(row)[:, : got["speaking"].shape[1]]
            result["der"] = diarization_error(ref, got["speaking"])
            both = ref.sum(0) >= 2
            if both.any():
                result["der_overlap"] = diarization_error(ref, got["speaking"], both)
        if result["M"] >= 2:
            import numpy as np

            xy = np.zeros((row["n_talkers"], 2))
            for name, t in row["talkers"].items():
                a = math.radians(t["azimuth_deg"])
                xy[int(name.split("_")[-1])] = t["distance_m"] * math.cos(a), t["distance_m"] * math.sin(a)
            result["azimuth"] = azimuth_error(labels, got, xy)
        results.append(result)
    return results


def run_segments(set_dir: Path, segments_path: Path, partial: bool = False, with_pred: bool = False) -> list[dict[str, Any]]:
    """Score native segments; every case uses the recording of its reference microphone.

    ``with_pred`` also keeps the talker of every window and the segments (talker numbered as in ``pred``), for the demo.
    """
    import numpy as np

    from modern_asr import moss_resync_rows, normalize_segments
    from track_b import clean_segments

    by_job = {}
    for line in segments_path.read_text(encoding="utf-8").splitlines():
        job = json.loads(line)
        if job["set"] == set_dir.name:
            by_job[job["session_id"], job["channel"]] = job
    # a system that writes text and returns none missed every word; one that never writes text has no cpWER
    transcribes = any("MOSS" in j["backend"] or any(s.get("text") for s in j["segments"]) for j in by_job.values())
    truth, meta = read_set(set_dir)
    results = []
    for row in truth:
        m = meta[row["case_id"]]
        job = by_job.get((row["session_id"], min(m["active_channels"])))
        if job is None:
            if partial:
                continue
            raise SystemExit(f"no output for {row['session_id']} channel {min(m['active_channels'])}")
        segments = list(job["segments"])
        if "MOSS" in job["backend"]:
            resynced = normalize_segments(moss_resync_rows(job.get("raw_text", "")), m["session_length_sec"])
            segments = resynced if len(resynced) > len(segments) else segments
        segments = clean_segments(segments)
        ids = {s: i for i, s in enumerate(dict.fromkeys(s["speaker_id"] for s in segments))}
        T = m["n_grid_points"]
        cover = np.zeros((T, max(1, len(ids))))
        for s in segments:
            for k in range(T):
                lo, hi = k * spec.DELTA_T_SEC, (k + 1) * spec.DELTA_T_SEC
                cover[k, ids[s["speaker_id"]]] += max(0.0, min(hi, s["end_time"]) - max(lo, s["start_time"]))
        pred = cover.argmax(1)
        last = int(pred[np.flatnonzero(cover.max(1) > 0)[0]]) if (cover.max(1) > 0).any() else 0
        for k in range(T):  # silent windows repeat the previous talker, as in track_b
            last = int(pred[k]) if cover[k].max() > 0 else last
            pred[k] = last
        texts: dict[str, list[str]] = {}
        for s in sorted(segments, key=lambda s: s["start_time"]):
            if s["text"]:
                texts.setdefault(str(s["speaker_id"]), []).append(s["text"])
        result = {"case_id": row["case_id"], "M": len(m["active_channels"]), "n_talkers": row["n_talkers"],
                  "spk_acc": speaker_accuracy(truth_labels(row, T), pred), "found": int((cover.sum(0) >= MIN_TALK_SEC).sum()) if ids else 0}
        if transcribes:
            result["errors"], result["words"] = cp_word_errors(row["final_transcripts_reference"],
                                                               {k: " ".join(v) for k, v in texts.items()})
        if with_pred:
            result["pred"] = pred.tolist()
            result["segments"] = [{"talker": ids[s["speaker_id"]], "start": round(float(s["start_time"]), 2),
                                   "end": round(float(s["end_time"]), 2), "text": s["text"]} for s in sorted(segments, key=lambda s: s["start_time"])]
        results.append(result)
    return results


def summarise(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Means by number of microphones, by microphone mask and by number of talkers."""
    import numpy as np

    def mask_of(r: Mapping[str, Any]) -> str:
        return r["case_id"].rsplit("__m", 1)[1]

    def block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        acc = [r["spk_acc"] for r in rows if r["spk_acc"] is not None]
        out = {"n": len(rows), "spk_acc": round(float(np.mean(acc)), 4) if acc else None,
               "count": round(float(np.mean([r["found"] == r["n_talkers"] for r in rows])), 4)}
        az = [r["azimuth"] for r in rows if r.get("azimuth") is not None]
        if az:
            out["azimuth_mae_deg"] = round(float(np.mean(az)), 2)
        for key in ("der", "der_overlap"):
            values = [r[key] for r in rows if r.get(key) is not None]
            if values:
                out[key] = round(float(np.mean(values)), 4)
        words = sum(r.get("words", 0) for r in rows)
        if words:
            out["cpwer"] = round(sum(r.get("errors", 0) for r in rows) / words, 4)
        return out

    return {"all": block(results),
            "by_M": {str(m): block([r for r in results if r["M"] == m]) for m in sorted({r["M"] for r in results})},
            "by_mask": {b: block([r for r in results if mask_of(r) == b]) for b in sorted({mask_of(r) for r in results})},
            "by_talkers": {str(n): block([r for r in results if r["n_talkers"] == n])
                           for n in sorted({r["n_talkers"] for r in results})},
            "by_talkers_and_M": {f"{n}/{m}": block([r for r in results if r["n_talkers"] == n and r["M"] == m])
                                 for n in sorted({r["n_talkers"] for r in results})
                                 for m in sorted({r["M"] for r in results})}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    c = sub.add_parser("cluster")
    c.add_argument("--set", type=Path, required=True)
    c.add_argument("--system", choices=("voice", "space", "fusion"), required=True)
    c.add_argument("--count", choices=("auto", "known"), default="auto")
    c.add_argument("--window", type=float, default=WINDOW_SEC)
    c.add_argument("--limit", type=int, default=0, help="first N sessions; 0 = all")
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--vad", choices=("energy", "oracle"), default="energy", help="oracle uses the reference speech: an upper bound")
    c.add_argument("--space-cache", type=Path, default=None, help="npz of position embeddings, reused when complete")
    c.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("model")
    t.add_argument("--set", type=Path, required=True)
    t.add_argument("--run", type=Path, required=True)
    t.add_argument("--device", default=None)
    t.add_argument("--ecapa-dir", default=None)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("segments")
    s.add_argument("--set", type=Path, required=True)
    s.add_argument("--segments", type=Path, required=True)
    s.add_argument("--partial", action="store_true", help="skip cases whose recording was not run")
    s.add_argument("--with-pred", action="store_true", help="keep the talker per window and the segments (demo)")
    s.add_argument("--out", type=Path, required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--sets", nargs="+", required=True)
    j.add_argument("--backend", required=True)
    j.add_argument("--data-root", type=Path, default=Path("data"))
    j.add_argument("--limit", type=int, default=0, help="first N sessions per set; 0 = all")
    j.add_argument("--channels", nargs="+", type=int, default=None, help="only these recordings, e.g. 0")
    j.add_argument("--max-new-tokens", type=int, default=4096)
    j.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "jobs":
        from mono_baselines import build_jobs

        jobs = build_jobs(args.data_root, args.sets, args.backend, args.limit, args.max_new_tokens)
        jobs = [x for x in jobs if args.channels is None or x["channel"] in args.channels]
        for job in jobs:
            job["contract"]["speaker_policy"] = "native"
        args.out.write_text("".join(json.dumps(x) + "\n" for x in jobs), encoding="utf-8")
        return 0
    if args.action == "cluster":
        results = run_cluster(args.set, args.system, args.count, args.window, args.limit, args.workers, args.space_cache, args.vad)
    elif args.action == "model":
        import torch

        results = run_trained(args.set, args.run, args.device or ("cuda" if torch.cuda.is_available() else "cpu"), args.limit,
                              args.ecapa_dir)
    else:
        results = run_segments(args.set, args.segments, args.partial, args.with_pred)
    used = finished_run(args.run) if args.action == "model" else {}
    report = {"scoring": SCORING, **used, "set": args.set.name, "observation_mode": "full_audio", "official": False,
              "system": getattr(args, "system", None) or (args.run.name if args.action == "model" else str(args.segments)),
              "count": getattr(args, "count", "estimated"), "summary": summarise(results), "cases": results}
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
