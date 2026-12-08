#!/usr/bin/env python3
"""From "who spoke when" to words: cut or separate each talker's speech, transcribe it, score cpWER.

    python3 meeting_asr.py pieces --set data/eval-hard-overlap-noisy --run runs/meeting_b --method gss --work W
    <qwen venv>/python meeting_asr.py transcribe --works W ... --texts texts.jsonl --device cuda
    python3 meeting_asr.py activity --set ... --run ... --out activity.jsonl   # for trackc2, which needs no pieces
    python3 meeting_asr.py score --work W --set data/eval-hard-overlap-noisy --texts texts.jsonl --out W/score.json

The transcriber is the frozen Qwen3-ASR for every system, so differences come from who spoke when (``--run``, or
``--oracle`` for the reference, an upper bound) and from the sound it is given: ``cut`` is the reference
microphone between the turn's ends, ``gss`` the turn separated with the given microphones (:mod:`gss`; two or
more).  Pieces are stored once per distinct sound.  ``full_audio``, not official.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, "") and str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import spec  # noqa: E402

MERGE_GAP_SEC = 0.5
PAD_SEC = 0.1
MIN_PIECE_SEC = 0.25
MAX_PIECE_SEC = 30.0


def to_segments(active, limit_sec: float) -> list[tuple[float, float]]:  # noqa: ANN001
    """Runs of ``[windows]`` booleans, joined over short gaps and widened a little.

    >>> to_segments([0, 1, 1, 0, 1, 0, 0, 0, 1], 2.25)
    [(0.15, 1.35), (1.9, 2.25)]
    """
    runs: list[list[float]] = []
    for k, on in enumerate(active):
        if on:
            start = k * spec.DELTA_T_SEC
            if runs and start - runs[-1][1] < MERGE_GAP_SEC:
                runs[-1][1] = start + spec.DELTA_T_SEC
            else:
                runs.append([start, start + spec.DELTA_T_SEC])
    out = []
    for a, b in runs:
        a, b = max(0.0, a - PAD_SEC), min(limit_sec, b + PAD_SEC)
        while b - a > MAX_PIECE_SEC:
            out.append((round(a, 3), round(a + MAX_PIECE_SEC, 3)))
            a += MAX_PIECE_SEC
        if b - a >= MIN_PIECE_SEC:
            out.append((round(a, 3), round(b, 3)))
    return out


def make_pieces(set_dir: Path, work: Path, method: str, run: Path | None, device: str, limit: int = 0, ecapa_dir: str | None = None,
                masks: Sequence[str] | None = None) -> int:
    """Write every piece of sound and ``pieces.jsonl``; ``run=None`` takes the reference activity."""
    import numpy as np
    import soundfile as sf
    import torch

    from eval_hard import finished_run, read_set, trained_answers, truth_activity
    from gss import separate

    (work / "audio").mkdir(parents=True, exist_ok=True)
    if run is None:
        truth, meta = read_set(set_dir)
        keep = set(list(dict.fromkeys(r["session_id"] for r in truth))[: limit or None])
        answers = ((r, meta[r["case_id"]], {"speaking": truth_activity(r)}) for r in truth
                   if r["session_id"] in keep and (not masks or r["mask_bits"] in masks))
    else:
        answers = trained_answers(set_dir, run, device, limit, ecapa_dir, masks)
    rows, n = [], 0
    for row, m, got in answers:
        channels = list(m["active_channels"])
        if method == "gss" and len(channels) < 2:
            continue
        x = sf.read(set_dir / m["audio"]["path"], dtype="float32", always_2d=True)[0].T
        speaking = np.asarray(got["speaking"], dtype=bool)
        turns = [(k, a, b) for k in range(len(speaking)) for a, b in to_segments(speaking[k], m["session_length_sec"])]
        if method == "gss":
            sounds = [y.cpu().numpy() for y in separate(torch.from_numpy(x[channels]).to(device), torch.from_numpy(speaking).to(device), turns)]
        else:
            sounds = [x[channels[0], int(a * spec.SAMPLE_RATE_HZ) : int(b * spec.SAMPLE_RATE_HZ)] for _, a, b in turns]
        pieces = []
        for (k, a, b), y in zip(turns, sounds):
            peak = float(np.abs(y).max()) if len(y) else 0.0
            pcm = np.round(y / max(peak, 1e-6) * 0.5 * 32767).astype(np.int16)  # beamformers change the level
            key = hashlib.sha256(pcm.tobytes()).hexdigest()[:24]
            path = work / "audio" / f"{key}.wav"
            if not path.is_file():
                sf.write(path, pcm, spec.SAMPLE_RATE_HZ, subtype="PCM_16")
            pieces.append({"talker": k, "start": a, "end": b, "key": key})
            n += 1
        rows.append({"case_id": row["case_id"], "M": len(channels), "n_talkers": row["n_talkers"], "found": len(speaking), "pieces": pieces})
    (work / "pieces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (work / "source.json").write_text(json.dumps({"set": set_dir.name, "method": method, "system": "oracle" if run is None else run.name,
                                                  **({} if run is None else finished_run(run))}) + "\n")
    print(f"[meeting_asr] {set_dir.name} {method}: {len(rows)} cases, {n} pieces", flush=True)
    return n


def write_activity(set_dir: Path, out: Path, run: Path | None, device: str, limit: int = 0, ecapa_dir: str | None = None,
                   masks: Sequence[str] | None = None) -> int:
    """Who speaks in each 0.25 s window of every case, for ``trackc2``; ``run=None`` takes the reference."""
    import numpy as np

    from eval_hard import read_set, trained_answers, truth_activity

    rows = []
    if run is None:
        truth = read_set(set_dir)[0]
        keep = set(list(dict.fromkeys(r["session_id"] for r in truth))[: limit or None])
        answers = ((r, {"speaking": truth_activity(r)}) for r in truth if r["session_id"] in keep and (not masks or r["mask_bits"] in masks))
    else:
        answers = ((r, got) for r, _, got in trained_answers(set_dir, run, device, limit, ecapa_dir, masks))
    for row, got in answers:
        speaking = np.asarray(got["speaking"], dtype=bool)
        rows.append({"case_id": row["case_id"], "active": ["".join("01"[int(v)] for v in a) for a in speaking if a.any()]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def read_texts(path: Path) -> dict[str, str]:
    """Transcripts by piece; a line cut by a crash is ignored (and done again)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        try:
            row = json.loads(line)
            out[row["key"]] = row["text"]
        except (ValueError, KeyError):
            continue
    return out


def transcribe(works: Sequence[Path], texts: Path, recognize, log=print) -> int:  # noqa: ANN001
    """Add the transcript of every piece that has none; ``recognize(waveform, rate)`` returns text."""
    import soundfile as sf

    done = read_texts(texts)
    todo = {p["key"]: w / "audio" / f"{p['key']}.wav" for w in works
            for line in (w / "pieces.jsonl").read_text(encoding="utf-8").splitlines() for p in json.loads(line)["pieces"]}
    todo = {k: p for k, p in todo.items() if k not in done}
    texts.parent.mkdir(parents=True, exist_ok=True)
    torn = texts.is_file() and texts.stat().st_size > 0 and not texts.read_bytes().endswith(b"\n")
    with texts.open("a", encoding="utf-8") as fh:
        if torn:
            fh.write("\n")
        for i, (key, path) in enumerate(todo.items(), 1):
            fh.write(json.dumps({"key": key, "text": recognize(sf.read(path, dtype="float32")[0], spec.SAMPLE_RATE_HZ)}) + "\n")
            if i % 50 == 0 or i == len(todo):
                fh.flush()
                log(f"[meeting_asr] {i}/{len(todo)}", flush=True)
    return len(todo)


def same_recogniser(texts: Path, size: str) -> None:
    """Pieces are keyed by their sound alone, so one texts file must hold one recogniser's words."""
    mark = texts.with_name(texts.name + ".recogniser")
    if mark.is_file() and mark.read_text().strip() != size:
        raise SystemExit(f"{texts} holds Qwen3-ASR-{mark.read_text().strip()} transcripts; give another --texts")
    if not mark.is_file() and texts.is_file() and texts.stat().st_size and size != "1.7B":
        raise SystemExit(f"{texts} was written before recognisers were marked (1.7B); give another --texts")
    texts.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text(size + "\n")


def score(work: Path, set_dir: Path, texts: Path) -> dict[str, Any]:
    from eval_hard import cp_word_errors, read_set, summarise

    text = read_texts(texts)
    truth = {r["case_id"]: r for r in read_set(set_dir)[0]}
    cases = []
    for line in (work / "pieces.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        spoken: dict[str, list[str]] = {}
        for p in sorted(row["pieces"], key=lambda p: p["start"]):
            if p["key"] not in text:
                raise SystemExit(f"{work}: piece {p['key']} has no transcript")
            spoken.setdefault(str(p["talker"]), []).append(text[p["key"]])
        errors, words = cp_word_errors(truth[row["case_id"]]["final_transcripts_reference"], {k: " ".join(v) for k, v in spoken.items()})
        cases.append({"case_id": row["case_id"], "M": row["M"], "n_talkers": row["n_talkers"], "spk_acc": None, "found": row["found"],
                      "errors": errors, "words": words})
    mark = texts.with_name(texts.name + ".recogniser")
    return {**json.loads((work / "source.json").read_text()), "observation_mode": "full_audio", "official": False,
            "recogniser": "Qwen3-ASR-" + (mark.read_text().strip() if mark.is_file() else "1.7B"),
            "summary": summarise(cases), "cases": cases}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("pieces")
    p.add_argument("--set", type=Path, required=True)
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--run", type=Path)
    who.add_argument("--oracle", action="store_true")
    p.add_argument("--method", choices=("cut", "gss"), required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--masks", nargs="+", choices=spec.EVAL_MASKS, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--ecapa-dir", default=None)
    a = sub.add_parser("activity")
    a.add_argument("--set", type=Path, required=True)
    who = a.add_mutually_exclusive_group(required=True)
    who.add_argument("--run", type=Path)
    who.add_argument("--oracle", action="store_true")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--masks", nargs="+", choices=spec.EVAL_MASKS, default=None)
    a.add_argument("--device", default=None)
    a.add_argument("--ecapa-dir", default=None)
    t = sub.add_parser("transcribe")
    t.add_argument("--works", nargs="+", type=Path, required=True)
    t.add_argument("--texts", type=Path, required=True)
    t.add_argument("--device", default="cuda")
    t.add_argument("--size", choices=("1.7B", "0.6B"), default="1.7B", help="0.6B: the phone model's recogniser (meeting_m)")
    s = sub.add_parser("score")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--set", type=Path, required=True)
    s.add_argument("--texts", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "activity":
        import torch

        n = write_activity(args.set, args.out, args.run, args.device or ("cuda" if torch.cuda.is_available() else "cpu"), args.limit,
                           args.ecapa_dir, args.masks)
        print(f"[meeting_asr] activity of {n} cases")
    elif args.action == "pieces":
        import torch

        make_pieces(args.set, args.work, args.method, args.run, args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
                    args.limit, args.ecapa_dir, args.masks)
    elif args.action == "transcribe":
        from modern_asr import QwenASR

        same_recogniser(args.texts, args.size)
        transcribe(args.works, args.texts, QwenASR(args.device, args.size).transcribe)
    else:
        report = score(args.work, args.set, args.texts)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"]["by_mask"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
