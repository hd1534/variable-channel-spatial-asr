#!/usr/bin/env python3
"""The meeting demo of the web page (chapter 13): who spoke when, from the truth and from trained models.

    python3 demo.py build --hard-root /content/hard --runs runs/meeting_b runs/meeting_b_nolevel --out demo.json
    python3 demo.py inject --json demo.json --html docs/index.html ../submission/Team_황재현_202126887.html

``build`` runs every model on every session of the demo sets with one and with four microphones, scores each
case, and keeps one session per set by a fixed rule: among sessions with 3 or 4 talkers, the one whose score
(first model, four microphones) is closest to that model's average on the set; ties go to the lower session id.
So the examples are typical, not the best ones, and the averages over the whole set are kept beside them.
Microphone 0 of each kept session is stored as a 32 kbit/s MP3 (``ffmpeg``) inside the JSON.

``inject`` writes the JSON between the ``demo-data`` markers of the pages, so that the page stays one file.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, "") and str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import spec  # noqa: E402

VERSION = 1
SETS = ("easy-noisy", "twin-noisy", "together-noisy", "overlap-noisy")
MASKS = ("1000", "1111")
TALKERS = (3, 4)
N_PEAKS = 480
START, END = "<script type=\"application/json\" id=\"demo-data\">", "</script><!-- /demo-data -->"


def who(labels) -> str:  # noqa: ANN001
    """Talker per window as text: ``.`` for nobody, ``0``-``9`` then ``a``-``z``.

    >>> who([-1, 0, 0, 11])
    '.00b'
    """
    return "".join("." if k < 0 else "0123456789abcdefghijklmnopqrstuvwxyz"[k] for k in labels)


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


def build(hard_root: Path, runs: Sequence[Path], out: Path, device: str, sets: Sequence[str] = SETS, masks: Sequence[str] = MASKS,
          ecapa_dir: str | None = None, limit: int = 0, log=print) -> dict[str, Any]:  # noqa: ANN001
    import numpy as np
    import soundfile as sf

    from eval_hard import finished_run, read_set, speaker_accuracy, trained_answers, truth_labels
    from meeting.train import commit

    models = [{"run": r.name, **finished_run(r)} for r in runs]
    overall: dict[str, dict[str, dict[str, float]]] = {}
    examples = []
    for name in sets:
        set_dir = hard_root / f"eval-hard-{name}"
        truth, meta = read_set(set_dir)
        answers: dict[tuple[str, str, str], Any] = {}  # (run, session, mask) -> (talkers per window, acc, found)
        for run in runs:
            t0 = time.time()
            for row, m, got in trained_answers(set_dir, run, device, limit, ecapa_dir, masks):
                labels = truth_labels(row, m["n_grid_points"])
                pred = np.asarray(got["talkers"])[: len(labels)]
                answers[run.name, row["session_id"], row["mask_bits"]] = (pred, speaker_accuracy(labels, pred), int(got["n"]))
            log(f"[demo] {name} {run.name}: {time.time() - t0:.0f} s")
        overall[name] = {r.name: {mask: round(float(np.mean([a[1] for k, a in answers.items() if k[0] == r.name and k[2] == mask])), 4)
                                  for mask in masks} for r in runs}
        rows = {r["session_id"]: r for r in truth if r["mask_bits"] == masks[-1]}
        first, wide = runs[0].name, masks[-1]
        pool = sorted(s for s, r in rows.items() if r["n_talkers"] in TALKERS and (first, s, wide) in answers) or sorted(
            s for s in rows if (first, s, wide) in answers)
        mean = overall[name][first][wide]
        session = min(pool, key=lambda s: (abs(answers[first, s, wide][1] - mean), s))
        row, m = rows[session], meta[rows[session]["case_id"]]
        labels = truth_labels(row, m["n_grid_points"])
        wave = sf.read(set_dir / m["audio"]["path"], dtype="float32", always_2d=True)[0][:, 0]
        said = row.get("final_transcripts_reference", {})
        talkers = [{"azimuth_deg": round(t["azimuth_deg"], 1), "distance_m": round(t["distance_m"], 2), "text": said.get(k, "")}
                   for k, t in sorted(row["talkers"].items(), key=lambda kv: int(kv[0].split("_")[-1]))]
        systems = []
        for run in runs:
            for mask in masks:
                pred, acc, found = answers[run.name, session, mask]
                systems.append({"run": run.name, "mask": mask, "who": who(matched(labels, pred)), "acc": round(float(acc), 4), "found": found})
        examples.append({"set": name, "session": session, "n_talkers": row["n_talkers"], "seconds": m["session_length_sec"],
                         "window_sec": spec.DELTA_T_SEC, "snr_db": row.get("snr_db"), "talkers": talkers, "truth": who(labels),
                         "peaks": peaks(wave), "audio": mp3(wave, spec.SAMPLE_RATE_HZ), "systems": systems})
        log(f"[demo] {name}: session {session} ({row['n_talkers']} talkers), {first} {wide} {answers[first, session, wide][1]:.3f} vs mean {mean:.3f}")
    data = {"version": VERSION, "commit": commit(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "models": models, "masks": list(masks), "sets": list(sets), "talkers_kept": list(TALKERS),
            "sessions_per_set": len({k[1] for k in answers}), "overall": overall, "examples": examples}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"[demo] {out}: {out.stat().st_size / 1e6:.2f} MB")
    return data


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
    b.add_argument("--hard-root", type=Path, required=True, help="folder holding eval-hard-<set> folders")
    b.add_argument("--runs", type=Path, nargs="+", required=True, help="finished meeting runs; the first one picks the examples")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--sets", nargs="+", default=list(SETS))
    b.add_argument("--masks", nargs="+", default=list(MASKS))
    b.add_argument("--limit", type=int, default=0, help="first sessions of each set only (0: all)")
    b.add_argument("--device", default=None)
    b.add_argument("--ecapa-dir", default=None)
    i = sub.add_parser("inject")
    i.add_argument("--json", type=Path, default=None, help="leave out to empty the demo")
    i.add_argument("--html", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        build(args.hard_root, args.runs, args.out, device, args.sets, args.masks, args.ecapa_dir, args.limit)
    else:
        inject(args.json, args.html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
