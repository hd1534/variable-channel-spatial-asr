#!/usr/bin/env python3
"""Progress of the Colab trainings, read from the personal Drive backup (run it yourself: it uses your Drive authorization).

    python3 watch_runs.py              # once
    python3 watch_runs.py --every 5    # again every five minutes; stop with Ctrl-C

Downloads only the logs of the runs (each Colab session backs them up every two minutes), never weights or data.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = ("meeting_b", "meeting_b12", "meeting_voice", "meeting_b_nolevel", "meeting_h", "meeting_b_big", "meeting_h_big", "c2", "c3")
OLD_RUNS = ("voice_only", "space_only", "naive_fusion", "proposed_carry", "proposed_reset", "proposed_carry_nodrop", "track_a",
            "track_a_spatial", "track_c", "track_c_mono", "smoke_real", "meeting_smoke", "meeting_t4", "meeting_h_smoke", "c3_smoke")
SKIP = ["models", "cache", "rirbanks", "eval", "mono_baselines", "asr_cache", "asr_comparison.json", "hard", "trackc",
        *[f"runs/{n}" for n in OLD_RUNS], *[f"runs/{n}/{f}" for n in RUNS for f in ("ckpt.pt", "best.pt")]]


def progress(run: Path, now: float) -> list[str]:
    """Lines to print for one run directory."""
    log = run / "metrics.jsonl"
    if not log.is_file():
        return []
    rows = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a line that was being written
    train = [r for r in rows if r.get("kind") == "train"]
    if not train:
        return [f"{run.name:<20} started"]
    last = train[-1]
    try:
        total = json.loads((run / "config.json").read_text(encoding="utf-8"))["max_steps"]
    except (OSError, ValueError, KeyError):
        total = last["step"]
    left = (total - last["step"]) * last.get("step_sec", 0) / 3600
    done = " finished" if (run / "summary.json").is_file() else f" about {left:.1f} h of training left"
    loss = last.get("loss", last.get("text"))
    out = [f"{run.name:<20} {last['step']:>6}/{total} loss {loss:.3f} {last.get('step_sec', 0):.2f}s/step, log {(now - last['time']) / 60:.0f} min old,{done}"]
    for r in [r for r in rows if r.get("kind") == "val"][-3:]:
        if "easy" in r:
            part = lambda k: " ".join(f"M{m}:{v['acc']:.3f}" for m, v in r[k]["by_M"].items())  # noqa: E731
            out.append(f"    step {r['step']:>6} val {r['score']:.4f} | easy {part('easy')} | twin {part('twin')}")
        else:
            out.append(f"    step {r['step']:>6} WER " + " ".join(f"{k} {v:.3f}" for k, v in r.items() if k not in ("step", "time", "kind")))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--every", type=float, default=0.0, help="minutes between updates; 0 = once")
    parser.add_argument("--auth", default="runs/private/drive-auth.json")
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "live")
    parser.add_argument("--no-download", action="store_true", help="only show what was downloaded before")
    args = parser.parse_args()
    while True:
        if not args.no_download:
            command = [sys.executable, "drive_storage.py", "export", "--auth", args.auth, "--out", str(args.out)]
            for s in SKIP:
                command += ["--skip", s]
            result = subprocess.run(command, cwd=HERE, capture_output=True, text=True)
            if result.returncode:
                print((result.stderr or result.stdout).strip().splitlines()[-1], file=sys.stderr)
        print(time.strftime("== %m-%d %H:%M"))
        lines = [x for n in RUNS for x in progress(args.out / "runs" / n, time.time())]
        print("\n".join(lines) if lines else "no logs yet", flush=True)
        if not args.every:
            return 0
        time.sleep(args.every * 60)


if __name__ == "__main__":
    raise SystemExit(main())
