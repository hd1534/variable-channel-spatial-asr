#!/usr/bin/env python3
"""Train Track C2/C3 and score it on the 2-6 talker sets (Qwen venv).

    python3 -m trackc2.train --config configs/trackc2/c2.json --data-root DATA --run-dir RUNS/c2 --bank-root BANKS \\
        --alignments ALIGN/train-clean-100.jsonl ALIGN/dev-clean.jsonl
    python3 -m trackc2.train ... --config configs/trackc2/c3.json --run-dir RUNS/c3 --start-from RUNS/c2/best.pt
    python3 -m trackc2.train ... --eval-set DATA/eval-hard-overlap-noisy --activity ACT.jsonl --out SCORE.json

``--activity`` is who spoke when, written by ``meeting_asr.py activity`` from a ``meeting`` run (or the reference).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, "") and str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from meeting.bank import MeetingBank, build  # noqa: E402
from meeting.train import atomic_save, commit, lr_at, write_json  # noqa: E402
from trackc.scenes import aligned_corpus, load_alignments  # noqa: E402
from trackc2.config import StreamConfig  # noqa: E402
from trackc2.model import StreamASR, load, whole_seconds  # noqa: E402
from trackc2.scenes import WordSessions, WordStream, collate, disturb, states, to_audio_tokens  # noqa: E402


def corpora(cfg: StreamConfig, data_root: Path, alignments: dict[str, Any]) -> tuple[Any, Any]:
    from training.corpus import SpeechCorpus, eval_t2_speakers, librispeech_corpus, synthetic_corpus

    if cfg.synthetic:
        train, val = synthetic_corpus(12, 8, "train"), synthetic_corpus(8, 8, "val")
    else:
        by_speaker: dict[str, Any] = {}
        sex: dict[str, str] = {}
        for root in cfg.train_roots:
            part = librispeech_corpus(data_root / root)
            by_speaker.update(part.by_speaker)
            sex.update(part.sex)
        train = SpeechCorpus(by_speaker, sex=sex)
        val = librispeech_corpus(data_root / cfg.val_root, exclude_eval_split=True)
        if set(train.speakers) & set(val.speakers) or (set(train.speakers) | set(val.speakers)) & eval_t2_speakers():
            raise ValueError("training, validation and evaluation must not share speakers")
    return aligned_corpus(train, alignments), aligned_corpus(val, alignments)


def ensure_alignments(cfg: StreamConfig, data_root: Path, files: Sequence[Path], device: str, run=subprocess.run) -> list[Path]:  # noqa: ANN001
    """Word times of every training corpus beside the first file; a corpus without them, or half done, is aligned first."""
    if cfg.synthetic or not files:
        return list(files)
    out = list(files)
    for root in cfg.train_roots:
        path = files[0].parent / f"{Path(root).name}.jsonl"
        run([sys.executable, "-m", "trackc.align", "--corpus", str(data_root / root), "--out", str(path), "--device", device], check=True)
        if path not in out:
            out.append(path)
    return out


def rows_of(batch: dict[str, Any], device: str, rng: random.Random | None, disturb_prob: float) -> dict[str, Any]:
    """One row per talker: the sound of its meeting, its states (with mistakes if ``rng``) and its words."""
    from training.render import render_batch

    moved = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
    with torch.no_grad():
        audio = render_batch(moved)["audio"]
    ref = moved["mask"].float().argmax(1)
    wave, n_tokens = whole_seconds(audio[torch.arange(len(audio), device=audio.device), ref])
    owner, given, truth, words = [], [], [], []
    for b, spoken in enumerate(batch["words"]):
        activity = batch["activity"][b, : len(spoken)].bool()
        told = disturb(activity, rng) if rng is not None and rng.random() < disturb_prob else activity
        owner += [b] * len(spoken)
        given.append(to_audio_tokens(states(told), n_tokens))
        truth.append(to_audio_tokens(states(activity), n_tokens))
        words += spoken
    return {"wave": wave, "owner": torch.tensor(owner, device=device), "state": torch.cat(given).to(device),
            "true_state": torch.cat(truth).to(device), "words": words}


def validate(model: StreamASR, cfg: StreamConfig, corpus: Any, bank: str, alignments: dict[str, Any], device: str) -> dict[str, float]:
    """Word error rate with the reference states and with a diarizer's mistakes, apart for meetings with overlap."""
    from evaluate import levenshtein, tokenise

    model.eval()
    sums: dict[str, list[int]] = {}
    data = WordSessions(cfg, corpus, bank, alignments)
    for i in range(len(data)):
        batch = collate([data[i]])
        for kind, rng in (("reference", None), ("disturbed", random.Random(f"val:{i}"))):
            r = rows_of(batch, device, rng, 1.0)
            said = model.transcribe(r["wave"], r["owner"], r["state"])
            errors = sum(levenshtein(tokenise(w), tokenise(h)) for w, h in zip(r["words"], said))
            total = sum(len(tokenise(w)) for w in r["words"])
            for key in (kind, f"{kind}_{'overlap' if batch['overlapped'][0] else 'plain'}"):
                e = sums.setdefault(key, [0, 0])
                e[0] += errors
                e[1] += total
    model.train()
    return {k: round(e / max(1, n), 4) for k, (e, n) in sums.items()}


def run_is_complete(run_dir: str | Path, cfg: StreamConfig) -> bool:
    try:
        s = json.loads(Path(run_dir, "summary.json").read_text(encoding="utf-8"))
        return s["fingerprint"] == cfg.fingerprint() and s["trained_steps"] >= cfg.max_steps
    except (OSError, ValueError, KeyError):
        return False


def train(cfg: StreamConfig, data_root: Path, run_dir: Path, bank_root: Path, alignment_files: Sequence[Path], device: str,
          start_from: Path | None = None, make_model=load, log=print) -> dict[str, Any]:  # noqa: ANN001
    from torch.utils.data import DataLoader

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    alignments = load_alignments(alignment_files)
    train_corpus, val_corpus = corpora(cfg, data_root, alignments)
    banks = [str(build(MeetingBank(seed, n, cfg.rir_engine), bank_root, log=log)) for seed, n in ((11, cfg.n_rooms_train), (12, cfg.n_rooms_val))]
    model = make_model(cfg, device)
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    # states start at scale one and shift zero, which decay would pull towards zero; biases and norms are not decayed either
    still = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n and (p.ndim < 2 or "_states." in n)]
    new = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n and not (p.ndim < 2 or "_states." in n)]
    opt = torch.optim.AdamW([{"params": lora, "base": cfg.lr}, {"params": new, "base": cfg.lr_new},
                             {"params": still, "base": cfg.lr_new, "weight_decay": 0.0}], lr=cfg.lr, weight_decay=cfg.weight_decay)
    step, best, checked, spent, commits = 0, float("inf"), -1, 0.0, [commit()]
    ckpt = run_dir / "ckpt.pt"
    if ckpt.is_file():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["fingerprint"] != cfg.fingerprint():
            raise SystemExit(f"{run_dir} was trained with other settings; choose another --run-dir")
        model.load_trainable(state["model"])
        opt.load_state_dict(state["opt"])
        step, best, checked, spent = state["step"], state["best"], state["checked"], state["spent"]
        commits = list(dict.fromkeys(state["commits"] + commits))
        if (run_dir / "best.pt").is_file():  # may be newer than the checkpoint
            best = min(best, torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["val"]["disturbed"])
        log(f"[trackc2] resumed at step {step}")
    elif start_from is not None:
        model.load_trainable(torch.load(start_from, map_location="cpu", weights_only=False)["model"], allow_new_mix=True)
        log(f"[trackc2] started from {start_from}")
    write_json({**dataclasses.asdict(cfg), "fingerprint": cfg.fingerprint(), "started_from": str(start_from or "")}, run_dir / "config.json")
    started = time.time()

    def event(**row: Any) -> None:
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step": step, "time": round(time.time(), 1), **row}) + "\n")

    def save() -> None:
        atomic_save({"model": model.trainable_state(), "opt": opt.state_dict(), "step": step, "best": best, "checked": checked,
                     "spent": spent + time.time() - started, "commits": commits, "fingerprint": cfg.fingerprint()}, ckpt)

    def check() -> None:
        nonlocal best, checked
        val = validate(model, cfg, val_corpus, banks[1], alignments, device)
        event(kind="val", **val)
        log(f"[trackc2] step {step} WER {val}")
        if val["disturbed"] < best:
            best = val["disturbed"]
            atomic_save({"model": model.trainable_state(), "step": step, "val": val, "fingerprint": cfg.fingerprint(),
                         "config": dataclasses.asdict(cfg)}, run_dir / "best.pt")
        checked = step
        save()

    model.train()
    if step and checked < step and (step % cfg.val_every == 0 or step >= cfg.max_steps):
        check()
    if step < cfg.max_steps:
        stream = iter(DataLoader(WordStream(cfg, train_corpus, banks[0], alignments, step), batch_size=cfg.batch_size, collate_fn=collate,
                                 num_workers=cfg.num_workers, prefetch_factor=2 if cfg.num_workers else None))
        rng = random.Random(f"disturb:{cfg.seed}:{step}")
        sums: dict[str, list[float]] = {}
        mark = time.time()
        while step < cfg.max_steps:
            opt.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                loss, stats = model.loss(**rows_of(next(stream), device, rng, cfg.disturb_prob))
                (loss / cfg.grad_accum).backward()
                for k, v in stats.items():
                    sums.setdefault(k, []).append(v)
            for group in opt.param_groups:
                group["lr"] = group["base"] * lr_at(step, cfg)
            norm = torch.nn.utils.clip_grad_norm_(lora + new + still, cfg.grad_clip)
            if bool(torch.isfinite(norm)):
                opt.step()
            else:
                sums.setdefault("skipped", []).append(1.0)
            step += 1
            if step % cfg.log_every == 0 or step == cfg.max_steps:
                row = {k: round(float(np.mean(v)), 4) for k, v in sums.items()}
                per = (time.time() - mark) / cfg.log_every
                gb = round(torch.cuda.max_memory_allocated() / 1e9, 1) if device.startswith("cuda") else 0.0
                event(kind="train", **row, step_sec=round(per, 3), gpu_gb=gb)
                log(f"[trackc2] {cfg.name} {step}/{cfg.max_steps} {row} {per:.2f}s/step {gb}GB")
                sums, mark = {}, time.time()
            if step % cfg.ckpt_every == 0:
                save()
            if step % cfg.val_every == 0 and step < cfg.max_steps:
                check()
                mark = time.time()
        check()
    kept = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    summary = {"run": cfg.name, "fingerprint": cfg.fingerprint(), "trained_steps": step, "best_step": kept["step"], "val": kept["val"],
               "commits": commits, "trainable": sum(p.numel() for p in lora + new + still), "observation_mode": "full_audio",
               "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None, "wall_sec": round(spent + time.time() - started, 1)}
    write_json(summary, run_dir / "summary.json")
    return summary


def evaluate_set(model: StreamASR, set_dir: Path, activity_file: Path, device: str, log=print) -> dict[str, Any]:  # noqa: ANN001
    """cpWER on an ``eval-hard`` set, with the states of ``activity_file`` (a row per case)."""
    import soundfile as sf

    from eval_hard import cp_word_errors, read_set, summarise

    truth = {r["case_id"]: r for r in read_set(set_dir)[0]}
    meta = read_set(set_dir)[1]
    cases = []
    model.eval()
    lines = activity_file.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, 1):
        row = json.loads(line)
        m = meta[row["case_id"]]
        x = sf.read(set_dir / m["audio"]["path"], dtype="float32", always_2d=True)[0].T[min(m["active_channels"])]
        wave, n_tokens = whole_seconds(torch.from_numpy(x)[None].to(device))
        said: dict[str, str] = {}
        if row["active"]:
            activity = torch.tensor([[c == "1" for c in a] for a in row["active"]], device=device)
            state = to_audio_tokens(states(activity), n_tokens, 0.25)
            texts = model.transcribe(wave, torch.zeros(len(activity), dtype=torch.long, device=device), state)
            said = {str(k): t for k, t in enumerate(texts)}
        errors, words = cp_word_errors(truth[row["case_id"]]["final_transcripts_reference"], said)
        cases.append({"case_id": row["case_id"], "M": len(m["active_channels"]), "n_talkers": truth[row["case_id"]]["n_talkers"],
                      "spk_acc": None, "found": len(row["active"]), "errors": errors, "words": words})
        if i % 20 == 0 or i == len(lines):
            log(f"[trackc2] {set_dir.name} {i}/{len(lines)}", flush=True)
    return {"set": set_dir.name, "observation_mode": "full_audio", "official": False, "summary": summarise(cases), "cases": cases}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", nargs="*", default=[], help="key=JSON")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/rirbanks"))
    parser.add_argument("--alignments", nargs="+", type=Path, default=[])
    parser.add_argument("--start-from", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-set", type=Path, default=None)
    parser.add_argument("--activity", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    cfg = StreamConfig.load(args.config, {k: json.loads(v) for k, _, v in (o.partition("=") for o in args.override)})
    if args.eval_set is not None:
        model = load(cfg, args.device, verify=False)
        kept = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=False)
        if kept["fingerprint"] != cfg.fingerprint():
            raise SystemExit("best.pt belongs to other settings")
        model.load_trainable(kept["model"])
        report = {"system": cfg.name, "best_step": kept["step"], "activity": str(args.activity), **evaluate_set(model, args.eval_set, args.activity, args.device)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"]["by_mask"]))
        return 0
    if run_is_complete(args.run_dir, cfg):
        print(f"[trackc2] {cfg.name} is complete")
        return 0
    if args.device.startswith("cuda") and torch.cuda.get_device_properties(0).total_memory < 38e9:
        raise SystemExit("Track C2/C3 is trained on an A100 (40 GB) or larger")
    random.seed(cfg.seed)
    alignments = ensure_alignments(cfg, args.data_root, args.alignments, args.device)
    print(json.dumps(train(cfg, args.data_root, args.run_dir, args.bank_root, alignments, args.device, args.start_from), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
