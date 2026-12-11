#!/usr/bin/env python3
"""Train, validate, score on ``eval-hard``, export multi-track speaker stems, or run hybrid ASR routing.

Examples::

    # 1) Train any of the 3x2 configurations (Parakeet / Cohere-Nano / Moonshine  x  turn / full)
    python3 -m sasr.train --config configs/sasr/cohere_turn.json --data-root DATA --run-dir RUNS/sasr_cohere_turn \\
        --bank-root BANKS --alignments ALIGN/train-clean-100.jsonl ALIGN/dev-clean.jsonl

    # 2) Score cpWER on eval-hard (using meeting diarizer activity.jsonl or --oracle)
    python3 -m sasr.train --config configs/sasr/cohere_turn.json --run-dir RUNS/sasr_cohere_turn \\
        --eval-set DATA/eval-hard-overlap-noisy --activity ACT.jsonl --out SCORE.json

    # 3) Export multi-track separated speaker WAV stems for audio/video editing
    python3 -m sasr.train --config configs/sasr/sep_only.json --run-dir RUNS/sasr_sep_only \\
        --export-stems-set DATA/eval-hard-overlap-noisy --activity ACT.jsonl --limit 5 --out STEMS_DIR
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, "") and str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Read when CUDA starts: lets the allocator grow segments instead of failing while reserved memory sits unused.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import spec  # noqa: E402
from eval_hard import cp_word_errors, read_set, summarise, truth_activity  # noqa: E402
from evaluate import levenshtein, tokenise  # noqa: E402
from meeting.bank import MeetingBank, build as build_bank  # noqa: E402
from meeting.model import VoiceEncoder  # noqa: E402
from meeting.train import atomic_save, commit, lr_at, write_json  # noqa: E402
from sasr.config import SasrConfig  # noqa: E402
from sasr.model import PreparedSpans, SASRModel  # noqa: E402
from sasr.render import render_with_targets  # noqa: E402
from sasr.scenes import SasrTrainStream, SasrValSessions, collate_sasr, disturb, with_microphones  # noqa: E402
from sasr.stems import export_speaker_stems  # noqa: E402
from trackc.scenes import aligned_corpus, load_alignments  # noqa: E402
from trackc.text import normalise  # noqa: E402

MAX_CONSECUTIVE_BAD_STEPS = 50
"""A run that skips this many optimiser steps in a row for non-finite loss or gradients stops with an error."""
VAL_KINDS = ("reference", "disturbed")


def _synthetic_alignments() -> dict[str, list[tuple[str, float, float]]]:
    words = [("alpha", 0.1, 0.5), ("beta", 0.65, 1.05), ("gamma", 1.2, 1.65), ("delta", 1.8, 2.25)]
    out: dict[str, list[tuple[str, float, float]]] = {}
    for tag, n_spk in (("train", 12), ("val", 8)):
        for s in range(n_spk):
            for u in range(8):
                out[f"syn_{tag}_{s:02d}_{u:02d}"] = list(words)
    return out


def build_corpora(cfg: SasrConfig, data_root: Path, alignments: dict[str, Any]) -> tuple[Any, Any]:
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
            raise ValueError("training, validation and evaluation corpora must not share speakers")
    return aligned_corpus(train, alignments), aligned_corpus(val, alignments)


REFERENCE_GPU_BYTES = 23_659_151_360
"""Memory of the L4 the row budget was measured on (what ``torch.cuda`` reports for a 22 GiB card)."""


def row_budget(max_row_frames: int, gpu_bytes: int) -> int:
    """Row budget of one micro-batch on a GPU with ``gpu_bytes`` of memory.

    ``max_row_frames`` is the budget on the reference L4; memory use grows in step with the budget, so the budget
    grows in step with the card.  Rounded down to a whole 500 so runs on the same kind of card agree.

    >>> row_budget(8000, REFERENCE_GPU_BYTES)
    8000
    >>> row_budget(8000, 80 * 2**30), row_budget(8000, 40 * 2**30), row_budget(8000, 15 * 2**30)
    (29000, 14500, 5000)
    >>> row_budget(8000, 0), row_budget(0, 80 * 2**30)
    (8000, 0)
    """
    if max_row_frames <= 0 or gpu_bytes <= 0:
        return max_row_frames
    return max(500, int(max_row_frames * gpu_bytes / REFERENCE_GPU_BYTES) // 500 * 500)


def auto_hardware_plan(
    cfg: SasrConfig,
    gpu_bytes: int,
    gpu_major: int = 0,
    gpu_name: str = "cpu",
    cpu_count: int | None = None,
) -> dict[str, Any]:
    """Select GPU-tier runtime settings (L4 24GB / A100 40GB / A100-80GB & H100-80GB) without altering ``cfg.fingerprint()``."""
    on_gpu = gpu_bytes > 0
    gib = gpu_bytes / float(2**30) if on_gpu else 0.0
    if not on_gpu:
        tier = "cpu"
    elif gib >= 70.0:
        tier = "80GB+"
    elif gib >= 35.0:
        tier = "40GB"
    else:
        tier = "24GB"

    tf32 = bool(on_gpu and gpu_major >= 8)
    r_frames = row_budget(cfg.max_row_frames, gpu_bytes)

    # On 80GB+ GPUs (A100-80GB / H100-80GB), merge turn-mode grad_accum into one micro-batch (same 4 meetings/step,
    # ~20k <= 28.5k row-frames -> 0% row drop & 2x fewer forward/backward passes). Keep full-mode at 2x2 so total
    # step capacity is 2 x 28.5k = 57k row-frames (also ~0% row drop across 40 s sessions).
    if tier == "80GB+" and cfg.mode == "turn" and cfg.grad_accum > 1:
        eff_bs = cfg.batch_size * cfg.grad_accum
        eff_accum = 1
    else:
        eff_bs = cfg.batch_size
        eff_accum = cfg.grad_accum

    if cfg.num_workers <= 0:
        eff_workers = 0
    elif not on_gpu:
        eff_workers = cfg.num_workers
    else:
        cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 4)))
        if tier == "80GB+":
            eff_workers = min(12, max(cfg.num_workers, cpus - 2))
        elif tier == "40GB":
            eff_workers = min(8, max(cfg.num_workers, cpus - 2))
        else:
            eff_workers = min(max(cfg.num_workers, 2), max(2, cpus - 1))

    return {
        "tier": tier,
        "gpu_name": gpu_name if on_gpu else "cpu",
        "gpu_gb": round(gpu_bytes / 1e9, 1) if on_gpu else 0.0,
        "tf32": tf32,
        "row_frames": r_frames,
        "eff_batch_size": eff_bs,
        "eff_grad_accum": eff_accum,
        "eff_num_workers": eff_workers,
        "pin_memory": bool(on_gpu and eff_workers > 0),
    }


def apply_gpu_fast_paths(device: str) -> tuple[int, int, str]:
    """Query CUDA properties and enable Ampere/Ada/Hopper TF32 Tensor Cores when supported."""
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return 0, 0, "cpu"
    props = torch.cuda.get_device_properties(torch.device(device))
    if props.major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    return int(props.total_memory), int(props.major), str(props.name)


def prepare_batch(
    model: SASRModel,
    batch: dict[str, Any],
    voice_encoder: VoiceEncoder | None,
    device: str,
    rng: random.Random | None,
    disturb_prob: float,
    max_row_frames: int | None = None,
) -> PreparedSpans | None:
    moved = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
    rendered = render_with_targets(moved, early_ms=model.cfg.early_rir_ms)
    told_list, true_list = [], []
    for b, spoken in enumerate(batch["words"]):
        act = batch["activity"][b, : len(spoken)].bool()
        told = disturb(act, rng) if (rng is not None and rng.random() < disturb_prob) else act
        told_list.append(told)
        true_list.append(act)

    return model.prepare_spans(
        rendered["audio"],
        rendered["mask"].bool(),
        told_list,
        voice_encoder,
        true_activities=true_list,
        target_audios=rendered["target_audio"],
        words_per_meeting=batch["words"],
        turns_per_meeting=batch["turns"],
        max_row_frames=model.cfg.max_row_frames if max_row_frames is None else max_row_frames,
        row_rng=rng,
    )


@torch.no_grad()
def validate(
    model: SASRModel,
    cfg: SasrConfig,
    corpus: Any,
    bank: str,
    alignments: dict[str, Any],
    voice_encoder: VoiceEncoder | None,
    device: str,
    kinds: Sequence[str] = VAL_KINDS,
) -> dict[str, float]:
    """Word error rate of the validation meetings with the true activity (``reference``) and a disturbed one.

    Model selection reads only the ``disturbed`` numbers, so the training loop asks for ``reference`` just once,
    at the last step; the separator-only run averages its loss over both.
    """
    model.eval()
    sums: dict[str, list[int]] = {}
    sep_losses: list[float] = []
    data = SasrValSessions(cfg, corpus, bank, alignments)

    for i in range(len(data)):
        base_item = data[i]
        for m in cfg.val_ms or (None,):
            item = (
                base_item
                if m is None
                else {**base_item, "mask": with_microphones(base_item["mask"], m, random.Random(f"sasr-val-m:{i}:{m}"))}
            )
            batch = collate_sasr([item])
            moved = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rendered = render_with_targets(moved, early_ms=cfg.early_rir_ms)
            n_spk = len(batch["words"][0])
            truth_act = batch["activity"][0, :n_spk].bool()

            for kind in VAL_KINDS:
                if kind not in kinds and cfg.backbone != "sep_only":
                    continue
                rng = random.Random(f"sasr-val-d:{i}") if kind == "disturbed" else None
                told = disturb(truth_act, rng) if rng is not None else truth_act
                if cfg.backbone == "sep_only":
                    spans = model.prepare_spans(
                        rendered["audio"],
                        rendered["mask"].bool(),
                        [told],
                        voice_encoder,
                        true_activities=[truth_act],
                        target_audios=rendered["target_audio"],
                        words_per_meeting=batch["words"],
                        turns_per_meeting=batch["turns"],
                    )
                    if spans is not None:
                        _, st = model.compute_loss(spans)
                        sep_losses.append(st["sep_total"])
                    continue

                preds = model.transcribe_meetings(rendered["audio"], rendered["mask"].bool(), [told], voice_encoder)[0]
                hyp = [row["text"] for row in preds]
                errors = sum(levenshtein(tokenise(w), tokenise(h)) for w, h in zip(batch["words"][0], hyp))
                total = sum(len(tokenise(w)) for w in batch["words"][0])
                tag = kind if m is None else f"m{m}_{kind}"
                for key in (tag, f"{tag}_{'overlap' if batch['overlapped'][0] else 'plain'}"):
                    acc = sums.setdefault(key, [0, 0])
                    acc[0] += errors
                    acc[1] += total

    model.train()
    if cfg.backbone == "sep_only":
        return {"sep_loss": round(float(np.mean(sep_losses)) if sep_losses else 0.0, 5)}
    return {k: round(err / max(1, tot), 4) for k, (err, tot) in sorted(sums.items())}


def selection_criterion(val: dict[str, float], cfg: SasrConfig) -> float:
    if cfg.backbone == "sep_only":
        return val.get("sep_loss", 0.0)
    disturbed = [v for k, v in val.items() if k.endswith("_disturbed") and not k.endswith(("_overlap", "_plain"))]
    return float(np.mean(disturbed)) if disturbed else val.get("disturbed", 1.0)


@torch.no_grad()
def score_eval_hard(
    model: SASRModel,
    set_dir: Path,
    activity_file: Path | None,
    voice_encoder: VoiceEncoder | None,
    device: str,
    limit: int = 0,
    masks: Sequence[str] | None = None,
    keep_turns: bool = False,
) -> dict[str, Any]:
    """Score cpWER on an ``eval-hard`` set using ``activity.jsonl`` (from ``meeting_asr.py activity``) or oracle.

    ``keep_turns`` also keeps every transcribed turn ``{talker, start, end, text}`` (talker = row of the activity), for the demo.
    """
    model.eval()
    truth_rows, meta = read_set(set_dir)
    keep_sessions = set(list(dict.fromkeys(r["session_id"] for r in truth_rows))[: limit or None])

    act_by_case: dict[str, np.ndarray] = {}
    if activity_file is not None:
        for line in activity_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                act_by_case[row["case_id"]] = np.array([[c == "1" for c in s] for s in row["active"]], dtype=bool)

    by_m: dict[int, list[int]] = {}
    cases_out = []
    for row in truth_rows:
        if row["session_id"] not in keep_sessions or (masks and row["mask_bits"] not in masks):
            continue
        cid = row["case_id"]
        m = meta[cid]
        act_np = truth_activity(row) if activity_file is None else act_by_case.get(cid, np.zeros((0, 1), dtype=bool))
        wav = sf.read(set_dir / m["audio"]["path"], dtype="float32", always_2d=True)[0].T  # [4, S]
        mask_bool = np.array([i in set(m["active_channels"]) for i in range(spec.N_CHANNELS_MAX)], dtype=bool)

        audio_t = torch.from_numpy(wav * mask_bool[:, None]).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(mask_bool).unsqueeze(0).to(device)
        act_t = torch.from_numpy(act_np).to(device)

        # eval-hard activity grid is spec.DELTA_T_SEC (0.25 s)
        pred_rows = model.transcribe_meetings(audio_t, mask_t, [act_t], voice_encoder, activity_step_sec=spec.DELTA_T_SEC)[0]
        hyp_map = {f"sys_{r['talker']}": normalise(r["text"]) for r in pred_rows if r["text"].strip()}
        ref_raw = row.get("final_transcripts_reference")
        if not isinstance(ref_raw, dict):
            raise KeyError(f"eval-hard case {cid} missing 'final_transcripts_reference'")
        ref_joined = {str(k): normalise(v) for k, v in ref_raw.items() if normalise(v)}

        err, words = cp_word_errors(ref_joined, hyp_map)
        M = int(mask_bool.sum())
        acc = by_m.setdefault(M, [0, 0])
        acc[0] += err
        acc[1] += words
        cases_out.append({
            "case_id": cid,
            "M": M,
            "mask_bits": row.get("mask_bits", ""),
            "n_talkers": int(row.get("n_talkers", len(ref_joined))),
            "found": int(act_np.shape[0]),
            "spk_acc": None,
            "errors": err,
            "words": words,
            **({"turns": [{"talker": int(r["talker"]), "start": t["start_sec"], "end": t["end_sec"], "text": t["text"]}
                          for r in pred_rows for t in r["turns"] if t["text"].strip()]} if keep_turns else {}),
        })

    tot_e = sum(e for e, _ in by_m.values())
    tot_w = sum(w for _, w in by_m.values())
    if cases_out and tot_w == 0:
        raise RuntimeError(f"eval-hard set {set_dir} yielded 0 reference words across {len(cases_out)} cases")
    summary: dict[str, Any] = {
        **(summarise(cases_out) if cases_out else {}),
        **{f"m{m}_cpwer": round(e / max(1, w), 4) for m, (e, w) in sorted(by_m.items())},
        "overall_cpwer": round(tot_e / max(1, tot_w), 4),
        "total_errors": tot_e,
        "total_words": tot_w,
        "n_cases": len(cases_out),
    }
    return {"set": set_dir.name, "backbone": model.cfg.backbone, "mode": model.cfg.mode, "summary": summary, "cases": cases_out}


def train_loop(
    cfg: SasrConfig,
    data_root: Path,
    run_dir: Path,
    bank_root: Path,
    alignment_files: Sequence[Path],
    device: str,
    ecapa_dir: str | None = None,
    start_from: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Match trackc2/meeting RIR simulator contract: MeetingBank(seed, n_rooms, engine)
    train_bank = build_bank(MeetingBank(11, cfg.n_rooms_train, cfg.rir_engine), bank_root)
    val_bank = build_bank(MeetingBank(12, cfg.n_rooms_val, cfg.rir_engine), bank_root)
    alignments = (
        _synthetic_alignments()
        if cfg.synthetic and not alignment_files
        else load_alignments(alignment_files)
    )
    train_corpus, val_corpus = build_corpora(cfg, data_root, alignments)

    voice_kind = "stub" if cfg.synthetic else "ecapa"
    voice_enc = VoiceEncoder(voice_kind, device, savedir=ecapa_dir) if cfg.use_voice_film else None
    model = SASRModel(cfg, device=device)

    sep_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("separator.")]
    asr_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("separator.")]
    groups = []
    if sep_params:
        groups.append({"params": sep_params, "lr": cfg.lr_sep, "base_lr": cfg.lr_sep})
    if asr_params:
        groups.append({"params": asr_params, "lr": cfg.lr_asr, "base_lr": cfg.lr_asr})
    gpu_bytes, gpu_major, gpu_label = apply_gpu_fast_paths(device)
    on_gpu = gpu_bytes > 0
    hw = auto_hardware_plan(cfg, gpu_bytes, gpu_major=gpu_major, gpu_name=gpu_label)
    row_frames = int(hw["row_frames"])
    eff_bs = int(hw["eff_batch_size"])
    eff_accum = int(hw["eff_grad_accum"])
    eff_workers = int(hw["eff_num_workers"])

    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, foreach=True if on_gpu else None)
    print(
        f"[sasr:{cfg.name}] hw tier={hw['tier']} ({hw['gpu_name']}, {hw['gpu_gb']:.1f} GB) | "
        f"tf32={hw['tf32']} | micro_batch={eff_bs}x{eff_accum} ({eff_bs * eff_accum} meetings/step) | "
        f"row_budget={row_frames} | workers={eff_workers} (pin_memory={hw['pin_memory']})",
        flush=True,
    )

    start_step = 0
    checked_step = -1
    skipped_steps = 0
    spent_sec = 0.0
    best_score = float("inf")
    started_from_str = ""
    started_from_fp = ""
    resume_ckpt = run_dir / "ckpt.pt"
    best_path = run_dir / "best.pt"
    if resume_ckpt.is_file():
        saved = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        if saved.get("fingerprint") != cfg.fingerprint():
            raise ValueError(f"{run_dir} holds a checkpoint with a different fingerprint; choose another --run-dir")
        if start_from is not None and not bool(saved.get("warm_started", bool(saved.get("started_from", "")))):
            raise ValueError(f"{run_dir} was cold-started; refusing to mix with --start-from {start_from}")
        model.load_trainable(saved["model"], strict_separator=False)
        opt.load_state_dict(saved["opt"])
        start_step = int(saved["step"])
        checked_step = int(saved.get("checked_step", -1))
        skipped_steps = int(saved.get("skipped_nan_steps", 0))
        spent_sec = float(saved.get("wall_sec", 0.0))
        best_score = float(saved.get("best_score", float("inf")))
        started_from_str = str(saved.get("started_from", ""))
        started_from_fp = str(saved.get("started_from_fingerprint", ""))
        if best_path.is_file():
            kept_best = torch.load(best_path, map_location="cpu", weights_only=False)
            if "val" in kept_best:
                best_score = min(best_score, selection_criterion(kept_best["val"], cfg))
        print(f"[sasr:{cfg.name}] resumed from {resume_ckpt} at step {start_step}", flush=True)
    elif start_from is not None:
        if not start_from.is_file():
            raise FileNotFoundError(f"--start-from checkpoint does not exist: {start_from}")
        ckpt = torch.load(start_from, map_location="cpu", weights_only=False)
        model.load_trainable(ckpt["model"], strict_separator=False)
        started_from_str = str(start_from)
        started_from_fp = str(ckpt.get("fingerprint", ""))
        print(f"[sasr:{cfg.name}] warm-started trainable weights from {start_from}", flush=True)

    warm_started = bool(started_from_str)
    model.train()
    stream = SasrTrainStream(cfg, train_corpus, str(train_bank), alignments, start_step=start_step)
    loader_kw: dict[str, Any] = {
        "batch_size": eff_bs,
        "collate_fn": collate_sasr,
        "num_workers": eff_workers,
        "pin_memory": bool(hw["pin_memory"]),
    }
    if eff_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 2
    loader = DataLoader(stream, **loader_kw)
    it = iter(loader)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_modules = int(getattr(model.backbone, "lora_count", 0))
    write_json(
        {
            **dataclasses.asdict(cfg),
            "fingerprint": cfg.fingerprint(),
            "warm_started": warm_started,
            "started_from": started_from_str,
            "started_from_fingerprint": started_from_fp,
            "trainable_parameters": n_trainable,
            "lora_modules": lora_modules,
            "hardware_plan": hw,
        },
        run_dir / "config.json",
    )
    rng = random.Random(f"sasr-disturb:{cfg.seed}:{start_step}")
    metrics_path = run_dir / "metrics.jsonl"
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    bad_in_a_row = 0

    def _elapsed() -> float:
        return spent_sec + (time.time() - t0)

    def _save_ckpt(cur_step: int) -> None:
        atomic_save(
            {
                "step": cur_step,
                "checked_step": checked_step,
                "skipped_nan_steps": skipped_steps,
                "wall_sec": round(_elapsed(), 1),
                "fingerprint": cfg.fingerprint(),
                "warm_started": warm_started,
                "started_from": started_from_str,
                "started_from_fingerprint": started_from_fp,
                "best_score": best_score,
                "config": dataclasses.asdict(cfg),
                "model": model.trainable_state(),
                "opt": opt.state_dict(),
            },
            resume_ckpt,
        )

    def _validate_and_save(cur_step: int) -> None:
        nonlocal best_score, checked_step
        kinds = VAL_KINDS if cur_step >= cfg.max_steps else ("disturbed",)
        val = validate(model, cfg, val_corpus, str(val_bank), alignments, voice_enc, device, kinds=kinds)
        crit = selection_criterion(val, cfg)
        with open(metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step": cur_step, "val": val, "criterion": round(crit, 5)}) + "\n")
        print(f"[sasr:{cfg.name}] val step {cur_step} criterion={crit:.4f} {val}", flush=True)
        if math.isfinite(crit) and crit <= best_score:
            best_score = crit
            atomic_save(
                {
                    "step": cur_step,
                    "fingerprint": cfg.fingerprint(),
                    "warm_started": warm_started,
                    "started_from": started_from_str,
                    "started_from_fingerprint": started_from_fp,
                    "config": dataclasses.asdict(cfg),
                    "model": model.trainable_state(),
                    "val": val,
                },
                best_path,
            )
        checked_step = cur_step
        _save_ckpt(cur_step)

    # Catch up on any validation interrupted by a crash before entering the training loop
    if start_step > 0 and checked_step < start_step and (start_step % cfg.val_every == 0 or start_step >= cfg.max_steps):
        _validate_and_save(start_step)

    for step in range(start_step + 1, cfg.max_steps + 1):
        # Cosine schedule with linear warmup per parameter group
        factor = min(1.0, step / max(1, cfg.warmup_steps))
        if step > cfg.warmup_steps and cfg.max_steps > cfg.warmup_steps:
            prog = (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
            factor = 0.1 + 0.45 * (1.0 + np.cos(np.pi * prog))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * float(factor)

        opt.zero_grad(set_to_none=True)
        step_stats: dict[str, float] = {}
        bad_micro = False
        out_of_memory = False
        for _ in range(eff_accum):
            batch = next(it)
            loss = spans = None
            try:
                spans = prepare_batch(model, batch, voice_enc, device, rng, cfg.disturb_prob, row_frames)
                if spans is None:
                    continue
                loss, st = model.compute_loss(spans)
                if not bool(torch.isfinite(loss).all().item()):
                    bad_micro = True
                    break
                (loss / eff_accum).backward()
            except torch.cuda.OutOfMemoryError:
                # The row budget bounds the separator input, not the transducer joint (rows x frames x tokens x
                # vocabulary), so a rare long batch can exceed the card.  Drop this step instead of ending the run.
                out_of_memory = True
            if out_of_memory:
                loss = spans = batch = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                bad_micro = True
                print(f"[sasr:{cfg.name}] step {step}: out of GPU memory, step skipped", flush=True)
                break
            for k, v in st.items():
                step_stats[k] = step_stats.get(k, 0.0) + v / eff_accum

        # Clip separator and ASR backbone gradient norms independently and guard against NaN/Inf corruption
        gnorm_sep = float(torch.nn.utils.clip_grad_norm_(sep_params, cfg.grad_clip).item()) if (not bad_micro and sep_params) else float("nan") if bad_micro else 0.0
        gnorm_asr = float(torch.nn.utils.clip_grad_norm_(asr_params, cfg.grad_clip).item()) if (not bad_micro and asr_params) else float("nan") if bad_micro else 0.0
        step_stats["gnorm_sep"] = gnorm_sep
        step_stats["gnorm_asr"] = gnorm_asr

        if (not bad_micro) and math.isfinite(gnorm_sep) and math.isfinite(gnorm_asr) and all(math.isfinite(v) for v in step_stats.values()):
            opt.step()
            bad_in_a_row = 0
        else:
            opt.zero_grad(set_to_none=True)
            skipped_steps += 1
            bad_in_a_row += 1
            step_stats["skipped_oom" if out_of_memory else "skipped_nan"] = 1.0
            if bad_in_a_row >= MAX_CONSECUTIVE_BAD_STEPS:
                # Skipping forever would reach max_steps and write a summary that reads as a finished run.
                raise RuntimeError(
                    f"[sasr:{cfg.name}] {bad_in_a_row} optimiser steps in a row ran out of GPU memory or had a non-finite loss or gradient "
                    f"(last at step {step}); stopping instead of recording an untrained run as complete"
                )

        if step % cfg.log_every == 0 or step == 1:
            row = {
                "step": step,
                "sec": round(_elapsed(), 1),
                **{k: (round(v, 4) if math.isfinite(v) else None) for k, v in step_stats.items()},
            }
            with open(metrics_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"[sasr:{cfg.name}] step {step}/{cfg.max_steps} " + " ".join(f"{k}={v:.4f}" for k, v in step_stats.items()), flush=True)

        # Always validate BEFORE saving ckpt.pt so a crash during validation never skips that validation on resume
        if step % cfg.val_every == 0 or step == cfg.max_steps:
            _validate_and_save(step)
        elif step % cfg.ckpt_every == 0:
            _save_ckpt(step)

    best_step = checked_step
    if best_path.is_file():
        best_step = int(torch.load(best_path, map_location="cpu", weights_only=False).get("step", best_step))
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    gpu_mem = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.startswith("cuda") and torch.cuda.is_available() else 0.0
    summary = {
        "name": cfg.name,
        "backbone": cfg.backbone,
        "mode": cfg.mode,
        "fingerprint": cfg.fingerprint(),
        "warm_started": warm_started,
        "started_from": started_from_str,
        "started_from_fingerprint": started_from_fp,
        "commit": commit(),
        "trained_steps": max(start_step, cfg.max_steps),
        "best_step": best_step,
        "skipped_nan_steps": skipped_steps,
        "trainable_parameters": n_trainable,
        "lora_modules": lora_modules,
        "best_criterion": round(best_score, 5) if math.isfinite(best_score) else None,
        "wall_sec": round(_elapsed(), 1),
        "gpu": gpu_name,
        "gpu_max_mem_gb": gpu_mem,
        "row_budget": row_frames,
        "hardware_plan": hw,
    }
    write_json(summary, run_dir / "summary.json")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--bank-root", type=Path, default=Path("runs/rirbanks"))
    p.add_argument("--alignments", type=Path, nargs="*", default=[])
    p.add_argument("--start-from", type=Path, default=None)
    p.add_argument("--ecapa-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--eval-set", type=Path, default=None)
    p.add_argument("--keep-turns", action="store_true", help="with --eval-set: keep every transcribed turn (demo)")
    p.add_argument("--export-stems-set", type=Path, default=None)
    p.add_argument("--activity", type=Path, default=None)
    p.add_argument("--masks", type=str, nargs="*", default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--verify-0step", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    overrides = {"max_steps": args.max_steps} if args.max_steps is not None else None
    cfg = SasrConfig.load(args.config, overrides=overrides)
    apply_gpu_fast_paths(args.device)
    if args.verify_0step:
        model = SASRModel(cfg, device=args.device)
        report = model.verify_0step_equivalence(args.device, data_root=args.data_root)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            write_json(report, args.out)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    if args.eval_set is not None or args.export_stems_set is not None:
        ckpt_path = args.run_dir / "best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Trained checkpoint not found (refusing untrained evaluation): {ckpt_path}")
        kept = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if kept.get("fingerprint") and kept["fingerprint"] != cfg.fingerprint():
            raise ValueError(f"{ckpt_path} fingerprint {kept['fingerprint']} does not match config {cfg.fingerprint()}")
        voice_enc = VoiceEncoder("stub" if cfg.synthetic else "ecapa", args.device, savedir=args.ecapa_dir) if cfg.use_voice_film else None
        model = SASRModel(cfg, device=args.device)
        model.load_trainable(kept["model"], strict_separator=True)

        if args.eval_set is not None:
            res = score_eval_hard(model, args.eval_set, args.activity, voice_enc, args.device, limit=args.limit, masks=args.masks,
                                  keep_turns=args.keep_turns)
            res["best_step"] = kept.get("step")
            res["warm_started"] = kept.get("warm_started", bool(kept.get("started_from", "")))
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                write_json(res, args.out)
            print(json.dumps(res["summary"], indent=2), flush=True)
            return 0

        assert args.export_stems_set is not None
        out_root = args.out or (args.run_dir / "stems" / args.export_stems_set.name)
        out_root.mkdir(parents=True, exist_ok=True)
        act_by_case: dict[str, np.ndarray] = {}
        if args.activity is not None and args.activity.is_file():
            for line in args.activity.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    arow = json.loads(line)
                    act_by_case[arow["case_id"]] = np.array([[c == "1" for c in s] for s in arow["active"]], dtype=bool)
        truth_rows, meta = read_set(args.export_stems_set)
        for row in truth_rows[: args.limit or 5]:
            cid = row["case_id"]
            m = meta[cid]
            wav = sf.read(args.export_stems_set / m["audio"]["path"], dtype="float32", always_2d=True)[0].T
            mask_bool = np.array([i in set(m["active_channels"]) for i in range(spec.N_CHANNELS_MAX)], dtype=bool)
            act_np = truth_activity(row) if not act_by_case else act_by_case.get(cid, truth_activity(row))
            export_speaker_stems(
                model,
                torch.from_numpy(wav * mask_bool[:, None]).to(args.device),
                torch.from_numpy(mask_bool).to(args.device),
                torch.from_numpy(act_np).to(args.device),
                out_root / cid,
                voice_encoder=voice_enc,
                activity_step_sec=spec.DELTA_T_SEC,
            )
        print(f"[sasr] exported stems to {out_root}", flush=True)
        return 0

    train_loop(cfg, args.data_root, args.run_dir, args.bank_root, args.alignments, args.device, args.ecapa_dir, args.start_from)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
