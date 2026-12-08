"""Train, resume and validate one meeting run::

    python3 -m meeting.train --config configs/meeting/meeting_a.json --data-root /content/data --run-dir runs/meeting_a

A run directory holds ``config.json``, ``ckpt.pt`` (model, optimiser and
step, replaced atomically; a resumed run draws fresh scenes), ``best.pt``, ``metrics.jsonl`` and, once the
last step is reached, ``summary.json``.  Running it again resumes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from meeting.bank import MeetingBank, build
from meeting.config import MeetingConfig
from meeting.loss import (contrast_loss, hidden_mic_loss, raw_hiding, talker_loss, token_azimuth_loss, voice_hiding)
from meeting.model import N_MELS, PAIRS, RAW_KINDS, RAW_SIZE, MeetingModel, VoiceEncoder, decode, features
from meeting.scenes import collate, noise_files, TrainStream, ValSessions

REPO = Path(__file__).resolve().parent.parent
VAL_MASKS = ("1000", "1010", "1100", "1110", "1111")


def atomic_save(value: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def write_json(value: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def corpora(cfg: MeetingConfig, data_root: Path) -> tuple[Any, Any]:
    from training.corpus import SpeechCorpus, eval_t2_speakers, librispeech_corpus, synthetic_corpus

    if cfg.synthetic:
        return synthetic_corpus(12, 8, "train"), synthetic_corpus(8, 8, "val")
    by_speaker: dict[str, Any] = {}
    sex: dict[str, str] = {}
    for root in cfg.train_roots:
        part = librispeech_corpus(data_root / root)
        by_speaker.update(part.by_speaker)
        sex.update(part.sex)
    train = SpeechCorpus(by_speaker, sex=sex)
    val = librispeech_corpus(data_root / cfg.val_root, exclude_eval_split=True)
    if set(train.speakers) & set(val.speakers):
        raise ValueError("training and validation share speakers")
    leaked = (set(train.speakers) | set(val.speakers)) & eval_t2_speakers()
    if leaked:
        raise ValueError(f"evaluation speakers in training data: {sorted(leaked)[:5]}")
    return train, val


def jitter_levels(raw: torch.Tensor, cfg: MeetingConfig) -> torch.Tensor:
    """Each microphone's own random gain and spectral tilt, in the level features only (phases do not change).

    ``raw [B, 12, T, R]`` in the order of :data:`meeting.model.RAW_KINDS`; differences are in dB / 10 and levels are
    normalised by about 10 dB, so both move by the same amount.  The absolute level is normalised per recording, which
    removes any gain, so only the tilt reaches it.
    """
    if cfg.level_jitter_db <= 0:
        return raw
    B, device = len(raw), raw.device
    gain = (torch.rand(B, 4, 1, device=device) * 2 - 1) * cfg.level_jitter_db
    tilt = (torch.rand(B, 4, 1, device=device) * 2 - 1) * cfg.level_jitter_db
    slope = tilt * torch.linspace(-1, 1, N_MELS, device=device) / 10.0  # [B, 4, bands]
    offset = gain / 10.0 + slope
    start = RAW_SIZE["phase"]
    moved = torch.stack([torch.cat([offset[:, i] - offset[:, j], slope[:, j]], dim=-1) for i, j in PAIRS], dim=1)
    out = raw.clone()
    out[..., start:] = raw[..., start:] + moved[:, :, None]
    return out


def rotate(batch: dict[str, torch.Tensor]) -> None:
    """Turn every recording's coordinate frame by its own random angle (the sound does not change)."""
    a = torch.rand(len(batch["mic_xy"]), device=batch["mic_xy"].device) * 2 * math.pi
    R = torch.stack([torch.stack([a.cos(), a.sin()], -1), torch.stack([-a.sin(), a.cos()], -1)], -2)
    for key in ("mic_xy", "xy", "token_xy"):
        batch[key] = batch[key] @ R


def prepare(batch: dict[str, torch.Tensor], encoder: VoiceEncoder | None, device: str) -> dict[str, torch.Tensor]:
    """Render all four microphones on the device and compute the model's inputs."""
    from training.render import render_batch

    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    given = batch["mask"]
    with torch.no_grad():
        audio = render_batch({**batch, "mask": torch.ones_like(given)})["audio"]
        batch.update(features(audio, given, encoder))
    batch["audio"] = audio
    return batch


def run_model(model: MeetingModel, b: dict[str, torch.Tensor], hidden: torch.Tensor | None = None,
              raw_hidden: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
    return model(b["gcc"], b["mic_xy"], b["mask"], b["voice"], b["mel"], b["energy"], hidden, b.get("raw"), raw_hidden, b.get("asr"))


WITHOUT = ("nothing", "voice", "phase", "difference", "level", "space", "both", "everything", "coordinates")
WITHOUT_ASR = ("asr",)
"""Asked only of models that read an ASR encoder."""


def run_without(model: MeetingModel, b: dict[str, torch.Tensor], without: str) -> dict[str, Any]:
    """The model with a stream taken away: what is left tells what the answer rested on.

    Without voice every voice token (and the microphones' levels, which hold the voice) is hidden;
    without phase, difference or level only that raw feature is; without space only the reference microphone is
    given to the position stream.  Without both, timing and loudness are all that remains; without
    everything, loudness is flat as well.  ``coordinates`` keeps all sound but gives the microphones
    each other's coordinates: an answer that rests on geometry must get worse.
    """
    if without == "asr":
        return run_model(model, {**b, "asr": None})
    if without in RAW_KINDS:
        return run_model(model, b, None, {without: torch.ones(b["mel"].shape[:2], dtype=torch.bool, device=b["mel"].device)})
    if without == "coordinates":
        return run_model(model, {**b, "mic_xy": b["mic_xy"].roll(1, dims=1)})
    hidden = torch.ones(b["mel"].shape[:2], dtype=torch.bool, device=b["mel"].device) if without in ("voice", "both", "everything") else None
    if without in ("space", "both", "everything"):
        first = torch.zeros_like(b["mask"])
        first[torch.arange(len(first)), b["mask"].float().argmax(1)] = True
        b = {**b, "mask": first}
    if without == "everything":
        b = {**b, "energy": torch.zeros_like(b["energy"])}
    return run_model(model, b, hidden)


def autocast(device: str):  # noqa: ANN201
    return torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda" and torch.cuda.is_bf16_supported())


def loss_of(model: MeetingModel, b: dict[str, torch.Tensor], cfg: MeetingConfig, device: str,
            taught: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    T = b["mel"].shape[1]
    clean = torch.rand(len(b["mask"]), device=b["mask"].device) < cfg.clean_prob  # as at inference: nothing is hidden
    hidden = voice_hiding(b["mask"], T, cfg, clean) if cfg.use_space else None
    dropped = raw_hiding(b["mask"], T, cfg, clean)
    with autocast(device):
        out = run_model(model, b, hidden, dropped)
        loss, stats = talker_loss(out, b, cfg)
        token, contrast = token_azimuth_loss(out, b, cfg), contrast_loss(out, b)
        loss = loss + 0.3 * token + 0.3 * contrast
        stats.update(token_azimuth=float(token.detach()), contrast=float(contrast.detach()))
        if cfg.mic_mask_weight > 0:
            mic, more = hidden_mic_loss(model, out, b, b["gcc"], cfg)
            loss = loss + cfg.mic_mask_weight * mic
            stats.update(more)
        if taught is not None:
            from meeting.teacher import distill_loss

            follow = distill_loss(cfg.distill, out, taught, b)
            loss = loss + cfg.distill_weight * follow
            stats["distill"] = float(follow.detach())
    return loss, stats


KINDS: dict[str, dict[str, bool]] = {"easy": {}, "twin": {"twin": True}, "overlap": {"overlap": True},
                                    "same_place": {"same_place": True}, "twin_same_place": {"twin": True, "same_place": True}}
CHECKS = ("twin_same_place",)
"""Reported but never used to choose anything: a twin on the other's seat cannot be told apart at all, so four
microphones beating one in ``pair_acc`` here would mean the position stream holds something other than position."""
SWAP = {"swap": True}
"""Not one of ``KINDS``: voice and place disagree about who is who, so there is no single right answer."""
SELECTION_MAX_M = 2
TUNING_SHIFT = 1000
"""Added to ``val_seed`` for the sessions thresholds are chosen on: never the sessions that are reported."""


@torch.no_grad()
def collect(model: MeetingModel, cfg: MeetingConfig, corpus: Any, bank: str, encoder: VoiceEncoder | None, device: str,
            kinds: Sequence[str] = ("easy", "twin"), seed_shift: int = 0, masks: Sequence[str] = VAL_MASKS,
            without: Sequence[str] = ("nothing",)) -> list[dict[str, Any]]:
    """Raw answers on validation meetings, so that they can be decoded with any threshold."""
    model.eval()
    rows: list[dict[str, Any]] = []
    for kind in kinds:
        how = SWAP if kind == "swap" else KINDS[kind]
        loader = DataLoader(ValSessions(cfg, corpus, bank, **{"twin": False, **how}, seed_shift=seed_shift), batch_size=max(1, cfg.batch_size // 4),
                            collate_fn=collate, num_workers=min(4, cfg.num_workers))
        for raw in loader:
            full = prepare(raw, None, device)
            refs: dict[int, dict[str, torch.Tensor]] = {}
            for bits in masks:
                mask = torch.tensor([c == "1" for c in bits], device=device).expand(len(full["mask"]), -1)
                ref = bits.index("1")
                if ref not in refs:
                    refs[ref] = features(full["audio"], mask, encoder)
                b = {**full, **refs[ref], "mask": mask}
                for drop in without:
                    with autocast(device):
                        last = run_without(model, b, drop)["layers"][-1]
                    for i in range(len(mask)):
                        act = b["activity"][i].cpu().numpy()
                        T = act.shape[1] // 2 * 2
                        share = act[:, :T].reshape(len(act), -1, 2).mean(-1)
                        rows.append({"kind": kind, "M": int(mask[0].sum()), "without": drop,
                                     "n": int(b["present"][i].sum()), "xy": b["xy"][i].cpu().numpy(),
                                     "speaking": share[b["present"][i].cpu().numpy()] >= 0.5,
                                     "truth": np.where(share.max(0) >= 0.5, share.argmax(0), -1),
                                     "truth_voice": window_truth(b["voice_activity"][i].cpu().numpy()) if kind == "swap" else None,
                                     "answer": {k: v[i : i + 1].float().cpu() for k, v in last.items()}})
    model.train()
    return rows


def window_truth(activity: np.ndarray) -> np.ndarray:
    """Talker per 0.25 s window of ``[N, tokens]`` activity, ``-1`` where nobody speaks."""
    T = activity.shape[1] // 2 * 2
    share = activity[:, :T].reshape(len(activity), -1, 2).mean(-1)
    return np.where(share.max(0) >= 0.5, share.argmax(0), -1)


def followed(rows: Sequence[dict[str, Any]], exist_at: float, speak_at: float) -> dict[str, Any]:
    """Seat-swapping sessions: how well the answer matches the seats and how well it matches the voices.

    ``one_talker`` is the better of the two for an answer that calls everything one talker.
    """
    from eval_hard import speaker_accuracy

    out: dict[str, Any] = {}
    for M in sorted({r["M"] for r in rows}):
        place, voice, floor = [], [], []
        for r in (r for r in rows if r["M"] == M):
            got = decode({"layers": [r["answer"]]}, exist_at, speak_at)[0]["talkers"]
            one = np.zeros_like(got)
            place.append(speaker_accuracy(r["truth"], got))
            voice.append(speaker_accuracy(r["truth_voice"], got))
            floor.append(max(speaker_accuracy(r["truth"], one), speaker_accuracy(r["truth_voice"], one)))
        out[str(M)] = {"follows_place": round(float(np.mean(place)), 4), "follows_voice": round(float(np.mean(voice)), 4),
                       "one_talker": round(float(np.mean(floor)), 4)}
    return out


def score_rows(rows: Sequence[dict[str, Any]], exist_at: float = 0.0, speak_at: float = 0.5) -> list[dict[str, Any]]:
    from eval_hard import diarization_error, speaker_accuracy

    out = []
    for r in rows:
        got = decode({"layers": [r["answer"]]}, exist_at, speak_at)[0]
        same_seat = r["kind"] in ("same_place", "twin_same_place")
        out.append({"kind": r["kind"], "M": r["M"], "n": r["n"], "without": r["without"],
                    # the two on one seat only: the others can be told apart and would hide what these two show
                    "pair_acc": speaker_accuracy(np.where(r["truth"] <= 1, r["truth"], -1), got["talkers"]) if same_seat else None,
                    "acc": speaker_accuracy(r["truth"], got["talkers"]), "count": got["n"] == r["n"],
                    "der": diarization_error(r["speaking"], got["speaking"]),
                    "azimuth": azimuth_error(r["truth"], got, r["xy"]) if r["M"] >= 2 else None})
    return out


def validate(model: MeetingModel, cfg: MeetingConfig, corpus: Any, bank: str, encoder: VoiceEncoder | None, device: str,
             exist_at: float = 0.0, speak_at: float = 0.5, kinds: Sequence[str] = ("easy", "twin")) -> dict[str, Any]:
    """Spk Acc, talker count, diarisation error and azimuth error on still meetings, by microphone count."""
    return report_of(collect(model, cfg, corpus, bank, encoder, device, kinds), cfg, kinds, exist_at, speak_at)


def report_of(answers: Sequence[dict[str, Any]], cfg: MeetingConfig, kinds: Sequence[str], exist_at: float = 0.0,
              speak_at: float = 0.5) -> dict[str, Any]:
    scored = score_rows(answers, exist_at, speak_at)
    report: dict[str, Any] = {k: summarise([r for r in scored if r["kind"] == k]) for k in kinds}
    report["score"] = selection_score(report, cfg)
    return report


def selection_score(report: dict[str, Any], cfg: MeetingConfig) -> float:
    """What checkpoints are chosen on: one and two microphones, whatever was trained, so that runs trained on
    different numbers are chosen alike.  Twins count only where a model could tell them apart.
    """
    parts = [v["acc"] for m, v in report["easy"]["by_M"].items() if int(m) <= SELECTION_MAX_M]
    if cfg.use_space:
        parts += [v["acc"] for m, v in report["twin"]["by_M"].items() if 2 <= int(m) <= SELECTION_MAX_M]
    return float(np.mean(parts))


def solvable(row: dict[str, Any], cfg: MeetingConfig) -> bool:
    """Whether a session asks for something this model could know: no twins without space, none on one microphone.

    Thresholds are chosen on these; like checkpoints, on at most :data:`SELECTION_MAX_M` microphones.
    """
    if row["kind"] in CHECKS or row["M"] > SELECTION_MAX_M:
        return False
    return row["kind"] != "twin" or (cfg.use_space and row["M"] >= 2)


def choose_thresholds(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """The pair of thresholds with the best Spk Acc + 0.2 x count accuracy - 0.2 x DER."""
    best: tuple[float, float, float] | None = None
    for exist_at in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
        for speak_at in (0.3, 0.4, 0.5, 0.6, 0.7):
            s = score_rows(rows, exist_at, speak_at)
            value = float(np.mean([r["acc"] for r in s if r["acc"] is not None]) + 0.2 * np.mean([r["count"] for r in s])
                          - 0.2 * np.mean([r["der"] for r in s if r["der"] is not None]))
            if best is None or value > best[0]:
                best = (value, exist_at, speak_at)
    return {"exist_at": best[1], "speak_at": best[2], "tuning_score": round(best[0], 4)}


def final_report(model: MeetingModel, cfg: MeetingConfig, corpus: Any, bank: str, encoder: VoiceEncoder | None,
                 device: str) -> dict[str, Any]:
    """Thresholds from their own sessions, then scores, and what is left when a stream is taken away."""
    tuning = collect(model, cfg, corpus, bank, encoder, device, [k for k in KINDS if k not in CHECKS], TUNING_SHIFT)
    tuned = choose_thresholds([r for r in tuning if solvable(r, cfg)])
    cut = tuned["exist_at"], tuned["speak_at"]
    answers = collect(model, cfg, corpus, bank, encoder, device, tuple(KINDS))
    default, report = report_of(answers, cfg, tuple(KINDS)), report_of(answers, cfg, tuple(KINDS), *cut)
    asked = WITHOUT + (WITHOUT_ASR if cfg.asr else ())
    rows = score_rows(collect(model, cfg, corpus, bank, encoder, device, ("easy", "twin"),
                              masks=[m for m in VAL_MASKS if m.count("1") >= 2], without=asked), *cut)
    without = {w: {k: summarise([r for r in rows if r["without"] == w and r["kind"] == k])["by_M"] for k in ("easy", "twin")}
               for w in asked}
    swapped = followed(collect(model, cfg, corpus, bank, encoder, device, ("swap",)), *cut)
    return {"thresholds": tuned, "followed": swapped, "val": report, "val_default_thresholds": default, "without": without}


def azimuth_error(truth: np.ndarray, got: dict[str, Any], xy: np.ndarray) -> float | None:
    """Mean absolute azimuth error over labelled windows, the winning query's answer against its talker's place."""
    keep = truth >= 0
    if not keep.any():
        return None
    want = np.degrees(np.arctan2(xy[truth[keep], 1], xy[truth[keep], 0]))
    said = got["azimuth_deg"][got["talkers"][: len(truth)][keep]]
    return float(np.abs((said - want + 180.0) % 360.0 - 180.0).mean())


def _mean(values: Sequence[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(float(np.mean(known)), 4) if known else None


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def block(part: Sequence[dict[str, Any]]) -> dict[str, Any]:
        az = [r["azimuth"] for r in part if r.get("azimuth") is not None]
        pair = [r.get("pair_acc") for r in part]
        return {"n": len(part), "acc": round(float(np.mean([r["acc"] for r in part if r["acc"] is not None])), 4),
                "count": round(float(np.mean([r["count"] for r in part])), 4),
                "der": _mean([r.get("der") for r in part]), "azimuth_mae_deg": round(float(np.mean(az)), 2) if az else None,
                **({"pair_acc": _mean(pair)} if any(v is not None for v in pair) else {})}

    return {"by_M": {str(m): block([r for r in rows if r["M"] == m]) for m in sorted({r["M"] for r in rows})},
            "by_talkers": {str(n): block([r for r in rows if r["n"] == n]) for n in sorted({r["n"] for r in rows})}}


def lr_at(step: int, cfg: MeetingConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    x = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, x)))


def run_is_complete(run_dir: str | Path, cfg: MeetingConfig) -> bool:
    try:
        s = json.loads(Path(run_dir, "summary.json").read_text(encoding="utf-8"))
        return s["fingerprint"] == cfg.fingerprint() and s["trained_steps"] >= cfg.max_steps
    except (OSError, ValueError, KeyError):
        return False


def train(cfg: MeetingConfig, data_root: Path, run_dir: Path, bank_root: Path, device: str, ecapa_dir: str | None = None,
          log=print, start_from: Path | None = None, teacher: Path | None = None) -> dict[str, Any]:  # noqa: ANN001
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    train_corpus, val_corpus = corpora(cfg, data_root)
    banks = [str(build(MeetingBank(seed, n, cfg.rir_engine), bank_root, log=log))
             for seed, n in ((11, cfg.n_rooms_train), (12, cfg.n_rooms_val))]
    train_banks = [banks[0]] + ([str(build(MeetingBank(13, cfg.n_rooms_extra, cfg.rir_engine), bank_root, log=log))] if cfg.n_rooms_extra else [])
    noises = noise_files(data_root / cfg.noise_root) if cfg.noise_root else None
    encoder = VoiceEncoder(cfg.voice, device, ecapa_dir, cfg.asr) if cfg.use_voice else None
    model = MeetingModel(cfg).to(device)
    if bool(cfg.distill) != (teacher is not None):
        raise SystemExit("settings with distill need --teacher, and --teacher needs settings with distill")
    from meeting.teacher import Teacher

    tutor = Teacher(teacher, device, cfg) if teacher is not None else None
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay}, {"params": rest, "weight_decay": 0.0}],
                            lr=cfg.lr, betas=(0.9, 0.98))
    step, best, checked, commits, spent = 0, -1.0, 0, [commit()], 0.0
    ckpt = run_dir / "ckpt.pt"
    if ckpt.is_file():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if state["fingerprint"] != cfg.fingerprint():
            raise SystemExit(f"{run_dir} was trained with other settings ({state['fingerprint']}); choose another --run-dir")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, best, checked, spent = state["step"], state["best"], state["checked"], state["spent"]
        if (run_dir / "best.pt").is_file():  # may be newer than the checkpoint: never replaced by something worse
            kept = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
            if kept["fingerprint"] == cfg.fingerprint():
                best = max(best, kept["val"]["score"])
        commits = list(dict.fromkeys(state["commits"] + commits))
        log(f"[meeting] resumed at step {step}")
    elif start_from is not None:
        left_out = load_matching(model, torch.load(start_from, map_location=device, weights_only=False)["model"])
        log(f"[meeting] started from {start_from}" + (f"; new or reshaped: {left_out}" if left_out else ""))
    taught_by = tutor.source if tutor is not None else {}
    write_json({**dataclasses.asdict(cfg), "fingerprint": cfg.fingerprint(), "started_from": str(start_from or ""), **taught_by},
               run_dir / "config.json")
    metrics = run_dir / "metrics.jsonl"

    def event(**row: Any) -> None:
        with open(metrics, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step": step, "time": round(time.time(), 1), **row}) + "\n")

    def save() -> None:
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "checked": checked, "commits": commits,
                     "spent": spent + time.time() - started, "fingerprint": cfg.fingerprint()}, ckpt)

    def check() -> dict[str, Any]:
        nonlocal best, checked
        report = validate(model, cfg, val_corpus, banks[1], encoder, device)
        event(kind="val", **report)
        easy, twin = report["easy"]["by_M"], report["twin"]["by_M"]
        log(f"[meeting] step {step} val {report['score']:.4f} | easy " + " ".join(f"M{m}:{v['acc']:.3f}" for m, v in easy.items())
            + " | twin " + " ".join(f"M{m}:{v['acc']:.3f}" for m, v in twin.items()))
        if report["score"] > best:
            best = report["score"]
            atomic_save({"model": model.state_dict(), "step": step, "val": report, "fingerprint": cfg.fingerprint(),
                         "config": dataclasses.asdict(cfg)}, run_dir / "best.pt")
        checked = step
        save()  # a validation that was interrupted is repeated, one that finished is not
        return report

    started = time.time()
    model.train()
    if step and checked < step and (step % cfg.val_every == 0 or step >= cfg.max_steps):
        check()
    if step < cfg.max_steps:
        loader = DataLoader(TrainStream(cfg, train_corpus, train_banks if len(train_banks) > 1 else banks[0], step, noises), batch_size=cfg.batch_size, collate_fn=collate,
                            num_workers=cfg.num_workers, pin_memory=device == "cuda",
                            prefetch_factor=2 if cfg.num_workers else None)
        stream = iter(loader)
        sums: dict[str, list[float]] = {}
        waited, mark = 0.0, time.time()
        while step < cfg.max_steps:
            t0 = time.time()
            raw = next(stream)
            waited += time.time() - t0
            rotate(raw)
            b = prepare(raw, encoder, device)
            b["raw"] = jitter_levels(b["raw"], cfg)
            for group in opt.param_groups:
                group["lr"] = cfg.lr * lr_at(step, cfg)
            taught = None
            if tutor is not None:
                with autocast(device):
                    taught = tutor(b)
            loss, stats = loss_of(model, b, cfg, device, taught)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if bool(torch.isfinite(norm)):
                opt.step()
            else:
                stats["skipped"] = 1.0
            step += 1
            for k, v in {**stats, "loss": float(loss.detach()), "grad_norm": float(norm)}.items():
                sums.setdefault(k, []).append(v)
            if step % cfg.log_every == 0 or step == cfg.max_steps:
                row = {k: round(float(np.mean(v)), 4) for k, v in sums.items()}
                per = (time.time() - mark) / cfg.log_every
                event(kind="train", **row, step_sec=round(per, 3), data_sec=round(waited / cfg.log_every, 3))
                log(f"[meeting] {cfg.name} {step}/{cfg.max_steps} loss {row['loss']:.3f} {per:.2f}s/step (data {waited / cfg.log_every:.2f}s)")
                sums, waited, mark = {}, 0.0, time.time()
            if step % cfg.ckpt_every == 0:
                save()
            if step % cfg.val_every == 0 and step < cfg.max_steps:
                check()
                mark = time.time()
        check()
    weights = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(weights["model"])
    summary = {"run": cfg.name, "fingerprint": cfg.fingerprint(), "trained_steps": step, "best_step": weights["step"], "started_from": str(start_from or ""),
               **taught_by,
               "train_speakers": len(train_corpus), "val_speakers": len(val_corpus), "commits": commits,
               "parameters": sum(p.numel() for p in model.parameters()),
               **({"asr_mix": [round(float(w), 4) for w in model.asr_mix.detach().softmax(0)]} if cfg.asr else {}),
               **final_report(model, cfg, val_corpus, banks[1], encoder, device), "synthetic": cfg.synthetic,
               "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
               "gpu_max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
               "wall_sec": round(spent + time.time() - started, 1), "observation_mode": "full_audio"}
    write_json(summary, run_dir / "summary.json")
    return summary


def load_matching(model: MeetingModel, state: dict[str, torch.Tensor]) -> list[str]:
    """Take every weight whose name and shape match; the names left at their start are returned.

    A run that drops an input (``use_level``) or reads another ASR encoder (``asr_in``) starts from a finished run
    of almost the same model.  Weights the old run had and this one lacks are ignored.
    """
    own = model.state_dict()
    taken = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(taken, strict=False)
    return sorted(k for k in own if k not in taken)


def load_best(run_dir: Path, device: str) -> tuple[MeetingModel, MeetingConfig, dict[str, Any]]:
    weights = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg = MeetingConfig(**weights["config"])
    model = MeetingModel(cfg).to(device)
    model.load_state_dict(weights["model"])
    model.eval()
    return model, cfg, weights


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", nargs="*", default=[], help="key=JSON")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, default=REPO / "runs" / "rirbanks")
    parser.add_argument("--ecapa-dir", default=None)
    parser.add_argument("--start-from", type=Path, default=None, help="best.pt of a run with the same model, used when there is no checkpoint yet")
    parser.add_argument("--teacher", type=Path, default=None, help="best.pt of a finished run to follow (settings: distill)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    overrides = {k: json.loads(v) for k, _, v in (o.partition("=") for o in args.override)}
    cfg = MeetingConfig.load(args.config, overrides)
    if run_is_complete(args.run_dir, cfg):
        print(f"[meeting] {cfg.name} is complete")
        return 0
    random.seed(cfg.seed)
    print(json.dumps(train(cfg, args.data_root, args.run_dir, args.bank_root, args.device, args.ecapa_dir,
                           start_from=args.start_from, teacher=args.teacher), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
