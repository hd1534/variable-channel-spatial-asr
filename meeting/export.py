"""Write the meetings a run trains and validates on to disk::

    python3 -m meeting.export --config configs/meeting/meeting_b.json --part train --n 200 --out datasets
    python3 -m meeting.export --config configs/meeting/meeting_b.json --part val --kinds easy twin --out datasets

Training draws meetings on the fly and never stores them; this writes the same ones.  ``train`` gives the
first ``--n`` meetings of an uninterrupted run, in the order the loader hands them to the model (a resumed run
draws fresh ones).  The random turn of the coordinate frame and the per-microphone level jitter are applied to
the features during training and are not part of the audio.  ``val`` gives the fixed validation meetings that
checkpoints are chosen on (the same for every run); every microphone subset is cut from the same four channels.

A part goes to ``<out>/<config name>-train/`` or ``<out>/val-<kind>/``: ``audio/<id>.flac`` (four channels, 16 kHz,
16 bit: the render is already on that grid, so nothing is lost), ``sessions.jsonl`` (one line per meeting) and
``manifest.json``.  Every meeting holds all four channels; ``mask`` says which ones the model was given.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch

from meeting.bank import MeetingBank, build
from meeting.config import SAMPLES_PER_TOKEN, TOKEN_SEC, MeetingConfig
from meeting.scenes import SR, ValSessions, collate, noise_files, TrainStream

VERSION = 1
KINDS = ("easy", "twin", "overlap", "same_place", "twin_same_place")


def train_bank(cfg: MeetingConfig, bank_root: Path, log=print) -> str | list[str]:  # noqa: ANN001
    """The training rooms of ``cfg``, built where missing (as :func:`meeting.train.train`)."""
    first = str(build(MeetingBank(11, cfg.n_rooms_train, cfg.rir_engine), bank_root, log=log))
    if cfg.n_rooms_extra:
        return [first, str(build(MeetingBank(13, cfg.n_rooms_extra, cfg.rir_engine), bank_root, log=log))]
    return first


def val_bank(cfg: MeetingConfig, bank_root: Path, log=print) -> str:  # noqa: ANN001
    """The validation rooms (the same for every run)."""
    return str(build(MeetingBank(12, cfg.n_rooms_val, cfg.rir_engine), bank_root, log=log))


def val_corpus(cfg: MeetingConfig, data_root: Path) -> Any:
    """The validation talkers alone, with the same guards as :func:`meeting.train.corpora`."""
    from training.corpus import eval_t2_speakers, librispeech_corpus, synthetic_corpus

    if cfg.synthetic:
        return synthetic_corpus(8, 8, "val")
    corpus = librispeech_corpus(data_root / cfg.val_root, exclude_eval_split=True)
    leaked = set(corpus.speakers) & eval_t2_speakers()
    if leaked:
        raise ValueError(f"evaluation speakers in validation data: {sorted(leaked)[:5]}")
    return corpus


def train_items(cfg: MeetingConfig, corpus: Any, bank: str | list[str], n: int, noises: list[str] | None = None) -> Iterator[dict[str, Any]]:
    """The first ``n`` training meetings in the order the model sees them.

    With ``W`` loader workers, batch ``b`` comes whole from worker ``b mod W`` and each worker draws its own stream.
    """
    workers = max(1, cfg.num_workers)
    stream = TrainStream(cfg, corpus, bank, 0, noises)
    streams = [stream.items(w) for w in range(workers)]
    for k in range(n):
        yield next(streams[(k // cfg.batch_size) % workers])


def val_items(cfg: MeetingConfig, corpus: Any, bank: str, kind: str) -> Iterator[dict[str, Any]]:
    from meeting.train import KINDS as HOW

    sessions = ValSessions(cfg, corpus, bank, **{"twin": False, **HOW[kind]})
    for i in range(len(sessions)):
        yield sessions[i]


def segments(active: np.ndarray) -> list[list[float]]:
    """``[tokens]`` booleans -> ``[[start, end], ...]`` in seconds.

    >>> segments(np.array([0, 1, 1, 0, 1], dtype=bool))
    [[0.125, 0.375], [0.5, 0.625]]
    """
    edges = np.flatnonzero(np.diff(np.concatenate([[0], active.astype(np.int8), [0]])))
    return [[round(int(a) * TOKEN_SEC, 3), round(int(b) * TOKEN_SEC, 3)] for a, b in zip(edges[::2], edges[1::2])]


def activity_of(row: dict[str, Any]) -> np.ndarray:
    """``[talkers, tokens]`` speech activity back from a ``sessions.jsonl`` row."""
    tokens = int(round(row["seconds"] * SR)) // SAMPLES_PER_TOKEN
    out = np.zeros((len(row["talkers"]), tokens), dtype=bool)
    for j, t in enumerate(row["talkers"]):
        for a, b in t["speech"]:
            out[j, int(round(a / TOKEN_SEC)) : int(round(b / TOKEN_SEC))] = True
    return out


def label(item: dict[str, Any], audio: np.ndarray) -> dict[str, Any]:
    present = np.flatnonzero(item["present"])
    return {"mask": "".join("1" if m else "0" for m in item["mask"]), "seconds": round(audio.shape[-1] / SR, 3),
            "n_talkers": len(present), "snr_db": None if math.isnan(float(item["snr_db"])) else round(float(item["snr_db"]), 2),
            "mic_xy_m": np.round(item["mic_xy"], 4).tolist(),
            "talkers": [{"xy_m": np.round(item["xy"][j], 4).tolist(), "speech": segments(item["activity"][j])} for j in present]}


def write(items: Iterator[dict[str, Any]], n: int, folder: Path, about: dict[str, Any], device: str, log=print) -> Path:  # noqa: ANN001
    """Render ``n`` meetings on ``device`` and write them; a finished part is left alone."""
    import soundfile as sf

    from training.render import render_batch

    manifest = folder / "manifest.json"
    if manifest.is_file() and {k: v for k, v in json.loads(manifest.read_text(encoding="utf-8")).items() if k in about} == about:
        log(f"[export] {folder.name}: already written")
        return folder
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    chunk: list[dict[str, Any]] = []

    def flush() -> None:
        batch = {k: v.to(device) for k, v in collate(chunk).items()}
        audio = render_batch({**batch, "mask": torch.ones_like(batch["mask"])})["audio"].cpu().numpy()
        for item, wave in zip(chunk, audio):
            sid = f"{len(rows):05d}"
            pcm = np.clip(np.round(wave * 32768.0), -32768, 32767).astype(np.int16)
            sf.write(folder / "audio" / f"{sid}.flac", pcm.T, SR, subtype="PCM_16")
            rows.append(json.dumps({"id": sid, "audio": f"audio/{sid}.flac", **label(item, wave)}))
        chunk.clear()
        log(f"[export] {folder.name}: {len(rows)}/{n}")

    for item in items:
        item = dict(item, dry=np.asarray(item["dry"], dtype=np.float32))
        chunk.append(item)
        if len(chunk) == 8:
            flush()
    if chunk:
        flush()
    text = "\n".join(rows) + "\n"
    (folder / "sessions.jsonl").write_text(text, encoding="utf-8")
    tmp = manifest.with_name("manifest.json.tmp")
    tmp.write_text(json.dumps({**about, "n_sessions": len(rows), "sessions_sha256": hashlib.sha256(text.encode()).hexdigest()},
                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, manifest)
    return folder


def export(cfg: MeetingConfig, part: str, out: Path, data_root: Path, bank_root: Path, n: int = 200,
           kinds: Sequence[str] = ("easy", "twin"), device: str = "cpu", log=print) -> list[Path]:  # noqa: ANN001
    from meeting.train import commit, corpora

    about = {"version": VERSION, "config": cfg.name, "fingerprint": cfg.fingerprint(), "part": part, "commit": commit(),
             "settings": json.loads(json.dumps(dataclasses.asdict(cfg)))}
    if part == "train":
        corpus = corpora(cfg, data_root)[0]
        noises = noise_files(data_root / cfg.noise_root) if cfg.noise_root else None
        return [write(train_items(cfg, corpus, train_bank(cfg, bank_root, log), n, noises), n, out / f"{cfg.name}-train",
                      {**about, "speakers": len(corpus)}, device, log)]
    # every run validates on the same meetings, so the folder is not named after the run
    corpus, bank = val_corpus(cfg, data_root), val_bank(cfg, bank_root, log)
    return [write(val_items(cfg, corpus, bank, kind), cfg.n_val, out / f"val-{kind}", {**about, "kind": kind, "speakers": len(corpus)},
                  device, log) for kind in kinds]


def read_session(folder: str | Path, i: int) -> dict[str, Any]:
    """Meeting ``i`` of a written part: ``audio [4, S]`` float, ``mask [4]`` bool, ``activity [talkers, tokens]`` and its row."""
    import soundfile as sf

    folder = Path(folder)
    row = json.loads((folder / "sessions.jsonl").read_text(encoding="utf-8").splitlines()[i])
    audio = sf.read(folder / row["audio"], dtype="int16", always_2d=True)[0].T.astype(np.float32) / 32768.0
    return {"audio": audio, "mask": np.array([c == "1" for c in row["mask"]]), "activity": activity_of(row), "row": row}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", choices=("train", "val"), required=True)
    parser.add_argument("--n", type=int, default=200, help="train: how many meetings")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=["easy", "twin"], help="val: which kinds")
    parser.add_argument("--out", type=Path, default=Path("datasets"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--bank-root", type=Path, default=Path("runs/rirbanks"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    for folder in export(MeetingConfig.load(args.config), args.part, args.out, args.data_root, args.bank_root, args.n,
                         args.kinds, args.device):
        print(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
