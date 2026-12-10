"""Word-aligned multi-talker meeting generator and exact-word Turn/Full slicer for SASR.

- :class:`WordTimedReader` wraps :class:`trackc.scenes.AlignedReader` and reports, for the piece it just returned, each
  word's ``(word, start_sample, end_sample)`` from the forced alignment.
- :func:`draw_sasr_meeting` attaches those times to every turn: ``(talker, first, last, text, timed_words)``.
- :func:`assign_turn_words` gives a crop **only the words whose aligned interval lies at least half inside it**, so a
  disturbed boundary never supervises a clipped or inaudible word; evaluation still scores the full reference.
- :func:`full_windows` covers a whole session with windows short enough for the ASR backbones (``full`` mode).
"""

from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

import spec
from meeting.bank import Rooms
from meeting.config import MeetingConfig
from meeting.scenes import VAL_SNRS, draw
from sasr.config import SasrConfig
from sasr.physics import ACTIVITY_STEP_SEC, HOP, SR
from trackc.scenes import AlignedReader
from trackc.text import normalise
from trackc2.scenes import disturb, draw_mask, states, with_microphones
from training.corpus import SpeechCorpus, Utterance

TimedWord = tuple[str, int, int]
"""(normalised_word, abs_start_sample, abs_end_sample) within the meeting."""
FULL_SLACK_SEC = 5.0
"""Room a ``full``-mode cut has to move toward the talker's silence (the Cohere extractor searches the same 5 s)."""
QUIET_MARGIN_SEC = 0.5
"""Silence of the talker wanted on both sides of a ``full``-mode cut."""


class WordTimedReader:
    """Adapter around :class:`AlignedReader` recording per-word relative sample offsets for each drawn turn."""

    def __init__(self, alignments: Mapping[str, Any]) -> None:
        self.base = AlignedReader(alignments)
        self.last_text = ""
        self.last_word_spans: list[tuple[str, int, int]] = []

    def __call__(self, rng: random.Random, corpus: SpeechCorpus, utts: Sequence[Utterance]) -> "WordTimedReader":
        inst = WordTimedReader(self.base.alignments)
        inst._inner = self.base(rng, corpus, utts)
        return inst

    @property
    def utt(self) -> Any:
        return self._inner.utt

    @utt.setter
    def utt(self, val: Any) -> None:
        self._inner.utt = val

    def take(self, seconds: float) -> tuple[Any, np.ndarray]:
        inner = self._inner
        utt, seg = inner.take(seconds)
        self.last_text = inner.last_text
        # The inner reader may have moved to another utterance, so the first word is read back from what it
        # returned: the piece ends before word ``next_word`` and holds as many words as ``last_text``.
        last = inner.next_word
        first = last - len(inner.last_text.split(" ")) if inner.last_text else last
        spans: list[tuple[str, int, int]] = []
        if 0 <= first < last and inner.cuts[first] is not None and " ".join(str(w) for w, _, _ in inner.words[first:last]) == inner.last_text:
            begin_sec = float(inner.cuts[first])
            for w, ws, we in inner.words[first:last]:
                nw = normalise(str(w)).strip()
                if nw:
                    rel_a = min(max(0, len(seg) - 1), max(0, int(round((float(ws) - begin_sec) * SR))))
                    rel_b = min(len(seg), max(rel_a + 1, int(round((float(we) - begin_sec) * SR))))
                    spans.append((nw, rel_a, rel_b))
        self.last_word_spans = spans
        return utt, seg


def scene_config(cfg: SasrConfig) -> MeetingConfig:
    return MeetingConfig(cfg.name, synthetic=cfg.synthetic, train_sec=cfg.seconds, n_talkers=cfg.n_talkers)


def draw_sasr_meeting(
    rng: random.Random,
    corpus: Any,
    rooms: Rooms,
    cfg: SasrConfig,
    reader: WordTimedReader | AlignedReader,
    *,
    n_talkers: int,
    overlap: bool,
    snr_db: float,
    noisy: bool = True,
    twin: bool = False,
    same_place: bool = False,
    mask: np.ndarray | None = None,
    attempts: int = 50,
) -> dict[str, Any]:
    """Draw one word-aligned meeting with session ``words``, turn tuples, and exact ``timed_words`` per talker."""
    chosen_mask = draw_mask(rng, cfg.m_weights) if mask is None else mask
    if int(chosen_mask.sum()) < 2:
        twin = False
    if twin and same_place:
        same_place = False

    timed_factory = reader if isinstance(reader, WordTimedReader) else WordTimedReader(reader.alignments)

    for _ in range(attempts):

        class _HookReader:
            def __init__(self, idx: int, inner: WordTimedReader) -> None:
                self.idx, self.inner = idx, inner
                self.last_text = ""
                self.takes: list[tuple[str, int, list[tuple[str, int, int]]]] = []

            @property
            def utt(self) -> Any:
                return self.inner.utt

            @utt.setter
            def utt(self, val: Any) -> None:
                self.inner.utt = val

            def take(self, sec: float) -> tuple[Any, np.ndarray]:
                u, seg = self.inner.take(sec)
                self.last_text = self.inner.last_text
                self.takes.append((self.last_text, len(seg), list(self.inner.last_word_spans)))
                return u, seg

        # draw() makes one reader per talker, in talker order
        hooks: list[_HookReader] = []

        def make_hook(r: random.Random, c: SpeechCorpus, u: Sequence[Utterance]) -> _HookReader:
            hk = _HookReader(len(hooks), timed_factory(r, c, u))
            hooks.append(hk)
            return hk

        # draw() may read a talker up to 20 times for one turn (digital silence) and keeps the last piece, so
        # every piece is logged here and matched to the accepted turns afterwards.
        item = draw(
            rng,
            corpus,
            rooms,
            scene_config(cfg),
            seconds=cfg.seconds,
            n_talkers=n_talkers,
            twin=twin,
            same_place=same_place,
            noisy=noisy,
            snr_db=snr_db,
            move=False,
            overlap=overlap,
            turn_max=rng.uniform(2.0, 6.0),
            gain_jitter_db=2.0,
            make_reader=make_hook,
            overlap_sec=cfg.overlap_sec,
            overlap_turns=cfg.overlap_turns,
        )
        raw_turns = sorted(item.pop("turns"), key=lambda t: t[1])
        next_take = [0] * len(hooks)
        clean_turns: list[tuple[Any, ...]] = []
        for k, a, b, w in raw_turns:
            nw = normalise(w).strip()
            if not nw:
                continue
            timed: tuple[TimedWord, ...] = ()
            takes = hooks[k].takes if k < len(hooks) else []
            for j in range(next_take[k], len(takes)):
                take_text, take_len, rel_spans = takes[j]
                if take_text == w and take_len == b - a:
                    next_take[k] = j + 1
                    timed = tuple((word, int(a) + ra, int(a) + rb) for word, ra, rb in rel_spans)
                    break
            # the aligned words must spell exactly the turn's text; otherwise the crop falls back to character shares
            if " ".join(word for word, _, _ in timed) != nw:
                timed = ()
            clean_turns.append((int(k), int(a), int(b), nw, timed))

        words = [" ".join(t[3] for t in clean_turns if t[0] == j) for j in range(n_talkers)]
        if all(words) and item["present"][:n_talkers].all():
            item["words"] = words
            item["turns"] = clean_turns
            item["mask"] = chosen_mask
            return item
    raise RuntimeError("could not draw a meeting in which every talker speaks")


def activity_spans(
    active_1d: np.ndarray | torch.Tensor,
    total_samples: int,
    step_sec: float = ACTIVITY_STEP_SEC,
    merge_gap_sec: float = 0.6,
    pad_sec: float = 0.35,
    max_sec: float = 20.0,
    min_sec: float = 0.35,
) -> list[tuple[int, int]]:
    """Convert 1-D boolean activity tokens into padded ``(start_sample, end_sample)`` spans (multiples of ``HOP``).

    >>> activity_spans([0, 1, 1, 0, 1, 0, 0, 0], 16000, step_sec=0.125, merge_gap_sec=0.3, pad_sec=0.1)
    [(320, 11680)]
    """
    arr = active_1d.detach().cpu().numpy() if torch.is_tensor(active_1d) else np.asarray(active_1d)
    runs: list[list[float]] = []
    for idx, on in enumerate(arr.astype(bool)):
        if not on:
            continue
        start = idx * step_sec
        end = start + step_sec
        if runs and start - runs[-1][1] <= merge_gap_sec:
            runs[-1][1] = end
        else:
            runs.append([start, end])

    limit_sec = total_samples / SR
    spans: list[tuple[int, int]] = []
    for a_sec, b_sec in runs:
        a_sec = max(0.0, a_sec - pad_sec)
        b_sec = min(limit_sec, b_sec + pad_sec)
        while b_sec - a_sec > max_sec:
            s0 = (int(round(a_sec * SR)) // HOP) * HOP
            s1 = min(total_samples, ((int(round((a_sec + max_sec) * SR)) + HOP - 1) // HOP) * HOP)
            if (s1 - s0) / SR >= min_sec:
                spans.append((s0, s1))
            a_sec += max_sec
        s0 = (int(round(a_sec * SR)) // HOP) * HOP
        s1 = min(total_samples, ((int(round(b_sec * SR)) + HOP - 1) // HOP) * HOP)
        if (s1 - s0) / SR >= min_sec:
            spans.append((s0, s1))
    return spans


def turn_word_spans(turn: Sequence[Any]) -> list[TimedWord]:
    """Each word of a turn with its sample interval in the meeting.

    A turn drawn by :func:`draw_sasr_meeting` carries the forced-alignment times as its fifth element.  A bare
    ``(talker, first, last, text)`` turn has none, and its span is divided by character length instead.

    >>> turn_word_spans((0, 0, 1000, "a bcd"))
    [('a', 0, 250), ('bcd', 250, 1000)]
    >>> turn_word_spans((0, 0, 1000, "a bcd", (("a", 0, 100), ("bcd", 700, 1000))))
    [('a', 0, 100), ('bcd', 700, 1000)]
    """
    if len(turn) > 4 and turn[4]:
        return [(str(w), int(wa), int(wb)) for w, wa, wb in turn[4]]
    a, b, toks = int(turn[1]), int(turn[2]), str(turn[3]).split()
    weights = [max(1, len(tok)) for tok in toks]
    total, dur, cursor = max(1, sum(weights)), max(1, b - a), 0
    out: list[TimedWord] = []
    for tok, weight in zip(toks, weights):
        wa = a + int(round(dur * cursor / total))
        cursor += weight
        out.append((tok, wa, a + int(round(dur * cursor / total))))
    return out


def assign_turn_words(
    spans: list[tuple[int, int]],
    turns: Sequence[Sequence[Any]],
    talker: int,
) -> list[str]:
    """Give each ``(sa, sb)`` crop the words of ``talker`` whose interval lies at least half inside it.

    A word goes to the crop it overlaps most, and to none when less than half of it is audible there, so a crop
    cut by a disturbed diarization boundary is never asked for a word it does not contain.

    >>> turns = [(0, 0, 16000, "one two", (("one", 0, 3000), ("two", 12000, 16000)))]
    >>> assign_turn_words([(0, 8000), (8000, 16000)], turns, 0)
    ['one', 'two']
    >>> assign_turn_words([(0, 13000)], turns, 0)
    ['one']
    """
    if not spans:
        return []
    buckets: list[list[tuple[int, str]]] = [[] for _ in spans]
    for turn in turns:
        if int(turn[0]) != talker or not str(turn[3]).strip():
            continue
        for tok, wa, wb in turn_word_spans(turn):
            w_dur = max(1, wb - wa)
            best_idx, best_ov = -1, 0
            for idx, (sa, sb) in enumerate(spans):
                ov = max(0, min(wb, sb) - max(wa, sa))
                if ov > best_ov:
                    best_ov, best_idx = ov, idx
            if best_idx >= 0 and best_ov >= 0.5 * w_dur:
                buckets[best_idx].append((wa, tok))

    return [" ".join(tok for _, tok in sorted(bkt, key=lambda t: t[0])) for bkt in buckets]


def _quiet_cut(active: np.ndarray, step_sec: float, ideal: float, lo: float, hi: float) -> float:
    """Time in ``[lo, hi]`` closest to ``ideal`` at which the talker has been, and stays, silent the longest."""
    n = len(active)
    before = np.zeros(n + 1, dtype=np.int64)  # silent tokens ending at boundary j
    after = np.zeros(n + 1, dtype=np.int64)  # silent tokens starting at boundary j
    for j in range(1, n + 1):
        before[j] = 0 if active[j - 1] else before[j - 1] + 1
    for j in range(n - 1, -1, -1):
        after[j] = 0 if active[j] else after[j + 1] + 1
    want = max(1, int(round(QUIET_MARGIN_SEC / step_sec)))
    best_key, best_time = None, min(hi, max(lo, ideal))
    for j in range(int(math.ceil(lo / step_sec - 1e-9)), int(math.floor(hi / step_sec + 1e-9)) + 1):
        left = int(before[j]) if j <= n else want
        right = int(after[j]) if j < n else want
        key = (min(left, right, want), -abs(j * step_sec - ideal))
        if best_key is None or key > best_key:
            best_key, best_time = key, j * step_sec
    return float(best_time)


def full_windows(
    active_1d: np.ndarray | torch.Tensor,
    total_samples: int,
    step_sec: float = ACTIVITY_STEP_SEC,
    max_sec: float = 30.0,
) -> list[tuple[int, int]]:
    """Cover a whole session with windows of at most ``max_sec``, cut where the talker is silent.

    The ASR backbones were trained on clips of about 30 s (the Cohere extractor itself splits longer audio), so a
    session that does not fit is cut into ``ceil(total / (max_sec - 5))`` pieces.  Each cut starts from its even
    position and moves to the nearest point with half a second of the talker's silence on both sides, without
    letting any piece exceed ``max_sec``.  Windows in which the talker is never active are left out.

    >>> full_windows([1] * 80, 160000, step_sec=0.125, max_sec=30.0)
    [(0, 160000)]
    >>> on = [1] * 150 + [0] * 20 + [1] * 150      # 40 s, silent from 18.75 s to 21.25 s
    >>> full_windows(on, 640000, step_sec=0.125, max_sec=30.0)
    [(0, 320000), (320000, 640000)]
    >>> full_windows([1] * 100 + [0] * 220, 640000, step_sec=0.125, max_sec=30.0)
    [(0, 320000)]
    """
    arr = (active_1d.detach().cpu().numpy() if torch.is_tensor(active_1d) else np.asarray(active_1d)).astype(bool)
    total_sec = total_samples / SR
    cuts: list[float] = []
    if 0 < max_sec < total_sec:
        n = int(math.ceil(total_sec / max(step_sec, max_sec - FULL_SLACK_SEC)))
        prev = 0.0
        for i in range(1, n):
            lo = max(prev + step_sec, total_sec - (n - i) * max_sec)
            hi = min(prev + max_sec, total_sec - step_sec)
            prev = _quiet_cut(arr, step_sec, total_sec * i / n, lo, hi)
            cuts.append(prev)
    edges = [0, *[(int(round(c * SR)) // HOP) * HOP for c in cuts], total_samples]
    windows: list[tuple[int, int]] = []
    for a, b in zip(edges, edges[1:]):
        first = int(math.floor(a / SR / step_sec + 1e-9))
        last = int(math.ceil(b / SR / step_sec - 1e-9))
        if b > a and arr[first:last].any():
            windows.append((a, b))
    return windows


class SasrTrainStream(IterableDataset):
    def __init__(self, cfg: SasrConfig, corpus: Any, bank: str, alignments: Mapping[str, Any], start_step: int = 0) -> None:
        self.cfg, self.corpus, self.bank, self.alignments, self.start = cfg, corpus, bank, alignments, start_step

    def __iter__(self):  # noqa: ANN204
        info = get_worker_info()
        rng = random.Random(f"sasr:{self.cfg.seed}:{self.start}:{info.id if info else 0}")
        rooms, reader = Rooms(self.bank), WordTimedReader(self.alignments)
        while True:
            mask = draw_mask(rng, self.cfg.m_weights)
            twin = (int(mask.sum()) >= 2) and (rng.random() < self.cfg.twin_prob)
            same_place = (not twin) and (rng.random() < self.cfg.same_place_prob)
            yield draw_sasr_meeting(
                rng,
                self.corpus,
                rooms,
                self.cfg,
                reader,
                n_talkers=rng.randint(*self.cfg.n_talkers),
                overlap=rng.random() < self.cfg.overlap_prob,
                snr_db=rng.uniform(*self.cfg.snr_db),
                noisy=rng.random() < self.cfg.noise_prob,
                twin=twin,
                same_place=same_place,
                mask=mask,
            )


class SasrValSessions(Dataset):
    def __init__(self, cfg: SasrConfig, corpus: Any, bank: str, alignments: Mapping[str, Any]) -> None:
        self.cfg, self.corpus, self.bank, self.alignments = cfg, corpus, bank, alignments

    def __len__(self) -> int:
        return self.cfg.n_val

    def __getitem__(self, i: int) -> dict[str, Any]:
        rng = random.Random(f"sasr-val:{i}")
        lo, hi = self.cfg.n_talkers
        item = draw_sasr_meeting(
            rng,
            self.corpus,
            Rooms(self.bank),
            self.cfg,
            WordTimedReader(self.alignments),
            n_talkers=lo + (i // 2) % (hi - lo + 1),
            overlap=(i % 2 == 1),
            snr_db=VAL_SNRS[i % 3],
            twin=(i % 6 == 3),
            same_place=(i % 6 == 5),
        )
        item["overlapped"] = i % 2 == 1
        return item


def collate_sasr(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "words": [it["words"] for it in items],
        "turns": [it["turns"] for it in items],
        "overlapped": [it.get("overlapped", False) for it in items],
    }
    out.update({k: torch.as_tensor(np.stack([np.asarray(it[k]) for it in items])) for k in items[0] if k not in out})
    return out


__all__ = [
    "SasrTrainStream",
    "SasrValSessions",
    "WordTimedReader",
    "activity_spans",
    "assign_turn_words",
    "collate_sasr",
    "disturb",
    "draw_sasr_meeting",
    "full_windows",
    "states",
    "turn_word_spans",
    "with_microphones",
]
