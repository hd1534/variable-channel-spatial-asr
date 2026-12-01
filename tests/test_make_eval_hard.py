"""Still talkers, 2-6 of them: same sessions across pair types, identical voice for twins, scoring."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy  # noqa: F401
    import soundfile  # noqa: F401
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("numpy, scipy, soundfile and torch are required") from None

import eval_hard
import make_eval_hard as hard


class TestHardSets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.sets = hard.generate(Path(cls.tmp.name) / "hard", 5, 11, None, "fallback_ism", True, 1, log=lambda *_: None)
        cls.truth = {k: [json.loads(x) for x in (d / "ground_truth.jsonl").read_text().splitlines()]
                     for k, d in cls.sets.items()}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_every_pair_and_noise_condition_is_written(self) -> None:
        self.assertEqual(set(self.sets), {f"{p}-{n}" for p in hard.PAIRS for n in hard.NOISES})
        for rows in self.truth.values():
            self.assertEqual(len(rows), 5 * 6)

    def test_two_to_six_talkers_and_everyone_speaks(self) -> None:
        for rows in self.truth.values():
            self.assertEqual(sorted(r["n_talkers"] for r in rows[::6]), [2, 3, 4, 5, 6])
            for r in rows:
                self.assertEqual(len(r["talkers"]), r["n_talkers"])
                self.assertEqual({f["speaker"] for f in r["frames"]}, set(r["talkers"]))
                self.assertEqual(set(r["final_transcripts_reference"]), set(r["talkers"]))
                self.assertLessEqual(r["turns"][-1]["end_sec"], hard.SESSION_SEC)

    def test_pair_types_share_rooms_and_positions(self) -> None:
        for other in ("twin-clean", "similar-clean"):
            for a, b in zip(self.truth["easy-clean"], self.truth[other]):
                self.assertEqual(a["room_dims_xyz_m"], b["room_dims_xyz_m"])
                pos = [sorted((t["azimuth_deg"], t["distance_m"]) for t in r["talkers"].values()) for r in (a, b)]
                self.assertEqual(*pos)

    def test_talkers_are_apart(self) -> None:
        for row in self.truth["easy-clean"]:
            az = [t["azimuth_deg"] for t in row["talkers"].values()]
            self.assertGreaterEqual(min(hard._azimuth_gap(a, b) for i, a in enumerate(az) for b in az[:i]),
                                    hard.MIN_AZIMUTH_GAP_DEG)

    def test_turns_do_not_overlap_and_reuse_no_utterance(self) -> None:
        for name, rows in self.truth.items():
            for r in rows:
                if not name.startswith("overlap"):
                    self.assertTrue(all(a["end_sec"] <= b["start_sec"] for a, b in zip(r["turns"], r["turns"][1:])))
                utts = [t["utt_id"] for t in r["turns"]]
                self.assertEqual(len(utts), len(set(utts)))

    def test_exactly_one_voice_is_shared_by_twins(self) -> None:
        for r in self.truth["twin-noisy"]:
            people = [t["speaker_id"] for t in r["talkers"].values()]
            self.assertEqual(len(set(people)), r["n_talkers"] - 1)
        for r in self.truth["easy-noisy"] + self.truth["similar-noisy"]:
            self.assertEqual(len({t["speaker_id"] for t in r["talkers"].values()}), r["n_talkers"])

    def test_together_puts_two_people_on_one_seat(self) -> None:
        for easy, r in zip(self.truth["easy-clean"], self.truth["together-clean"]):
            where = [(t["azimuth_deg"], t["distance_m"]) for t in r["talkers"].values()]
            self.assertEqual(len(set(where)), r["n_talkers"] - 1)
            self.assertEqual(len({t["speaker_id"] for t in r["talkers"].values()}), r["n_talkers"])
            self.assertEqual(easy["room_dims_xyz_m"], r["room_dims_xyz_m"])

    def test_together_differs_from_easy_only_in_the_seat(self) -> None:
        for easy, r in zip(self.truth["easy-clean"], self.truth["together-clean"]):
            self.assertEqual(easy["turns"], r["turns"])
            self.assertEqual(easy["final_transcripts_reference"], r["final_transcripts_reference"])

    def test_overlap_is_two_talkers_at_most_and_never_one_over_themselves(self) -> None:
        both = 0
        for r in self.truth["overlap-clean"]:
            activity = eval_hard.truth_activity(r)
            self.assertLessEqual(int(activity.sum(0).max()), 2)
            both += int((activity.sum(0) == 2).sum())
            self.assertEqual(len(activity), r["n_talkers"])
            for who in {t["speaker"] for t in r["turns"]}:
                mine = sorted((t["start_sec"], t["end_sec"]) for t in r["turns"] if t["speaker"] == who)
                self.assertTrue(all(a[1] <= b[0] for a, b in zip(mine, mine[1:])))
        self.assertGreater(both, 20)
        for r in self.truth["easy-clean"]:
            self.assertLessEqual(int((eval_hard.truth_activity(r).sum(0) > 1).sum()), 0)

    def test_similar_talkers_have_one_sex(self) -> None:
        for r in self.truth["similar-clean"]:
            self.assertEqual(len({t["sex"] for t in r["talkers"].values()}), 1)

    def test_noise_level_is_recorded_only_where_there_is_noise(self) -> None:
        self.assertTrue(all(r["snr_db"] is None for r in self.truth["twin-clean"]))
        self.assertTrue(all(r["snr_db"] in (5.0, 10.0, 20.0) for r in self.truth["twin-noisy"]))

    def test_space_separates_twins_but_not_with_one_microphone(self) -> None:
        results = eval_hard.run_cluster(self.sets["twin-clean"], "space", "known", 1.0)
        by_M = eval_hard.summarise(results)["by_M"]
        self.assertGreater(by_M["4"]["spk_acc"], by_M["1"]["spk_acc"] + 0.2)
        self.assertEqual({r["found"] for r in results if r["M"] == 1}, {1})

    def test_the_speech_detector_finds_silence_in_noise(self) -> None:
        for row, d in ((r, self.sets["easy-noisy"]) for r in self.truth["easy-noisy"][::6]):
            import soundfile as sf

            x = sf.read(d / f"audio/{row['session_id']}.wav", dtype="float32", always_2d=True)[0].T
            T = 240
            got = eval_hard.speech_windows(x[0], T)
            truth = eval_hard.truth_labels(row, T) >= 0
            self.assertLess(float(got.mean()), 0.99)
            self.assertGreater(float((got & truth).sum() / truth.sum()), 0.7)

    def test_a_talker_heard_for_a_moment_is_not_counted(self) -> None:
        d = self.sets["easy-clean"]
        rows = []
        for r in self.truth["easy-clean"][::6]:
            segs = [{"speaker_id": f"S{t['speaker']}", "start_time": t["start_sec"], "end_time": t["end_sec"], "text": ""}
                    for t in r["turns"]]
            segs.append({"speaker_id": "ghost", "start_time": 59.0, "end_time": 59.1, "text": ""})
            rows.append({"set": d.name, "session_id": r["session_id"], "channel": 0, "backend": "x", "segments": segs})
        path = Path(self.tmp.name) / "ghost.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in rows))
        results = eval_hard.run_segments(d, path, partial=True)
        self.assertEqual(eval_hard.summarise(results)["all"]["count"], 1.0)
        self.assertEqual({r["M"] for r in results}, {1, 2, 3, 4})  # channel 2 was not run: mask 0010 is skipped
        self.assertFalse(any(r["case_id"].endswith("0010") for r in results))
        with self.assertRaises(SystemExit):
            eval_hard.run_segments(d, path)

    def test_perfect_segments_score_one(self) -> None:
        d = self.sets["easy-clean"]
        rows = []
        for r in self.truth["easy-clean"][::6]:
            words = {s: t.split() for s, t in r["final_transcripts_reference"].items()}
            used: dict[str, int] = {}
            segs = []
            for t in r["turns"]:
                first = used.get(t["speaker"], 0) == 0
                used[t["speaker"]] = 1
                segs.append({"speaker_id": f"S{t['speaker']}", "start_time": t["start_sec"], "end_time": t["end_sec"],
                             "text": " ".join(words[t["speaker"]]) if first else ""})
            for ch in (0, 2):
                rows.append({"set": d.name, "session_id": r["session_id"], "channel": ch, "backend": "x", "segments": segs})
        path = Path(self.tmp.name) / "segments.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in rows))
        summary = eval_hard.summarise(eval_hard.run_segments(d, path))["all"]
        self.assertEqual((summary["count"], summary["cpwer"]), (1.0, 0.0))
        self.assertGreater(summary["spk_acc"], 0.97)

    def test_an_empty_transcript_counts_every_word_as_missed(self) -> None:
        d = self.sets["easy-clean"]
        sessions = list(dict.fromkeys(r["session_id"] for r in self.truth["easy-clean"]))
        truth = {r["session_id"]: r for r in self.truth["easy-clean"]}

        def score(texts):  # noqa: ANN001, ANN202
            rows = [{"set": d.name, "session_id": s, "channel": ch, "backend": "x",
                     "segments": [{"speaker_id": "A", "start_time": 0.0, "end_time": 5.0, "text": t}] if t is not None else []}
                    for s, t in zip(sessions, texts) for ch in (0, 2)]
            path = Path(self.tmp.name) / "empty.jsonl"
            path.write_text("".join(json.dumps(x) + "\n" for x in rows))
            return eval_hard.run_segments(d, path)

        got = score(["hello", None, None, None, None])
        self.assertTrue(all("words" in r for r in got))
        missed = [r for r in got if not r["case_id"].startswith(sessions[0])]
        self.assertTrue(all(r["errors"] == r["words"] > 0 for r in missed), truth.keys())
        self.assertTrue(all("words" not in r for r in score(["", "", "", "", ""])))  # writes no text: no cpWER

    def test_masks_are_reported_apart(self) -> None:
        rows = [{"case_id": f"s__m{b}", "M": 1, "n_talkers": 2, "spk_acc": a, "found": 2} for b, a in (("1000", 1.0), ("0010", 0.5))]
        self.assertEqual({k: v["spk_acc"] for k, v in eval_hard.summarise(rows)["by_mask"].items()}, {"1000": 1.0, "0010": 0.5})

    def test_more_talkers_than_the_official_cap_are_scored(self) -> None:
        truth = np.repeat(np.arange(6), 10)
        self.assertEqual(eval_hard.speaker_accuracy(truth, truth[::-1].copy()), 1.0)
        self.assertAlmostEqual(eval_hard.speaker_accuracy(truth, np.minimum(truth, 1)), 20 / 60)


if __name__ == "__main__":
    unittest.main()
