"""Small offline checks for split integrity, target labels and paired metrics. No weights needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np
import torch

from scripts.build_expanded_qa import audit_cases, qa_for_training
from scripts.compare_video_lora import parse_task_prediction, score_question, summarize
from scripts.report_video_lora import contrasts, pack, score_items, verify
from scripts.segment_bigthree import detect, windows
from scripts.smoke_lora_step import read_frames
from scripts.train_expanded_lora import cached_frames


def sample(path, video_id="a", subject="p1", recording="rec1"):
    return dict(video_id=video_id, video=str(path), subject=subject, recording=recording,
                source_video=recording + ".mp4", repetitions=[[0., .5], [.5, 1.]],
                label_type="annotated", dataset="synthetic", duration=1.)


def write_test_video(path, seed):
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 30., (160, 90))
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    for i in range(45):
        writer.write(np.full((90, 160, 3), ((seed+i) % 255, 30, 20), dtype=np.uint8))
    writer.release()


class TestExpandedQA(unittest.TestCase):
    def test_audit_guards(self):
        with TemporaryDirectory() as directory:
            a, b = [Path(directory) / f"{k}.mp4" for k in ("a","b")]
            write_test_video(a, 20)
            write_test_video(b, 100)
            for path, person, recording in ((a,"p2","rec2"), (b,"p1","rec2"), (b,"p2","rec1")):
                with self.assertRaisesRegex(ValueError, "leakage"):
                    audit_cases({"train": [sample(a)], "test": [sample(path, "b", person, recording)]})
            audit_cases({"train": [sample(a)], "test": [sample(b, "b", "p2", "rec2")]})
            left, right = sample(a), sample(b, "b")
            left["source_frame_range"], right["source_frame_range"] = [0, 45], [44, 89]
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                audit_cases({"train": [left, right]})

    def test_question_targets(self):
        entry = sample("dummy.mp4")
        entry["duration"] = 31/30
        entry["repetitions"][-1][-1] = entry["duration"]
        rows = qa_for_training(entry)
        self.assertEqual([r["target_rep"] for r in rows], [None, 1, 2, 3])
        labels = [json.loads(r["messages"][-1]["content"][0]["text"]) for r in rows]
        self.assertEqual(labels, [{"count": 2}, {"interval": [0., .5]}, {"interval": [.5, 1.03]}, {"interval": None}])

    def test_frame_equivalence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "test.mp4"
            write_test_video(src, 40)
            expected, meta = read_frames(src, 32)
            for _ in range(2):
                frames, info = cached_frames(src, 32, root)
                self.assertEqual(info, meta)
                np.testing.assert_array_equal(frames, expected)

    def test_loss_alignment(self):
        torch.manual_seed(42)
        scores, labels = torch.randn(1, 32, 20), torch.randint(0, 20, (1, 32))
        labels[:, :21] = -100
        cross_entropy = torch.nn.functional.cross_entropy
        full = cross_entropy(scores[0, :-1], labels[0, 1:])
        sliced = cross_entropy(scores[0, -12:-1], labels[0, -11:])
        torch.testing.assert_close(full, sliced)

    def test_windows_and_rejection(self):
        spans = [[i*40, i*40+34] for i in range(12)] + [[600,650],[680,710]]
        groups = windows({"person_id": 4}, spans)
        self.assertLessEqual(len(groups), 4)
        self.assertTrue(all(2 <= len(g) <= 4 for g in groups))
        flat = [tuple(r) for g in groups for r in g]
        self.assertEqual(len(flat), len(set(flat)))
        signals = {"y": np.full(100, 40.), "conf": np.ones(100)}
        self.assertEqual(detect(signals, 2)["reason"], "low_motion")
        signals["y"] = 75 - 35*np.cos(np.arange(100)*np.pi/10)
        self.assertEqual(detect(signals, 2)["reason"], "count_disagreement")

    def test_strict_scoring(self):
        examples = [
            ("count", {"count": 3}, '{"count":3}'),
            ("count", {"count": 3}, '{"count":true}'),
            ("locate", {"interval": None}, '{"interval":null}'),
            ("locate", {"interval": [1,2]}, '{"interval":[1,2]}'),
            ("locate", {"interval": [1,2]}, '{"interval":null}'),
            ("locate", {"interval": [1,2]}, '{"interval":[1,33]}'),
            ("locate", {"interval": None}, 'null'),
        ]
        rows = []
        for task, expected, text in examples:
            pred, _ = parse_task_prediction(text, task, 10)
            rows.append(dict(task=task, inference_ms=1, prediction=pred, **score_question(task, expected, pred)))
        s = summarize(rows)
        self.assertEqual(s["n_valid"], 4)
        self.assertEqual(s["count_accuracy"], .5)
        self.assertEqual(s["null_accuracy"], .5)
        self.assertEqual(s["false_null"], 1)
        self.assertEqual(s["interval_hit_rate"], 1/3)
        self.assertEqual(s["mean_tiou"], 1/3)
        self.assertIsNone(summarize(rows[:2])["balanced_score"])

    def test_paired_export(self):
        responses = [
            dict(dataset="rehab", video_id="x", subject="p", recording="x", task="locate",
                 target_rep=3, question_id="x:rep-3", sampled_frame_indices=list(range(32)),
                 frames_sha256="a", prompt_sha256="b", duration_sec=5., expected={"interval": [3, 4]},
                 method=method, raw_text=text, inference_ms=1)
            for method, text in [("base", "[3,4]"), ("old", '{"interval":null}'), ("new", '{"interval":[3,4]}')]
        ]
        rescored = score_items(pack(responses))
        self.assertEqual(contrasts(rescored)["interval"]["fixed"], ["x:rep-3"])
        self.assertFalse(rescored[0]["valid"])
        with self.assertRaisesRegex(ValueError, "missing"):
            score_items(pack(responses[:2]))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            pack(responses + [responses[0]])
        responses[1]["frames_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Mismatch"):
            pack(responses)

    def test_published_results_and_control(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "qlora_v3_results.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        scores = verify(data)
        self.assertEqual(scores["primary"]["new"]["n_questions"], 63)
        self.assertEqual(data["static"]["metrics"]["primary"]["new"]["n_questions"], 63)
        control = data["static"]["questions"][0]
        normal = next(q for q in data["questions"] if q["question_id"] == control["question_id"])
        control["frames_sha256"] = normal["frames_sha256"]
        with self.assertRaisesRegex(ValueError, "Unpaired static control"):
            verify(data)
        data["adapter_hashes"]["new"] = "different"
        with self.assertRaisesRegex(ValueError, "validation selection"):
            verify(data)


if __name__ == "__main__":
    unittest.main()
