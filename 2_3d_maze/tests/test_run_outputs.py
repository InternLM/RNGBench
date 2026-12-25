"""Exercise the maze CLI with local, scripted model responses."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run


class RunOutputsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)

    def play(self, label, rollouts=1):
        client = Mock(label=label, model="served", extra_params={}, extra_body={})
        client.chat.return_value = {"content": "Action: turn_left"}
        args = [
            "run.py", "--model", label, "--output-dir", str(self.output),
            "--max-steps", "1", "--obs-mode", "text-symbolic",
            "--rollouts", str(rollouts),
        ]
        with patch.object(sys, "argv", args), patch.object(run, "make_client", return_value=client):
            run.main()
        return client.chat.call_count

    def test_two_presets_share_a_model_without_overwriting_each_other(self):
        for label in ("low", "high"):
            self.assertEqual(self.play(label), 1)
        for label in ("low", "high"):
            stem = f"{label}__11x11__v4__seed0"
            path = self.output / f"{stem}.json"
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["model"], "served")
            self.assertTrue((self.output / "logs" / f"{stem}.log").exists())
            self.assertEqual(self.play(label), 0)

    def test_rollouts_have_separate_checkpoints_and_skip_completed_results(self):
        paths = []
        original = run.MazeRunner3D._save_checkpoint

        def record(runner, *args):
            original(runner, *args)
            paths.append(runner._checkpoint_path())

        with patch.object(run.MazeRunner3D, "_save_checkpoint", record):
            self.assertEqual(self.play("served", 2), 2)
            self.assertEqual(self.play("served", 2), 0)
        self.assertEqual(len(set(paths)), 2)

    def test_provider_name_stays_in_one_filename(self):
        self.assertEqual(self.play("provider/model:small"), 1)
        self.assertEqual(len(list(self.output.glob("*.json"))), 1)
        self.assertEqual(self.play("provider/model:small"), 0)
