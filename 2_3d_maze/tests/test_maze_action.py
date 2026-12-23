"""Maze actions must not come from unfinished reasoning."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from game import parse_action


class MazeActionTest(unittest.TestCase):
    def test_truncated_reasoning_cannot_trigger_a_move(self):
        for space in ("v4", "v5"):
            for prefix in ("<think>", "<REASONING>"):
                with self.subTest(space=space, prefix=prefix):
                    self.assertIsNone(parse_action(prefix + "try\nAction: turn_right", space))

    def test_closed_blocks_leave_the_visible_action(self):
        text = "<think>forward</think><reasoning>turn_left</reasoning>\nAction: turn_right"
        self.assertEqual(parse_action(text), "turn_right")
        self.assertEqual(parse_action(text + "\n<think>forward"), "turn_right")
