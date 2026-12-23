"""Check which matching-pairs actions may reach the board."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.parsing import parse_coord


class MatchingActionTest(unittest.TestCase):
    def test_truncated_reasoning_does_not_supply_a_coordinate(self):
        for prefix in ("<think>", "<THINK>", "<reasoning>"):
            with self.subTest(prefix=prefix):
                self.assertIsNone(parse_coord(prefix + "maybe\nAction: aB", 4, 4))

    def test_last_visible_action_still_wins(self):
        text = "<think>Action: aA</think>\nAction: bB\n**Action:** cD"
        self.assertEqual(parse_coord(text, 4, 4), (2, 3))
        self.assertEqual(parse_coord(text + "\n<think>Action: aB", 4, 4), (2, 3))
