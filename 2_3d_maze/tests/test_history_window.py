"""Exercise the chat requests made by the maze runner without a model."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import MazeRunner3D


class HistoryWindowTest(unittest.TestCase):
    def test_pending_observation_does_not_split_a_completed_turn(self):
        for window in (0, 1, 2, 5):
            with self.subTest(window=window):
                client = Mock(model="test", extra_params={}, extra_body={})
                requests = []

                def chat(messages):
                    requests.append(list(messages))
                    return {"content": "Action: turn_left"}

                client.chat.side_effect = chat
                runner = MazeRunner3D(client, history_window=window)
                system = runner.messages[0]
                for step in range(4):
                    runner.messages.append({"role": "user", "content": f"view {step}"})
                    before = list(runner.messages)
                    runner._choose_action()
                    start = max(0, step - window) if window else 0
                    expected = [system] + before[1 + 2 * start:]
                    self.assertEqual(requests[-1], expected)
                    self.assertEqual(runner.messages[:-1], before)
