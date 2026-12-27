"""Offline checks for tests/claude_harbor.py and tests/harbor_compare.py: no Docker, no model."""

import argparse
import json
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest
from typing import Any, override
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import claude_harbor
import harbor_compare

type Json = dict[str, Any]


class RunnerTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name)
        self.task = self.root / "tasks/one"
        self.task.mkdir(parents=True)
        (self.task / "task.toml").touch()
        self.solved = 0
        self.failure: Exception | None = None

    def solve(self, out: pathlib.Path, _spec: Json) -> Json:
        self.solved += 1
        if self.failure:
            raise self.failure
        (out / "model.patch").touch()
        return {"stop": "completed"}

    def run_once(self, grade: Json | Exception) -> Json:
        args = argparse.Namespace(output=self.root / "out", jobs=1, graders=1, reserve_gb=0)
        attempt = claude_harbor.Attempt(self.task, "1", self.solve)
        with mock.patch.object(claude_harbor, "grade", side_effect=[grade]):
            [result] = claude_harbor.Runner(args).run([attempt])
        saved = json.loads((self.root / "out/one/1/result.json").read_text())
        self.assertEqual(result, saved)
        return result

    def test_a_grade_is_final(self) -> None:
        self.assertEqual(self.run_once({"reward": 0})["reward"], 0)
        self.assertEqual(self.run_once({"reward": 1})["reward"], 0)
        self.assertEqual(self.solved, 1)

    def test_an_attempt_the_server_broke_is_repeated(self) -> None:
        self.failure = RuntimeError("API Error: 500")
        self.assertNotIn("reward", self.run_once({"reward": 0}))
        self.failure = None
        result = self.run_once({"reward": 1})
        self.assertEqual((result["reward"], result["errors"]), (1, ["API Error: 500"]))
        self.assertNotIn("error", result)

    def test_a_broken_grader_does_not_cost_the_patch(self) -> None:
        self.assertIn("error", self.run_once(subprocess.TimeoutExpired("test.sh", 1)))
        self.assertEqual(self.run_once({"reward": 1})["reward"], 1)
        self.assertEqual(self.solved, 1)


class SessionTest(unittest.TestCase):
    def follow(self, *events: Json, limit: int = 100) -> Json:
        lines = "\n".join(json.dumps(event) for event in events)
        with (
            tempfile.TemporaryDirectory() as directory,
            subprocess.Popen(["echo", lines], stdout=subprocess.PIPE, text=True) as client,
        ):
            return claude_harbor.follow(client, pathlib.Path(directory) / "events", limit)

    @staticmethod
    def reply(tokens: int) -> Json:
        delta = {"type": "message_delta", "usage": {"output_tokens": tokens}}
        return {"type": "stream_event", "event": delta}

    def test_tokens_of_all_replies_count_towards_the_limit(self) -> None:
        prompt = {"type": "assistant", "message": {"usage": {"input_tokens": 9}}}
        end = {"type": "result", "terminal_reason": "completed"}
        session = self.follow(prompt, self.reply(60), self.reply(40), end)
        self.assertEqual((session["stop"], session["first_prompt"]), ("completed", 9))
        session = self.follow(prompt, self.reply(60), self.reply(41), self.reply(1), end)
        self.assertEqual((session["stop"], session["output_tokens"]), ("max_output_tokens", 101))

    def test_replies_that_broke_off_are_counted(self) -> None:
        prompt = {"type": "assistant", "message": {"usage": {"input_tokens": 9}}}
        start = {"type": "stream_event", "event": {"type": "message_start"}}
        refused = {"type": "system", "subtype": "api_retry"}
        end = {"type": "result", "terminal_reason": "completed"}
        session = self.follow(refused, start, start, prompt, self.reply(1), end)
        self.assertEqual((session["requests"], session["retries"]), (1, 2))
        session = self.follow(start, refused, start, prompt, self.reply(1), end)
        self.assertEqual((session["requests"], session["retries"]), (1, 1))

    def test_a_failed_server_is_no_result(self) -> None:
        # Claude Code calls this a success, with the error as its answer.
        event = {"type": "result", "subtype": "success", "terminal_reason": "api_error"}
        with self.assertRaisesRegex(RuntimeError, "500"):
            self.follow({**event, "result": "API Error: 500"})


class CompareTest(unittest.TestCase):
    def test_interval_covers_the_difference_of_equal_engines(self) -> None:
        rng = random.Random(5)
        covered = 0
        with mock.patch.object(harbor_compare, "RESAMPLES", 400):
            for _ in range(200):
                rates = [rng.random() for _ in range(100)]
                low, high = harbor_compare.interval(
                    [float((rng.random() < p) - (rng.random() < p)) for p in rates]
                )
                covered += low <= 0 <= high
        self.assertGreater(covered, 180)
        self.assertLess(covered, 200)

    def test_attempts_without_a_grade_are_left_out_or_unsolved(self) -> None:
        results = [{"task": "a", "reward": 1}, {"task": "a", "error": "timeout"}]
        self.assertEqual(harbor_compare.by_task(results, failed=False), {"a": [1]})
        self.assertEqual(harbor_compare.by_task(results, failed=True), {"a": [1, 0]})


if __name__ == "__main__":
    unittest.main()
