"""Offline checks for tests/benchmark.py against a stub server that speaks the engine's SSE and log formats.

The stub stands in for the engine only to test the harness's timing, log joining and verdict rules;
it says nothing about engine behavior.
"""
import contextlib
import copy
import http.server
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import benchmark  # noqa: E402

TEMPLATE_TOKENS = 10
PREFILL_SECONDS_PER_TOKEN = 0.0005
DELTA_SECONDS = 0.01


class StubEngine(http.server.BaseHTTPRequestHandler):
    log_path = None
    previous = []
    private_tokens = 3

    def log_message(self, *_):
        pass

    def tokens(self, body):
        return ["<t>"] * TEMPLATE_TOKENS + body["messages"][0]["content"].split()

    def do_GET(self):
        self.reply({"status": "ok"})

    def reply(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        ids = self.tokens(body)
        if self.path.endswith("count_tokens"):
            return self.reply({"input_tokens": len(ids)})
        started = time.monotonic()
        reuse = 0
        for a, b in zip(StubEngine.previous, ids):
            if a != b:
                break
            reuse += 1
        StubEngine.previous = ids
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()

        def send(event):
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()

        send({"type": "message_start", "message": {"usage": {"input_tokens": len(ids), "output_tokens": 0}}})
        time.sleep((len(ids) - reuse) * PREFILL_SECONDS_PER_TOKEN)
        prefill = time.monotonic() - started
        time.sleep(self.private_tokens * DELTA_SECONDS)
        words = body["messages"][0]["content"].split()[:body["max_tokens"] - self.private_tokens]
        send({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        for word in words:
            send({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": word + " "}})
            time.sleep(DELTA_SECONDS)
        send({"type": "content_block_stop", "index": 0})
        send({"type": "message_delta", "delta": {"stop_reason": "max_tokens"},
              "usage": {"output_tokens": body["max_tokens"]}})
        send({"type": "message_stop"})
        seconds = time.monotonic() - started
        decode = body["max_tokens"] / (seconds - prefill)
        with open(self.log_path, "a") as log:
            log.write(f"\x1b[2m2026-12-19T00:00:00Z\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2moutshine_engine::server\x1b[0m"
                      f"\x1b[2m:\x1b[0m request completed \x1b[3minput_tokens\x1b[0m\x1b[2m=\x1b[0m{len(ids)} "
                      f"\x1b[3moutput_tokens\x1b[0m\x1b[2m=\x1b[0m{body['max_tokens']} "
                      f"\x1b[3mprefill_seconds\x1b[0m\x1b[2m=\x1b[0m{prefill} "
                      f"\x1b[3mreused_prompt_tokens\x1b[0m\x1b[2m=\x1b[0m{reuse} "
                      f"\x1b[3mdecode_tokens_per_second\x1b[0m\x1b[2m=\x1b[0m{decode} "
                      f"\x1b[3mseconds\x1b[0m\x1b[2m=\x1b[0m{seconds}\n")


@contextlib.contextmanager
def stub_server(log_path):
    StubEngine.log_path = log_path
    StubEngine.previous = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StubEngine)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


class HarnessAgainstStub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        root = pathlib.Path(cls.dir.name)
        log = root / "server.log"
        log.write_text("startup noise\n")
        quiet = open(root / "output.txt", "w")
        with stub_server(log) as base, quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            code = benchmark.main(["run", "--base", base, "--label", "stub", "--server-log", str(log),
                                   "--out", str(root / "stub.json"), "--lengths", "60,200",
                                   "--warm-tokens", "150", "--trials", "2", "--max-tokens", "12"])
        cls.code = code
        cls.result = json.loads((root / "stub.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def records(self, scenario, role=None):
        return [r for r in self.result["requests"] if r["scenario"] == scenario and r.get("role") == role]

    def test_cold_prompts_hit_their_length_targets_and_stay_unique(self):
        cold = self.records("cold")
        self.assertEqual(len(cold), 4)
        for record in cold:
            self.assertLessEqual(abs(record["input_tokens"] - record["target_tokens"]), 4)
        self.assertEqual(len({r["prompt_sha256"] for r in cold}), 4)
        # Only the shared template header may be reused before a cold prompt.
        self.assertTrue(all(r["reused_prompt_tokens"] <= TEMPLATE_TOKENS + 3 for r in cold))

    def test_warm_request_reuses_the_primed_prefix(self):
        for warm in self.records("warm", "warm"):
            self.assertGreater(warm["reused_prompt_tokens"], 0.8 * warm["target_tokens"])
            self.assertLess(warm["prefill_tokens"], 30)
        self.assertNotIn("warm", " ".join(self.result["warnings"]))

    def test_timings_separate_prefill_private_decode_and_public_deltas(self):
        record = self.records("cold")[1]
        expected_prefill = record["prefill_tokens"] * PREFILL_SECONDS_PER_TOKEN
        self.assertAlmostEqual(record["prefill_s"], expected_prefill, delta=0.02)
        # Public TTFT also waits for the private tokens the server never streams.
        self.assertGreater(record["ttft_public_s"], expected_prefill + StubEngine.private_tokens * DELTA_SECONDS)
        self.assertAlmostEqual(record["public_intertoken_median_s"], DELTA_SECONDS, delta=0.008)
        self.assertEqual(record["private_tokens_estimate"], StubEngine.private_tokens)
        self.assertEqual(record["output_tokens"], 12)

    def test_run_summary_and_report(self):
        self.assertEqual(self.code, 0)
        self.assertEqual(set(self.result["summary"]), {"cold:60", "cold:200", "warm:150"})
        self.assertEqual(self.result["summary"]["warm:150"]["trials"], 2)
        report = benchmark.report(self.result)
        self.assertIn("| cold:200 | 2 |", report)
        self.assertNotIn(self.records("cold")[0]["public_text"], report)

    def test_identical_runs_are_no_gain(self):
        outcome = benchmark.compare(self.result, copy.deepcopy(self.result), 0.03, set(benchmark.METRICS))
        self.assertEqual(outcome["verdict"], "NO-GAIN", outcome)

    def test_changed_greedy_output_is_rejected_even_if_faster(self):
        candidate = scaled(self.result, "decode_tokens_per_second", 1.5)
        candidate["requests"][2]["public_sha256"] = "0" * 64
        outcome = benchmark.compare(self.result, candidate, 0.03, set(benchmark.METRICS))
        self.assertEqual(outcome["verdict"], "REJECT")
        self.assertIn("greedy output changed", " ".join(outcome["reasons"]))

    def test_gain_beyond_noise_is_accepted(self):
        candidate = scaled(self.result, "decode_tokens_per_second", 1.5)
        outcome = benchmark.compare(self.result, candidate, 0.03, {"decode_tokens_per_second"})
        self.assertEqual(outcome["verdict"], "ACCEPT", outcome)

    def test_regression_in_any_metric_rejects_a_gain_elsewhere(self):
        candidate = scaled(scaled(self.result, "decode_tokens_per_second", 1.5), "ttft_public_s", 1.5)
        outcome = benchmark.compare(self.result, candidate, 0.03, set(benchmark.METRICS))
        self.assertEqual(outcome["verdict"], "REJECT")
        self.assertIn("ttft_public_s regressed", " ".join(outcome["reasons"]))

    def test_change_inside_the_noise_band_is_not_a_gain(self):
        baseline = copy.deepcopy(self.result)
        for entry in baseline["summary"].values():
            if "decode_tokens_per_second" in entry:
                median = entry["decode_tokens_per_second"]["median"]
                entry["decode_tokens_per_second"].update(min=median * 0.8, max=median * 1.2)
        candidate = scaled(baseline, "decode_tokens_per_second", 1.2)
        outcome = benchmark.compare(baseline, candidate, 0.03, {"decode_tokens_per_second"})
        self.assertEqual(outcome["verdict"], "NO-GAIN", outcome)

    def test_different_options_are_not_comparable(self):
        candidate = copy.deepcopy(self.result)
        candidate["config"]["max_tokens"] = 64
        outcome = benchmark.compare(self.result, candidate, 0.03, set(benchmark.METRICS))
        self.assertEqual(outcome["verdict"], "REJECT")


def scaled(result, metric, factor):
    result = copy.deepcopy(result)
    for entry in result["summary"].values():
        if metric in entry:
            for key in ("median", "min", "max"):
                entry[metric][key] *= factor
    return result


class LogParsing(unittest.TestCase):
    def test_plain_and_ansi_lines_parse_to_numbers(self):
        plain = ("2026-12-19T00:00:00Z  INFO outshine_engine::server: request completed input_tokens=662 "
                 "output_tokens=40 prefill_seconds=27.5 reused_prompt_tokens=0 "
                 "decode_tokens_per_second=1.53e1 seconds=30.1")
        fields = benchmark.parse_log_line(plain)
        self.assertEqual(fields["input_tokens"], 662)
        self.assertEqual(fields["decode_tokens_per_second"], 15.3)
        self.assertIsNone(benchmark.parse_log_line("2026  INFO outshine_engine::model: prefill tokens=32 total=64"))


if __name__ == "__main__":
    unittest.main()
