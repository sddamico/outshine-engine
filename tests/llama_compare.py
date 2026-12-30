"""Replay the same fixed decode workload on llama-server or Glimmer."""

import argparse
import json
import os
import pathlib
import random
import re
import signal
import statistics
import subprocess
import time
import urllib.request
from typing import Any

from glimmer_prompt import ROOT, prompt_ids


def counting_answer() -> list[str]:
    words = (
        "one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen"
    ).split()
    for tens in "twenty thirty forty fifty sixty seventy eighty ninety".split():
        words.append(tens)
        words.extend(f"{tens}-{unit}" for unit in words[:9])
    return [*words, "one hundred"]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--engine", action="store_true", help="benchmark target/outshine-engine")
parser.add_argument("--draft", action="store_true", help="enable DFlash2")
parser.add_argument(
    "--complete", action="store_true", help="time full HTTP responses including prefill"
)
parser.add_argument("--records", action="store_true", help="time complete CSV to JSON conversions")
parser.add_argument(
    "--long", action="store_true", help="measure decode at 2048, 4096 and 8064 input tokens"
)
options = parser.parse_args()
if options.long and (options.complete or options.records):
    parser.error("--long measures 64-token decode only")
lengths = [2048, 4096, 8064] if options.long else [152, 536]
padding = (
    [0] * 4 if options.records else [0] + [length - 152 for length in lengths for _ in range(3)]
)
records: list[list[str | int]] = []
conversion = ""
if options.records:
    options.complete = True
    rng = random.Random(5090)
    records = [[f"SKU-{v:05}", rng.randrange(1, 100)] for v in rng.sample(range(100000), 64)]
    csv = "\n".join(f"{sku},{qty}" for sku, qty in records)
    conversion = (
        "Convert this CSV into a JSON array of [sku, quantity] pairs. "
        "Preserve order. Use integer quantities. Output only the JSON.\nsku,quantity\n" + csv
    )
budget = 2048 if options.records else 1024 if options.complete else 64
gguf = ROOT.with_name(ROOT.name + "-GGUF")
env = os.environ.copy()
env.pop("OUTSHINE_DFLASH_DIR", None)
if options.engine:
    args = ["target/outshine-engine", "serve", ROOT, "8012", "8192"]
    if options.draft:
        env["OUTSHINE_DFLASH_DIR"] = str(ROOT) + "-assistant"
else:
    args = [
        "llama-server",
        "-m",
        str(next(gguf.glob("Muse-*.gguf"))),
        "-ngl",
        "all",
        "-fa",
        "on",
        "-c",
        "8192",
        "-np",
        "1",
        "--port",
        "8012",
    ]
    if options.draft:
        args += [
            "--spec-type",
            "draft-dflash2",
            "-md",
            str(next((gguf / "dflash").glob("*.gguf"))),
            "--spec-draft-n-max",
            "15",
            "--spec-draft-ngl",
            "all",
        ]
url = "http://127.0.0.1:8012"
name = ("engine" if options.engine else "llama") + ("-draft" if options.draft else "")
if options.long:
    name += "-long"
log = pathlib.Path("artifacts") / (
    name + ("-records" if options.records else "-complete" if options.complete else "") + ".log"
)
log.parent.mkdir(exist_ok=True)
rates: list[float] = []
ids: list[int] = []
with log.open("w") as out:
    server = subprocess.Popen(args, stdout=out, stderr=out, env=env)
    try:
        for _ in range(240):
            if server.poll() is not None:
                raise RuntimeError(log.read_text()[-1200:])
            try:
                urllib.request.urlopen(url + "/health").close()
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError
        for n in padding:
            text = (
                conversion
                if options.records
                else "apple " * n + "Count from 1 to 100 in English words."
            )
            ids = prompt_ids([{"role": "user", "content": text}])
            if not options.records:
                assert len(ids) == 152 + n, len(ids)
            body: dict[str, Any] = {
                "prompt": ids,
                "temperature": 0,
                "n_predict": budget,
                "cache_prompt": not options.complete,
            }
            endpoint = "/completion"
            if options.engine:
                endpoint = "/v1/messages"
                body = {
                    "model": "muse-glimmer-1.5-30b",
                    "temperature": 0,
                    "max_tokens": budget,
                    "output_config": {"effort": "low"},
                    "messages": [{"role": "user", "content": text}],
                }
            request = urllib.request.Request(
                url + endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"}
            )
            start = time.monotonic()
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.load(response)
            if options.complete:
                rates.append(time.monotonic() - start)
                if options.engine:
                    assert result["stop_reason"] == "end_turn"
                    answer = "".join(
                        block["text"] for block in result["content"] if block["type"] == "text"
                    )
                else:
                    answer = result["content"].rsplit("<|message|>", 1)[-1]
                if options.records:
                    data = answer.strip().removeprefix("```json").removesuffix("```")
                    pairs = json.loads(data)
                    assert pairs == records, "incorrect SKU, quantity or row order"
                    assert all(type(qty) is int for _, qty in pairs), "non-integer quantity"
                    continue
                assert answer.strip().lower().splitlines() == counting_answer(), "unexpected count"
                continue
            if options.engine:
                usage = result["usage"]
                assert usage["input_tokens"] + usage["cache_read_input_tokens"] == len(ids)
                assert usage["output_tokens"] == 64
            else:
                assert result["timings"]["predicted_n"] == 64
                rates.append(result["timings"]["predicted_per_second"])
    finally:
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
            server.wait(timeout=30)
if options.engine and not options.complete:
    # The first token comes from prefill. Glimmer includes it in the logged numerator.
    rates = [
        float(rate) * 63 / 64
        for rate in re.findall(
            r"output_tokens=64 .*?decode_tokens_per_second=([0-9.]+)", log.read_text()
        )
    ]
if options.records:
    assert len(rates) == 4
    print(name, len(ids), "records", round(statistics.median(rates[1:]), 3), "s", rates)
    raise SystemExit
assert len(rates) == len(padding), rates
for i, length in enumerate(lengths):
    samples = rates[1 + 3 * i : 4 + 3 * i]
    print(
        name,
        length,
        round(statistics.median(samples), 3),
        "s" if options.complete else "tok/s",
        samples,
    )
