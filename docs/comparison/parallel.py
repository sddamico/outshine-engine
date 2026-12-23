"""parallel.py <label> [seconds]: generation speed of one to four conversations at a time.

Four recorded turns of different sessions and lengths are answered over and over at temperature 1,
alone, in twos, in threes and all together, for `seconds` (40) each. Every combination of a number
gets the same time, and a reply counts with the share of its tokens that falls in it. Then the first
three go on while a prompt of 64K tokens arrives that nobody has read.
"""
import json, lzma, sys, threading, time, urllib.request

from client import DATA, URL, ask, input_tokens, model, save

label = sys.argv[1]
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 40
GROUPS = {1: [[0], [1], [2], [3]], 2: [[0, 1], [2, 3]], 3: [[0, 1, 2], [1, 2, 3]], 4: [[0, 1, 2, 3]]}
served = model()
turns = [json.loads(line) for line in lzma.open(DATA.parent / "turns.jsonl.xz", "rt")]
sessions = sorted({turn["task"] for turn in turns})


def pick(session, share):
    """The turn of a session so far into it."""
    own = [turn["body"] for turn in turns if turn["task"] == session]
    return own[int(share * (len(own) - 1))] | dict(model=served, temperature=1.0, top_p=0.95, top_k=64)


bodies = [pick(session, share) for session, share in zip(sessions, (0.9, 0.2, 0.6, 0.4))]


def answer(body, replies, until):
    while time.perf_counter() < until:
        start = time.perf_counter()
        usage, _ = ask(body)
        replies.append((start, time.perf_counter(), usage["output_tokens"]))


def run(group, length):
    """Tokens a second of each member during `length` seconds."""
    start = time.perf_counter()
    replies = [[] for _ in group]
    threads = [threading.Thread(target=answer, args=(bodies[i], r, start + length)) for i, r in zip(group, replies)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    share = lambda a, b, n: n * (min(b, start + length) - a) / (b - a)
    return [sum(share(*reply) for reply in r) / length for r in replies]


def first_token(body):
    request = urllib.request.Request(URL + "messages", json.dumps(body | dict(stream=True)).encode(), {"content-type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as reply:
        for line in reply:
            if line.startswith(b"data:") and json.loads(line[5:])["type"] in ("content_block_start", "message_delta"):
                return time.perf_counter() - start


contexts = [input_tokens(ask(body, max_tokens=1)[0]) for body in bodies]
rows = [dict(contexts=contexts)]
print(f"{label}: contexts {contexts}")
for n, groups in GROUPS.items():
    rates = [run(group, seconds / len(groups)) for group in groups]
    total = sum(map(sum, rates)) / len(groups)
    rows.append(dict(together=n, rates=rates, total=total))
    print(f"{n} at a time {total:6.1f} tok/s, {total / n:6.1f} each")

fresh = lambda mark: dict(model=served, max_tokens=8, temperature=0, thinking=dict(type="disabled"), messages=[
    dict(role="user", content=mark + "".join(f"{mark} line {i}: value {i * i % 9973}\n" for i in range(4700)))])
alone = first_token(fresh("a"))
rates = []
others = threading.Thread(target=lambda: rates.extend(run([0, 1, 2], 20)))
others.start()
time.sleep(3)
beside = first_token(fresh("b"))
others.join()
rows.append(dict(cold_alone=alone, cold_beside=beside, tokens=input_tokens(ask(fresh("b"))[0]), rates=rates))
print(f"cold prompt of {rows[-1]['tokens']} tokens: {alone:.2f} s alone, {beside:.2f} s beside three replies ({sum(rates):.0f} tok/s over 20 s)")
save("parallel", label, rows)
