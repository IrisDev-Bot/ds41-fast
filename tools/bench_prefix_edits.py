#!/usr/bin/env python3
"""Measure concurrent suffix edits on an isolated 4+ slot server with long context."""
import concurrent.futures as futures
import hashlib
import math
import statistics
import threading
import argparse
import http.client
import json
import time


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True,
                        help="port of an isolated ds41-serve on 127.0.0.1")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    return args


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def metrics(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        check(response.status == 200, "cannot read engine counters")
        values = {}
        for line in response.read().decode().splitlines():
            if line.startswith("ds41_") and "{" not in line:
                name, value, *_ = line.split()
                if value.isdecimal():
                    values[name[5:]] = int(value)
        check(values["active_slots"] == values["queue_depth"] == 0, "engine busy")
        check(values["numerical_faults_total"] == 0, "numerical fault")
        return values
    finally:
        conn.close()


def stream(args, messages, limit):
    body = dict(model=args.model, messages=messages, temperature=0, max_tokens=limit,
                enable_thinking=False, reasoning_effort="none", stream=True,
                stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False, "thinking": False})
    payload = json.dumps(body)
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)
    marks, text, usage = [], [], {}
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        check(response.status == 200, f"HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            check("error" not in event, "stream error")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                check(not (delta.get("reasoning_content") or delta.get("reasoning")), "thinking on")
                if delta.get("content"):
                    marks.append(time.monotonic())
                    text.append(delta["content"])
                check(not delta.get("tool_calls"), "unexpected tool calls")
        else:
            raise RuntimeError("stream ended without [DONE]")
    finally:
        conn.close()
    check(usage.get("completion_tokens") and marks, "incomplete stream")
    return dict(start=start, end=time.monotonic(), marks=marks, text="".join(text),
                tokens=usage["completion_tokens"],
                prompt=usage["prompt_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"])


def fixture(group, lane, turn):
    key = 8100 + group * 4 + lane
    prefix = f"Background index {key}. For reference only.\n"
    prefix += "".join(f"Task {i}: inspect module {i%237}, verify its expected value {i*31%997}.\n"
                      for i in range(3200 + lane * 4))
    prefix += "\nEnd of index. Follow only the instruction below.\n"
    number = str(517 + group * 40 + turn * 5 + lane)
    tail = " Other records are intentionally blank." * (0, 32, 200, 375)[lane]
    return prefix + f"The assigned lot number is {number}." + tail + " Respond with just the assigned lot number.", number


def batch(args, group, turn):
    questions = [fixture(group, i, turn) for i in range(4)]
    before = metrics(args.port)
    check(before["slots_total"] >= 4, "insufficient slots")
    gate = threading.Barrier(4, timeout=15)

    def one(pair):
        prompt, label = pair
        gate.wait()
        row = stream(args, [dict(role="user", content=prompt)], 24)
        check(row["text"].strip().rstrip(".") == label, "wrong answer")
        check(50000 <= row["prompt"] <= 60000, "unexpected prompt length")
        check(0 <= row["cached"] <= row["prompt"], "invalid cache count")
        if turn == 0:
            check(row["cached"] == 0, "seed already cached, restart the isolated server")
        return row

    with futures.ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, questions))
    after = metrics(args.port)
    check(after["emitted_tokens_total"] - before["emitted_tokens_total"] ==
          sum(r["tokens"] for r in rows), "unexpected work during trial")
    return rows


def summarize(rows):
    times = sorted(r["marks"][0] - r["start"] for r in rows)
    return dict(n=len(times), median_s=round(statistics.median(times), 4),
                p95_s=round(times[math.ceil(0.95 * len(times)) - 1], 4),
                cached_tokens=sum(r["cached"] for r in rows),
                prompt_tokens=sum(r["prompt"] for r in rows))


def main(args):
    phases = {"seed": [], "edit": [], "revisit": []}
    digest = hashlib.sha256()
    for group, turns in [(0, (0, 1, 2)), (1, (0, 1, 2)), (2, (0, 1, 2)), (0, (3,))]:
        for turn in turns:
            rows = batch(args, group, turn)
            phases[("seed", "edit", "edit", "revisit")[turn]].extend(rows)
            for r in rows:
                digest.update(hashlib.sha256(r["text"].encode()).digest())
    return dict(digest=digest.hexdigest(), **{p: summarize(rows) for p, rows in phases.items()})


if __name__ == "__main__":
    print(json.dumps(main(options())))
