#!/usr/bin/env python3
"""Checks thinking_token_budget on a running server: python3 tests/live_think_budget.py http://127.0.0.1:8199 [chats at once]

The thinking up to the budget must be the same text as without one, alone and with several chats at once, at temperature 0 and 1.
Temperature 1 needs the default DS41_SPEC_VERIFY_MODE=gumbel.
Then a tool call behind the budget, and the speed of one chat with a budget it does not reach. Run it on an idle server.
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8199"
CHATS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
PROMPTS = [
    "How many ways are there to pay 73 cents with coins of 1, 5, 10 and 25 cents? Check your count.",
    "Write a short story about a lighthouse keeper who finds a letter. Plan it carefully first.",
    "Prove that there are infinitely many primes of the form 4k+3.",
    "Implement an LRU cache with expiry times in Python. Think about every edge case first.",
    "Think in emojis and rare Chinese characters only, at least 300 of them, then name the ten best. Do not explain anything.",
]
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}}, "required": ["path", "text"]}}}]
failed = 0


def check(ok, what):
    global failed
    failed += not ok
    print(("ok    " if ok else "FAIL  ") + what, flush=True)


def chat(prompt, max_tokens, budget=None, temperature=0, **more):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temperature,
            "seed": 7, "reasoning_effort": "high", **more}
    if budget is not None:
        body["thinking_token_budget"] = budget
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=900)


def ask(*args, **kw):
    answer = json.load(chat(*args, **kw))
    choice, usage = answer["choices"][0], answer["usage"]
    return choice["message"], choice, usage["completion_tokens_details"]["reasoning_tokens"]


def same_until_budget(job):
    prompt, temperature, budget = job
    free, _, used = ask(prompt, 700, temperature=temperature)
    cut, choice, n = ask(prompt, 700, budget, temperature)
    name = f"budget {budget}, temperature {temperature}: {prompt[:30]}..."
    if used <= budget:  # the model ended the thinking itself
        return cut == free and choice.get("thinking_budget_reached") is False, name + " (not reached)"
    text = cut.get("reasoning_content") or ""
    prefix = (free.get("reasoning_content") or "").startswith(text) and bool(text) == (budget > 0)
    # `</think>` counts, too, and up to three tokens finish a character.
    return prefix and budget < n <= budget + 4 and choice.get("thinking_budget_reached") is True and bool(cut["content"]), name


def rate(budget):
    first, last, tokens = None, None, 0
    with chat(PROMPTS[1], 600, budget, 1, stream=True, stream_options={"include_usage": True}) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
            elif any(event["choices"][0]["delta"].get(k) for k in ("content", "reasoning_content")):
                last = time.monotonic()
                first = first or last
    return (tokens - 1) / max(last - first, 1e-9)


jobs = [(p, t, b) for b in (0, 1, 37, 38, 39, 40, 256) for t in (0, 1) for p in PROMPTS]
for at_once in sorted({1, CHATS}):
    print(f"-- {at_once} at once")
    with ThreadPoolExecutor(at_once) as pool:
        for ok, what in pool.map(same_until_budget, jobs):
            check(ok, what)

print("-- tool calls behind the budget")
for budget in (0, 64, 256):
    message, choice, n = ask("Create hello.py, a script that prints the first 20 primes. Use the tool.", 2048, budget, tools=TOOLS)
    calls = message.get("tool_calls") or []
    try:
        ok = bool(calls) and {"path", "text"} <= json.loads(calls[0]["function"]["arguments"]).keys()
    except ValueError:
        ok = False
    check(ok, f"budget {budget}: {n} tokens of thinking, reached={choice.get('thinking_budget_reached')}, {choice['finish_reason']}")

print("-- one chat, tokens per second (the hooks are on, but the budget of 599 of 600 tokens is hardly reached)")
rate(None)
rates = {None: [], 599: []}
for budget in (None, 599, 599, None) * 3:
    rates[budget].append(rate(budget))
free, hooked = (sum(rates[b]) / len(rates[b]) for b in (None, 599))
print(f"without {free:.1f}, with {hooked:.1f} ({(hooked / free - 1) * 100:+.1f} %)")
print("FAILED: " + str(failed) if failed else "ALL PASS")
sys.exit(bool(failed))
