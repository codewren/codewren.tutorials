#!/usr/bin/env python3
"""Quick tests for the DeepSeek-V4-Flash API: speed, tool calling, parallel load, long context.
Usage: bench.py [speed|tools|parallel|long N_TOKENS|all] [--url URL]"""
import json, os, sys, time, threading, urllib.request

URL = "http://127.0.0.1:8000"
if "--url" in sys.argv:
    URL = sys.argv[sys.argv.index("--url") + 1]
KEY = open(os.path.expanduser("~/llm/api-key")).read().strip()
MODEL = "deepseek-v4-flash"


def stream(messages, max_tokens=300, **extra):
    """Send a streaming request; return (ttft_s, decode_tok_per_s, n_tokens, text, usage)."""
    body = dict(model=MODEL, messages=messages, max_tokens=max_tokens, stream=True,
                stream_options={"include_usage": True}, **extra)
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    t0 = time.time(); first = None; n = 0; text = []; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if piece:
                    first = first or time.time(); n += 1; text.append(piece)
    t1 = time.time()
    toks = (usage or {}).get("completion_tokens", n)
    rate = (toks - 1) / (t1 - first) if first and t1 > first else 0
    return (first or t1) - t0, rate, toks, "".join(text), usage


def speed():
    ttft, rate, n, _, u = stream([{"role": "user", "content": "Explain how a hash map works, in about 300 words."}], 400)
    print(f"speed: prompt {u['prompt_tokens']} tok, first token {ttft:.2f}s, decode {rate:.1f} tok/s over {n} tokens")


def tools():
    body = dict(model=MODEL, max_tokens=800, tool_choice="auto",
                messages=[{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}],
                tools=[{"type": "function", "function": {"name": "get_weather", "description": "Get current weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]
    calls = m["message"].get("tool_calls") or []
    print(f"tools: finish_reason={m['finish_reason']} calls={[(c['function']['name'], c['function']['arguments']) for c in calls]}")


def parallel(n=8):
    res = []
    def one(i):
        res.append(stream([{"role": "user", "content": f"Write a short story #{i} about a robot, about 200 words."}], 300))
    t0 = time.time(); th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    [t.start() for t in th]; [t.join() for t in th]
    total = sum(r[2] for r in res); wall = time.time() - t0
    print(f"parallel x{n}: {total} tokens in {wall:.1f}s = {total / wall:.1f} tok/s total, "
          f"per request {sum(r[1] for r in res) / n:.1f} tok/s, worst first token {max(r[0] for r in res):.1f}s")


def long(n_tokens):
    filler = "The quick brown fox jumps over the lazy dog near the river bank. "  # ~14 tokens
    reps = n_tokens // 14
    secret = "The secret code is PURPLE-4417."
    doc = filler * (reps // 2) + secret + " " + filler * (reps // 2)
    ttft, rate, n, text, u = stream([{"role": "user", "content": doc + "\n\nWhat is the secret code? Answer briefly."}], 200)
    print(f"long: prompt {u['prompt_tokens']} tok, first token {ttft:.1f}s ({u['prompt_tokens'] / ttft:.0f} tok/s prefill), "
          f"decode {rate:.1f} tok/s, found code: {'PURPLE-4417' in text}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("speed", "all"): speed()
    if what in ("tools", "all"): tools()
    if what in ("parallel", "all"): parallel()
    if what == "long": long(int(sys.argv[2]))
    if what == "all": long(32000)
