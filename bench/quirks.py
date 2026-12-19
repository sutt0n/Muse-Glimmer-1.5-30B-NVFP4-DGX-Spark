#!/usr/bin/env python3
"""Request-option quirks of Muse Glimmer 1.5 on vLLM (this repo's server), one request each, non-streaming.

  python3 -I bench/quirks.py --url http://localhost:8806 --out results/quirks.json
Stdlib only. Prints one line per probe: HTTP status, finish_reason, content / reasoning sizes, a note.
"""
import argparse
import json
import time
import urllib.error
import urllib.request

P = argparse.ArgumentParser()
P.add_argument("--url", default="http://localhost:8806")
P.add_argument("--model", default="muse-glimmer-1.5-30b")
P.add_argument("--out", default="")
A = P.parse_args()
BASE = A.url.rstrip("/")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
TIME = {"type": "function", "function": {"name": "get_time", "description": "Get the current time in a timezone.",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}}
ORDER = ("Order #A-7731 was placed by Jordan Ellis (jordan.ellis@example.com) on 2026-12-02. Items: 2x USB-C cable "
         "at $9.99 each, 1x 65W charger at $34.50. Customer asked for gift wrap.")
SCHEMA = {"type": "object", "properties": {"order_id": {"type": "string"}, "customer": {"type": "string"},
          "gift_wrap": {"type": "boolean"}}, "required": ["order_id", "customer", "gift_wrap"]}


def post(body):
    body = dict(model=A.model, **SAMPLING, **body)
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return 200, json.load(r), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "replace")[:300]}, time.time() - t0


def parses(text):
    try:
        t = (text or "").strip()
        if t.startswith("```"):
            t = t.split("\n", 1)[1].rsplit("```", 1)[0]
        json.loads(t)
        return True
    except Exception:
        return False


def U(t):
    return [{"role": "user", "content": t}]


PROBES = [
    ("effort low (baseline)", {"reasoning_effort": "low", "max_tokens": 2048, "messages": U("What is 17 * 23?")}),
    ("effort unset (default)", {"max_tokens": 8192, "messages": U("What is 17 * 23?")}),
    ("effort 'none'", {"reasoning_effort": "none", "max_tokens": 8192, "messages": U("What is 17 * 23?")}),
    ("effort 'minimal'", {"reasoning_effort": "minimal", "max_tokens": 2048, "messages": U("What is 17 * 23?")}),
    ("effort 'LOW' (wrong case)", {"reasoning_effort": "LOW", "max_tokens": 2048, "messages": U("What is 17 * 23?")}),
    ("enable_thinking false", {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low",
                               "max_tokens": 2048, "messages": U("What is 17 * 23?")}),
    ("max_tokens 128, effort unset", {"max_tokens": 128, "messages": U(
        "Three boxes are labeled apples, oranges and mixed; every label is wrong. You may take one fruit from one "
        "box. Which box do you pick from, and why?")}),
    ("max_tokens 512, effort low", {"reasoning_effort": "low", "max_tokens": 512, "messages": U(
        "Three boxes are labeled apples, oranges and mixed; every label is wrong. You may take one fruit from one "
        "box. Which box do you pick from, and why?")}),
    ("stop ['5'] on a math answer", {"reasoning_effort": "low", "max_tokens": 2048, "stop": ["5"],
                                     "messages": U("What is 12 * 12? Then write the word DONE.")}),
    ("tool_choice none (tools given)", {"reasoning_effort": "low", "max_tokens": 2048, "tools": [WEATHER],
                                        "tool_choice": "none", "messages": U("What's the weather in Atlanta?")}),
    ("tool_choice named get_time", {"reasoning_effort": "low", "max_tokens": 2048, "tools": [WEATHER, TIME],
                                    "tool_choice": {"type": "function", "function": {"name": "get_time"}},
                                    "messages": U("What's the weather in Atlanta?")}),
    ("tool_choice required", {"reasoning_effort": "low", "max_tokens": 2048, "tools": [WEATHER],
                              "tool_choice": "required", "messages": U("Say hi.")}),
    ("json_object, prompt does not ask for JSON", {"reasoning_effort": "low", "max_tokens": 2048,
                                                   "response_format": {"type": "json_object"},
                                                   "messages": U("Extract the order details.\n\n" + ORDER)}),
    ("json_schema strict, prompt does not ask for JSON", {"reasoning_effort": "low", "max_tokens": 2048,
        "response_format": {"type": "json_schema", "json_schema": {"name": "order", "strict": True, "schema": SCHEMA}},
        "messages": U("Extract the order details.\n\n" + ORDER)}),
    ("structured_outputs json (vLLM extension)", {"reasoning_effort": "low", "max_tokens": 2048,
        "structured_outputs": {"json": SCHEMA}, "messages": U("Extract the order details.\n\n" + ORDER)}),
]


def main():
    rows = []
    for name, body in PROBES:
        code, r, dt = post(body)
        row = {"probe": name, "http": code, "seconds": round(dt, 2)}
        if code == 200:
            ch = r["choices"][0]
            m = ch["message"]
            reas = m.get("reasoning") or m.get("reasoning_content") or ""
            row.update({"finish": ch.get("finish_reason"), "content_chars": len(m.get("content") or ""),
                        "reasoning_chars": len(reas),
                        "reasoning_field": "reasoning" if m.get("reasoning") else (
                            "reasoning_content" if m.get("reasoning_content") else None),
                        "completion_tokens": r["usage"]["completion_tokens"],
                        "usage_reasoning_tokens": (r["usage"].get("completion_tokens_details") or {}).get(
                            "reasoning_tokens"),
                        "content_parses_as_json": parses(m.get("content")),
                        "tool_calls": [(t["function"]["name"], t["function"]["arguments"]) for t in
                                       m.get("tool_calls") or []],
                        "content": (m.get("content") or "")[:300]})
        else:
            row["error"] = r.get("error")
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "content"})[:400], flush=True)
    if A.out:
        with open(A.out, "w") as f:
            json.dump({"url": BASE, "time": time.time(), "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
