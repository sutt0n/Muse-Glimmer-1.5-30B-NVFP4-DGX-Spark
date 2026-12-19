#!/usr/bin/env bash
# Quick checks once ./scripts/start.sh says ready: model list, one reasoning answer with tok/s, one tool call,
# and vLLM's spec-decode counters.
set -euo pipefail
URL=${URL:-http://127.0.0.1:8806}
M=${SERVED:-muse-glimmer-1.5-30b}
echo "== models"; curl -s "$URL/v1/models" | python3 -c 'import json,sys;print([m["id"] for m in json.load(sys.stdin)["data"]])'

echo "== chat (reasoning_effort high)"
python3 - "$URL" "$M" <<'EOF'
import json, sys, time, urllib.request
url, m = sys.argv[1], sys.argv[2]
body = {"model": m, "max_tokens": 8192, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "reasoning_effort": "high",
        "messages": [{"role": "user", "content": "Write a Python function that returns the n-th prime, then explain it in two sentences."}]}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})))
dt = time.time() - t
msg = r["choices"][0]["message"]; u = r["usage"]
print("reasoning chars:", len(msg.get("reasoning") or msg.get("reasoning_content") or ""))
print("answer:", (msg.get("content") or "")[:400])
print(f"completion tokens {u['completion_tokens']} in {dt:.1f}s = {u['completion_tokens']/dt:.1f} tok/s (incl. prefill)")
EOF

echo "== tool call"
python3 - "$URL" "$M" <<'EOF'
import json, sys, urllib.request
url, m = sys.argv[1], sys.argv[2]
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
body = {"model": m, "max_tokens": 2048, "reasoning_effort": "low", "tools": tools, "tool_choice": "auto",
        "messages": [{"role": "user", "content": "What's the weather in Atlanta right now?"}]}
r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})))
print("tool_calls:", json.dumps(r["choices"][0]["message"].get("tool_calls"))[:400])
EOF

echo "== spec decode counters (vLLM only)"
curl -s "$URL/metrics" | grep -E '^vllm:spec_decode_num_(accepted|draft)_tokens_total' || echo "(none)"
