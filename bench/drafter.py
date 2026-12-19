#!/usr/bin/env python3
"""Drafter bench: single-stream throughput and DFlash-2 draft acceptance on fixed prompts.

Run it once per server config (num_speculative_tokens 15 / 7 / 4 / off) and compare.
One request at a time, fixed seeds, Meta's sampling (temperature 1.0, top_p 0.95, top_k 64).

Per request:
  throughput   = (completion tokens - 1) / (first token -> last token), reasoning tokens included
  e2e          = completion tokens / wall time (includes prefill)
  acceptance   = accepted / drafted tokens (vLLM /metrics spec-decode counters, delta over the request)
  accept_len   = 1 + accepted / number of drafts = tokens emitted per target forward pass

  python3 -I bench/drafter.py --url http://localhost:8806 --label k15 --out results/drafter_k15.json
Stdlib only.
"""
import argparse
import json
import statistics
import time
import urllib.error
import urllib.request

P = argparse.ArgumentParser()
P.add_argument("--url", default="http://localhost:8806")
P.add_argument("--model", default="muse-glimmer-1.5-30b")
P.add_argument("--label", default="")
P.add_argument("--runs", type=int, default=3)
P.add_argument("--warmup", type=int, default=4, help="untimed requests first (fresh boots run slow at first)")
P.add_argument("--out", default="")
A = P.parse_args()
BASE = A.url.rstrip("/")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

WORKLOADS = [
    ("code", "lru_cache_tests", "low", 2048,
     "Write a Python class LRUCache(capacity) with get(key) and put(key, value), O(1) operations using "
     "OrderedDict, plus 5 pytest tests. Code only."),
    ("code", "nth_prime_high", "high", 8192,
     "Write a Python function that returns the n-th prime, then explain it in two sentences."),
    ("prose", "tcp_350w", "low", 2048,
     "Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in about "
     "350 words for a junior engineer."),
    ("prose", "story_300w", "low", 2048,
     "Write a 300-word short story about a lighthouse keeper who finds a radio that receives messages from "
     "tomorrow. Put a title on the first line."),
    ("reasoning", "count_6_15_35_high", "high", 8192,
     "How many integers from 1 to 5000 inclusive are divisible by 6 or by 15 or by 35, but not by 10? "
     "Show your reasoning briefly, end with ANSWER: <n>."),
]


def metrics():
    out = {}
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=15) as r:
            for line in r.read().decode().splitlines():
                if line.startswith("vllm:spec_decode_num_") and "per_pos" not in line and "_created" not in line:
                    k, v = line.rsplit(" ", 1)
                    k = k.split("{")[0]
                    out[k] = out.get(k, 0.0) + float(v)
    except Exception:
        pass
    return out


def chat(body):
    body = dict(model=A.model, stream=True, stream_options={"include_usage": True}, **SAMPLING, **body)
    rec = {"ttft": None, "t_last": None, "usage": {}, "error": None, "content_chars": 0, "finish": None}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                ch = json.loads(line[5:])
                if ch.get("usage"):
                    rec["usage"] = ch["usage"]
                for c in ch.get("choices", []):
                    d = c.get("delta", {})
                    if d.get("content"):
                        rec["content_chars"] += len(d["content"])
                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
                        now = time.time() - t0
                        rec["ttft"] = rec["ttft"] or now
                        rec["t_last"] = now
                    if c.get("finish_reason"):
                        rec["finish"] = c["finish_reason"]
    except urllib.error.HTTPError as e:
        rec["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
    except Exception as e:  # noqa
        rec["error"] = repr(e)[:200]
    rec["wall"] = time.time() - t0
    return rec


def main():
    print(f"# drafter bench {A.label} url={BASE} {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    for i in range(A.warmup):
        w = WORKLOADS[i % len(WORKLOADS)]
        r = chat({"reasoning_effort": "low", "max_tokens": 1024, "seed": 9000 + i,
                  "messages": [{"role": "user", "content": f"[warmup {i}] " + w[4]}]})
        print(f"warmup {i} {w[1]} {(r['usage'] or {}).get('completion_tokens')} tok {r['error'] or ''}", flush=True)
    rows = []
    for cat, name, effort, mt, text in WORKLOADS:
        for run in range(A.runs):
            m0 = metrics()
            r = chat({"reasoning_effort": effort, "max_tokens": mt, "seed": 100 + run,
                      "messages": [{"role": "user", "content": text}]})
            m1 = metrics()
            d = lambda k: m1.get(k, 0) - m0.get(k, 0)
            drafts, drafted = d("vllm:spec_decode_num_drafts_total"), d("vllm:spec_decode_num_draft_tokens_total")
            acc = d("vllm:spec_decode_num_accepted_tokens_total")
            comp = (r["usage"] or {}).get("completion_tokens", 0)
            dec = (r["t_last"] - r["ttft"]) if r["ttft"] and r["t_last"] else 0
            row = {"label": A.label, "category": cat, "name": name, "effort": effort, "run": run,
                   "completion_tokens": comp, "ttft_s": round(r["ttft"], 3) if r["ttft"] else None,
                   "wall_s": round(r["wall"], 2),
                   "throughput_tps": round((comp - 1) / dec, 1) if dec > 0.05 and comp > 1 else None,
                   "e2e_tps": round(comp / r["wall"], 1) if r["wall"] else None,
                   "drafts": drafts, "drafted": drafted, "accepted": acc,
                   "accept_pct": round(100 * acc / drafted, 1) if drafted else None,
                   "accept_len": round(1 + acc / drafts, 2) if drafts else None,
                   "content_chars": r["content_chars"], "finish": r["finish"], "error": r["error"]}
            rows.append(row)
            print(f"{cat:9s} {name:20s} run{run} comp {comp:5d} ttft {row['ttft_s']}s thr {row['throughput_tps']} "
                  f"e2e {row['e2e_tps']} acc {row['accept_pct']}% len {row['accept_len']} "
                  f"finish {r['finish']} {r['error'] or ''}", flush=True)
    summ = {}
    for cat in dict.fromkeys(r["category"] for r in rows):
        rs = [r for r in rows if r["category"] == cat and not r["error"]]
        thr = [r["throughput_tps"] for r in rs if r["throughput_tps"]]
        drafts, drafted, acc = (sum(r[k] for r in rs) for k in ("drafts", "drafted", "accepted"))
        summ[cat] = {"n": len(rs), "throughput_median_tps": round(statistics.median(thr), 1) if thr else None,
                     "e2e_median_tps": round(statistics.median([r["e2e_tps"] for r in rs]), 1) if rs else None,
                     "accept_pct": round(100 * acc / drafted, 1) if drafted else None,
                     "accept_len": round(1 + acc / drafts, 2) if drafts else None,
                     "completion_median": statistics.median([r["completion_tokens"] for r in rs]) if rs else None}
    print(json.dumps({A.label: summ}, indent=1), flush=True)
    if A.out:
        with open(A.out, "w") as f:
            json.dump({"label": A.label, "url": BASE, "time": time.time(), "sampling": SAMPLING, "rows": rows,
                       "summary": summ}, f, indent=1)


if __name__ == "__main__":
    main()
