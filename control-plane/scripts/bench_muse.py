#!/usr/bin/env python3
"""Muse Glimmer 1.5 30B on DGX Spark (GB10) benchmark and gate harness.

Adapted from inference-optimisation-skill's engine-agnostic bench.py for the
Muse Glimmer vLLM recipe:
  - existing-server benchmarking (the harness NEVER starts or stops the server)
  - defaults: http://127.0.0.1:8806, model muse-glimmer-1.5-30b, reasoning_effort=low
  - no auth; reasoning is always on (reasoning_effort: low/medium/high/xhigh)
  - greedy deterministic C1 baseline; realistic short/long prompts (code, prose,
    tool, multi-turn); C4/C32/C64 closed-loop capacity sweep; cold and cached
    prefill; 8K/32K/64K/100K needle retrieval; concurrent full-KV soak;
    exact greedy parity on gold and longer prompts; Muse quirk probes
  - unified-memory watchdog (probe prints used bytes; run on the Spark host)

Commands:
  python3 scripts/bench_muse.py validate configs/baseline-c1.json
  python3 scripts/bench_muse.py run configs/baseline-c1.json --dry-run
  python3 scripts/bench_muse.py run configs/baseline-c1.json --out results/baseline-c1.json
  python3 scripts/bench_muse.py run configs/prefill-needles.json --only prefill,needles
  python3 scripts/bench_muse.py run configs/parity-gold.json --capture-ref results/greedy_ref.json
  python3 scripts/bench_muse.py run configs/parity-gold.json --ref results/greedy_ref.json
  python3 scripts/bench_muse.py show

Token counts come from server usage stats, never from streamed chunks.  Acceptance
and step time come from vLLM /metrics spec-decode counters (k=15 DFlash-2 drafts
per target step): accept_len = 1 + k * accepted/drafted; ms/step = decode_time /
(drafted/k).  A single request is one ledger line per `run` invocation.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import string
import subprocess
import sys
import threading
import uuid
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_BASE_URL = "http://127.0.0.1:8806"
DEFAULT_MODEL = "muse-glimmer-1.5-30b"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_SPEC_K = 15
DEFAULT_LEDGER = "ledger.jsonl"

WORDS = (
    "system cache river packet lantern orbit ledger copper signal harbor matrix glacier thread "
    "beacon vector meadow kernel summit parcel quartz candle forest mirror thunder meadow lantern "
    "silver market winter orange harbor violet bridge canyon mosaic pilot timber ember coastal "
    "sensor buffer socket stream worker request latency status metric schema parser compiler "
    "token buffer prefetch scheduler replica session gateway payload decoder encoder"
).split()

ROOM_NAMES = ["Juniper", "Falcon", "Cobalt", "Willow", "Meridian", "Saffron"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def resolve_path(path, cfg_path=None):
    if not path:
        return path
    if os.path.isabs(path):
        return path
    candidates = [os.getcwd()]
    if cfg_path:
        candidates.append(os.path.dirname(os.path.abspath(cfg_path)))
    candidates.append(ROOT)
    for base in candidates:
        p = os.path.join(base, path)
        if os.path.exists(p):
            return os.path.abspath(p)
    return os.path.abspath(os.path.join(ROOT, path))


def median_or_none(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def sha256_text(text):
    return hashlib.sha256((text or "").encode("utf-8", "replace")).hexdigest()


def on_ac():
    """Return True unless we can prove the host is on battery (skill ground rule)."""
    try:
        if sys.platform == "darwin":
            return "AC Power" in subprocess.run(
                ["pmset", "-g", "batt"], capture_output=True, text=True
            ).stdout
        import glob
        vals = [open(p).read().strip() for p in glob.glob("/sys/class/power_supply/*/online")]
        return not vals or "1" in vals
    except Exception:
        return True


# ------------------------------------------------------------------ documents
def make_doc(category, tokens, seed, insert_text="", insert_depth=0.66, nonce=""):
    """Build a deterministic document of approximately `tokens` tokens.

    The real token count is always taken from the server's usage.prompt_tokens.
    A nonce at the very front defeats prefix caching for cold measurements.
    """
    rng = random.Random(seed)
    tokens = max(16, int(tokens))
    if category == "code":
        n_lines = max(8, int(tokens / 14))
        lines = []
        ins_at = int(n_lines * insert_depth)
        for i in range(n_lines):
            if insert_text and i == ins_at:
                lines.append(insert_text)
            name = f"process_batch_{i:05d}" if i % 3 == 0 else f"_helper_{i:05d}"
            lines.append(f"def {name}(value, scale={rng.randint(2, 17)}):")
            lines.append(f"    return (value * scale + {rng.randint(1, 97)}) % {rng.randint(101, 997)}")
            if i % 11 == 0:
                lines.append(f"    # {rng.choice(WORDS)} {rng.choice(WORDS)} {rng.choice(WORDS)}")
        doc = "\n".join(lines)
    elif category == "tool":
        n_lines = max(10, int(tokens / 12))
        lines = []
        ins_at = int(n_lines * insert_depth)
        for i in range(n_lines):
            if insert_text and i == ins_at:
                lines.append(insert_text)
            lines.append(
                f"2026-12-19T12:{i % 60:02d}:{i % 60:02d}Z INFO request_id={rng.randint(10000, 99999)} "
                f"worker={rng.randint(0, 7)} latency_ms={rng.randint(1, 500)} status=ok "
                f"msg={rng.choice(WORDS)} {rng.choice(WORDS)}"
            )
        doc = "\n".join(lines)
    elif category == "multi_turn":
        n_lines = max(10, int(tokens / 9))
        lines = []
        ins_at = int(n_lines * insert_depth)
        for i in range(n_lines):
            if insert_text and i == ins_at:
                lines.append(insert_text)
            lines.append(
                f"Note {i}: {rng.choice(WORDS)} {rng.choice(WORDS)} {rng.choice(WORDS)} "
                f"{rng.choice(WORDS)} {rng.choice(WORDS)}."
            )
        doc = "\n".join(lines)
    else:
        n_words = max(10, int(tokens * 0.98))
        words = [rng.choice(WORDS) for _ in range(n_words)]
        if insert_text:
            words.insert(int(n_words * insert_depth), insert_text)
        doc = " ".join(words)
    if nonce:
        doc = f"[doc {nonce}] " + doc
    return doc


def make_needle_doc(tokens, seed, nonce, n_codes=3, depths=(0.33, 0.66, 0.91)):
    rng = random.Random(seed)
    n_words = max(20, int(tokens * 0.98))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = [
        "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(7))
        for _ in range(n_codes)
    ]
    room = rng.choice(ROOM_NAMES)
    # insert from the back so earlier positions stay stable enough for approximate sizing
    for i, code in enumerate(codes):
        pos = int(n_words * depths[i % len(depths)])
        words.insert(pos, f" The vault code number {i + 1} is {code}. ")
    words.insert(int(n_words * 0.82), f" The meeting room is {room}. ")
    doc = f"[doc {nonce}] " + " ".join(words)
    return doc, codes, room


def nonce(n=10):
    return "".join(random.choice(string.ascii_lowercase + string.digits) for _ in range(n))


def looping(text, n=8, thresh=0.5):
    w = (text or "").split()
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


# ------------------------------------------------------------------ server client
class Server:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg.get("base_url", DEFAULT_BASE_URL).rstrip("/")
        self.model = cfg.get("model", DEFAULT_MODEL)
        self.default_timeout = float(cfg.get("request_timeout_s", 7200))
        self.extra_body = dict(cfg.get("extra_body", {}))
        if cfg.get("reasoning_effort") and "reasoning_effort" not in self.extra_body:
            self.extra_body["reasoning_effort"] = cfg["reasoning_effort"]
        elif "reasoning_effort" not in self.extra_body:
            self.extra_body["reasoning_effort"] = DEFAULT_REASONING_EFFORT

    def get_json(self, path, timeout=15):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def model_ids(self):
        try:
            return [m.get("id") for m in self.get_json("/v1/models").get("data", [])]
        except Exception:
            return []

    def healthy(self):
        ids = self.model_ids()
        return bool(ids) and (self.model in ids or not ids)

    def metrics(self):
        out = {}
        try:
            with urllib.request.urlopen(self.base + "/metrics", timeout=15) as r:
                for line in r.read().decode("utf-8", "replace").splitlines():
                    if not line.startswith("vllm:"):
                        continue
                    try:
                        k, v = line.rsplit(" ", 1)
                        name = k.split("{")[0]
                        out[name] = out.get(name, 0.0) + float(v)
                    except Exception:
                        continue
        except Exception:
            pass
        return out

    def chat(self, messages, max_tokens, temperature=None, extra=None, tools=None,
             abort_event=None, timeout=None, model_override=None):
        temp = self.cfg.get("temperature", 0.0) if temperature is None else temperature
        body = {
            "model": model_override or self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": float(temp),
        }
        body.update(self.extra_body)
        if tools:
            body["tools"] = tools
        if extra:
            body.update(extra)
        rec = {
            "ttft": None, "t_first": None, "t_last": None, "content": "", "reasoning": "",
            "tool_calls": {}, "finish": None, "usage": {}, "error": None, "http": None,
            "reasoning_chars": 0, "aborted": False,
        }
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        aborted = False
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.default_timeout) as r:
                rec["http"] = getattr(r, "status", 200)
                for raw in r:
                    if abort_event is not None and abort_event.is_set():
                        aborted = True
                        raise RuntimeError("aborted: memory watchdog")
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    ev = json.loads(payload)
                    if ev.get("usage"):
                        rec["usage"] = ev["usage"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        now = time.monotonic() - t0
                        got = False
                        rs = d.get("reasoning_content")
                        if rs is None:
                            rs = d.get("reasoning")
                        if rs:
                            rec["reasoning"] += rs
                            got = True
                        if d.get("content"):
                            rec["content"] += d["content"]
                            got = True
                        for tc in d.get("tool_calls") or []:
                            got = True
                            idx = tc.get("index", 0)
                            slot = rec["tool_calls"].setdefault(idx, {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") or ""
                        if got:
                            if rec["ttft"] is None:
                                rec["ttft"] = now
                                rec["t_first"] = time.monotonic()
                            rec["t_last"] = time.monotonic()
                        if ch.get("finish_reason"):
                            rec["finish"] = ch["finish_reason"]
        except urllib.error.HTTPError as e:
            rec["http"] = e.code
            try:
                rec["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}"
            except Exception:
                rec["error"] = f"HTTP {e.code}"
        except Exception as e:  # noqa
            rec["error"] = repr(e)[:500]
            if aborted:
                rec["aborted"] = True
        t_end = time.monotonic()
        rec["t0"], rec["t_end"], rec["wall"] = t0, t_end, t_end - t0
        rec["tool_calls"] = [rec["tool_calls"][k] for k in sorted(rec["tool_calls"])]
        rec["reasoning_chars"] = len(rec["reasoning"])
        if rec["ttft"] is None:
            rec["ttft"] = rec["wall"]
            rec["t_first"] = t_end
            rec["t_last"] = t_end
        usage = rec["usage"] or {}
        rec["prompt_tokens"] = usage.get("prompt_tokens")
        rec["completion_tokens"] = usage.get("completion_tokens")
        rec["reasoning_tokens"] = (
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        )
        ct = rec["completion_tokens"]
        dec_t = (rec["t_last"] - rec["t_first"]) if rec["t_first"] and rec["t_last"] else 0.0
        rec["decode_time"] = dec_t
        rec["decode_tps"] = round((ct - 1) / dec_t, 3) if ct and ct > 1 and dec_t > 0 else None
        return rec

    def chat_full(self, messages, max_tokens, temperature=None, extra=None,
                  tools=None, timeout=None):
        """Non-streaming chat with raw token IDs + logprobs (parity/determinism)."""
        temp = self.cfg.get("temperature", 0.0) if temperature is None else temperature
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": False,
            "temperature": float(temp),
            "logprobs": True,
            "top_logprobs": 20,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        }
        body.update(self.extra_body)
        if tools:
            body["tools"] = tools
        if extra:
            body.update(extra)
        rec = {
            "ttft": None, "t_first": None, "t_last": None, "content": "", "reasoning": "",
            "tool_calls": [], "finish": None, "usage": {}, "error": None, "http": None,
            "reasoning_chars": 0, "aborted": False, "token_ids": [],
            "prompt_token_ids": [], "logprobs": [],
        }
        t0 = time.monotonic()
        status, data, wall = self.post_json(body, timeout=timeout or self.default_timeout)
        rec["http"] = status
        if not isinstance(data, dict):
            rec["error"] = f"HTTP {status}: {str(data)[:500]}"
        elif status != 200:
            rec["error"] = f"HTTP {status}: {json.dumps(data)[:500]}"
        else:
            try:
                ch = (data.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                rec["content"] = msg.get("content") or ""
                rec["reasoning"] = msg.get("reasoning") or msg.get("reasoning_content") or ""
                rec["finish"] = ch.get("finish_reason")
                tcs = []
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    tcs.append({"name": fn.get("name") or "",
                                "arguments": fn.get("arguments") or ""})
                rec["tool_calls"] = tcs
                rec["usage"] = data.get("usage") or {}
                rec["token_ids"] = ch.get("token_ids") or []
                rec["prompt_token_ids"] = data.get("prompt_token_ids") or []
                rec["logprobs"] = (ch.get("logprobs") or {}).get("content") or []
            except Exception as e:  # noqa
                rec["error"] = f"parse error: {e!r}"
        t_end = time.monotonic()
        rec["t0"], rec["t_end"] = t0, t_end
        rec["wall"] = t_end - t0
        rec["ttft"] = rec["wall"]
        rec["t_first"] = t_end
        rec["t_last"] = t_end
        usage = rec["usage"] or {}
        rec["prompt_tokens"] = usage.get("prompt_tokens")
        rec["completion_tokens"] = usage.get("completion_tokens")
        rec["reasoning_tokens"] = (
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        )
        rec["decode_time"] = 0.0
        rec["decode_tps"] = None
        rec["reasoning_chars"] = len(rec["reasoning"])
        return rec

    def post_json(self, body, timeout=300):
        """Non-streaming request for quirk probes. Returns (status, json_or_text, seconds)."""
        t0 = time.monotonic()
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return getattr(r, "status", 200), json.loads(r.read() or b"{}"), time.monotonic() - t0
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")
            try:
                return e.code, json.loads(txt), time.monotonic() - t0
            except Exception:
                return e.code, txt, time.monotonic() - t0
        except Exception as e:  # noqa
            return 0, repr(e), time.monotonic() - t0


# ------------------------------------------------------------------ memory watchdog
class MemWatch(threading.Thread):
    def __init__(self, mcfg, on_trip):
        super().__init__(daemon=True)
        self.mcfg = mcfg or {}
        self.on_trip = on_trip
        self.peak = 0
        self.samples = 0
        self.tripped = False
        self.last = 0
        self.stop_event = threading.Event()

    def run(self):
        cap = float(self.mcfg.get("cap_gib", 1e9)) * 2 ** 30
        interval = float(self.mcfg.get("interval_s", 2.0))
        probe = self.mcfg.get("probe")
        if not probe:
            return
        while not self.stop_event.wait(interval):
            try:
                out = subprocess.run(probe, capture_output=True, text=True, timeout=30).stdout.strip()
                if not out:
                    continue
                b = int(out.splitlines()[-1].strip())
            except Exception:
                continue
            self.samples += 1
            self.last = b
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.2f} GiB > {cap / 2**30:.2f} GiB")
                try:
                    self.on_trip(b)
                except Exception:
                    pass


# ------------------------------------------------------------------ metrics helpers
def metric(metrics, key):
    return float(metrics.get(key, 0.0) or 0.0)


def delta_metrics(m0, m1):
    out = {}
    for k in set(m0) | set(m1):
        out[k] = metric(m1, k) - metric(m0, k)
    return out


def spec_stats(d, spec_k, completion_tokens, decode_time):
    dd = d.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    da = d.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    row = {
        "draft_tokens": round(dd),
        "accepted_tokens": round(da),
        "accept_pct": round(100.0 * da / dd, 2) if dd > 0 else None,
        "steps": round(dd / spec_k, 2) if spec_k and dd > 0 else None,
        "accept_len": round(1.0 + da / (dd / spec_k), 3) if spec_k and dd > 0 else None,
        "ms_step": None,
        "spec_metrics": bool(spec_k and dd > 0),
    }
    if row["steps"] and decode_time and decode_time > 0:
        row["ms_step"] = round(decode_time / row["steps"] * 1000.0, 2)
        if row["accept_len"]:
            # tokens/s implied by accept_len / step time; cross-check decode_tps
            row["implied_tps"] = round(row["accept_len"] / (decode_time / row["steps"]), 2)
    elif completion_tokens and completion_tokens > 1 and decode_time and decode_time > 0:
        row["ms_step"] = round(decode_time / (completion_tokens - 1) * 1000.0, 2)
        row["accept_len"] = 1.0
    return row


# ------------------------------------------------------------------ prompt resolution
def load_prompt_suite(cfg, cfg_path):
    p = cfg.get("prompt_suite")
    if not p:
        return {}
    path = resolve_path(p, cfg_path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_tools(entry, suite):
    names = entry.get("tool_names") or []
    defs = suite.get("tool_defs", {})
    out = []
    for n in names:
        if n not in defs:
            raise KeyError(f"tool {n!r} not in prompt suite tool_defs")
        out.append(defs[n])
    return out


def build_prompt_messages(entry, suite, nonce_prefix=None):
    if "messages" in entry:
        messages = [dict(m) for m in entry["messages"]]
    elif "doc_tokens" in entry:
        cat = entry.get("category", "prose")
        doc = make_doc(
            cat, entry["doc_tokens"], entry.get("seed", 1),
            insert_text=entry.get("insert_text", ""),
            insert_depth=entry.get("insert_depth", 0.66),
            nonce=entry.get("nonce", ""),
        )
        instruction = entry.get("instruction", "Read the document above and answer the question.")
        if entry.get("wraps_multi_turn"):
            messages = [
                {"role": "user", "content": doc + "\n\nPlease read the notes above."},
                {"role": "assistant", "content": "I have read the notes."},
                {"role": "user", "content": instruction},
            ]
        else:
            messages = [{"role": "user", "content": doc + "\n\n" + instruction}]
    else:
        raise ValueError(f"prompt entry {entry.get('id')} has neither messages nor doc_tokens")
    if nonce_prefix:
        for m in messages:
            if m.get("role") == "user":
                m["content"] = f"[req {nonce_prefix}] " + m["content"]
                break
    return messages


def select_prompts(suite, prompt_set):
    if isinstance(prompt_set, list):
        out = []
        for name in prompt_set:
            out.extend(select_prompts(suite, name))
        return out
    if prompt_set in suite and isinstance(suite[prompt_set], list):
        return list(suite[prompt_set])
    if prompt_set in suite and isinstance(suite[prompt_set], dict):
        # e.g. workloads dict
        out = []
        for k, v in suite[prompt_set].items():
            item = dict(v)
            item.setdefault("id", k)
            item.setdefault("category", k)
            out.append(item)
        return out
    raise KeyError(f"prompt set {prompt_set!r} not found in prompt suite")


# ------------------------------------------------------------------ runners
def run_c1(cfg, srv, suite, watch, abort_event):
    c = cfg.get("c1") or {}
    prompts = select_prompts(suite, c.get("prompt_set", "short_prompts"))
    reps = int(c.get("reps", 1))
    temp = c.get("temperature", cfg.get("temperature", 0.0))
    spec_k = int(cfg.get("spec_k", DEFAULT_SPEC_K))
    seed = c.get("seed", cfg.get("seed"))
    rows = []
    flags = []
    for rep in range(max(1, reps)):
        for entry in prompts:
            if abort_event.is_set():
                break
            messages = build_prompt_messages(entry, suite)
            tools = resolve_tools(entry, suite)
            max_tokens = int(c.get("max_tokens") or entry.get("max_tokens", 512))
            extra = {}
            if seed is not None:
                extra["seed"] = int(seed) + rep
            m0 = srv.metrics()
            r = srv.chat(messages, max_tokens, temperature=temp, extra=extra, tools=tools,
                         abort_event=abort_event)
            m1 = srv.metrics()
            dm = delta_metrics(m0, m1)
            ct = r["completion_tokens"] or 0
            dec_t = r["decode_time"]
            tps = round((ct - 1) / dec_t, 2) if ct > 1 and dec_t > 0 else None
            ss = spec_stats(dm, spec_k, ct, dec_t)
            txt = r["content"] + r["reasoning"]
            loop = looping(txt)
            empty = not (r["content"].strip() or r["reasoning"].strip() or r["tool_calls"])
            ok = r["error"] is None and not loop and not empty and ct > 0
            row = {
                "id": entry.get("id"), "category": entry.get("category"), "rep": rep, "ok": ok,
                "ttft_s": round(r["ttft"], 3), "wall_s": round(r["wall"], 2),
                "prompt_tokens": r["prompt_tokens"], "completion_tokens": ct,
                "reasoning_chars": r["reasoning_chars"], "reasoning_tokens": r["reasoning_tokens"],
                "tps": tps, "accept_pct": ss["accept_pct"], "accept_len": ss["accept_len"],
                "ms_step": ss["ms_step"], "steps": ss["steps"],
                "finish": r["finish"], "error": r["error"],
                "content_sha256": sha256_text(r["content"]),
            }
            if ss["spec_metrics"] is False and spec_k > 0:
                row["spec_metrics"] = False
            rows.append(row)
            log(f"C1 {entry.get('id')}: {'PASS' if ok else 'FAIL'} {tps} tok/s "
                f"{ss['ms_step']} ms/step accept_len={ss['accept_len']} ttft={row['ttft_s']}s")
    if any(not r["ok"] for r in rows):
        flags.append("C1_REQ_FAIL")
    if spec_k > 0 and rows and not any(r.get("accept_len") and r.get("spec_metrics") is not False for r in rows):
        flags.append("NO_SPEC_METRICS")
    tps_samples = [r["tps"] for r in rows if r["tps"] is not None]
    step_samples = [r["ms_step"] for r in rows if r["ms_step"] is not None]
    accept_samples = [r["accept_len"] for r in rows if r["accept_len"] is not None]
    med_tps = median_or_none(tps_samples)
    med_step = median_or_none(step_samples)
    med_accept = median_or_none(accept_samples)
    targets = c.get("targets", {})
    min_tps = float(targets.get("min_median_tps", 80.0))
    max_step = float(targets.get("max_median_ms_step", 78.0))
    speed_ok = (med_tps is not None and med_tps >= min_tps) or (
        med_step is not None and med_step <= max_step
    )
    ok = bool(rows) and all(r["ok"] for r in rows) and speed_ok and "NO_SPEC_METRICS" not in flags
    summary = {
        "n": len(rows), "median_tps": med_tps, "median_ms_step": med_step,
        "median_accept_len": med_accept,
        "median_ttft_s": median_or_none([r["ttft_s"] for r in rows]),
        "target_min_median_tps": min_tps, "target_max_median_ms_step": max_step,
        "target_met": speed_ok, "temperature": temp,
    }
    gates = {"c1_speed": speed_ok, "c1_clean": all(r["ok"] for r in rows)}
    return {"ok": ok, "rows": rows, "summary": summary, "gates": gates, "flags": flags}


def run_long_realistic(cfg, srv, suite, watch, abort_event):
    c = cfg.get("long_realistic") or {}
    prompts = select_prompts(suite, c.get("prompt_set", "long_prompts"))
    temp = c.get("temperature", cfg.get("temperature", 0.0))
    spec_k = int(cfg.get("spec_k", DEFAULT_SPEC_K))
    rows = []
    for entry in prompts:
        if abort_event.is_set():
            break
        messages = build_prompt_messages(entry, suite)
        tools = resolve_tools(entry, suite)
        max_tokens = int(c.get("max_tokens") or entry.get("max_tokens", 256))
        m0 = srv.metrics()
        r = srv.chat(messages, max_tokens, temperature=temp, extra={"seed": int(cfg.get("seed", 0))},
                     tools=tools, abort_event=abort_event)
        m1 = srv.metrics()
        dm = delta_metrics(m0, m1)
        ct = r["completion_tokens"] or 0
        tps = round((ct - 1) / r["decode_time"], 2) if ct > 1 and r["decode_time"] > 0 else None
        ss = spec_stats(dm, spec_k, ct, r["decode_time"])
        ok = r["error"] is None and ct > 0
        note = ""
        exp = entry.get("expected_substring")
        if exp:
            hit = exp.lower() in (r["content"] or "").lower()
            ok = ok and hit
            note = f"expected {exp!r} present" if hit else f"expected {exp!r} MISSING"
        exp_tool = entry.get("expect_tool_name")
        if exp_tool:
            hit = any(tc.get("name") == exp_tool for tc in r["tool_calls"])
            ok = ok and hit
            note = (note + "; " if note else "") + (
                f"tool {exp_tool} called" if hit else f"tool {exp_tool} MISSING"
            )
        if looping(r["content"] + r["reasoning"]):
            ok = False
            note = (note + "; " if note else "") + "LOOP"
        row = {
            "id": entry.get("id"), "category": entry.get("category"), "ok": ok, "note": note,
            "ttft_s": round(r["ttft"], 3), "wall_s": round(r["wall"], 2),
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": ct,
            "prefill_tps": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] and r["ttft"] > 0 else None,
            "tps": tps, "accept_len": ss["accept_len"], "ms_step": ss["ms_step"],
            "tool_calls": r["tool_calls"], "finish": r["finish"], "error": r["error"],
            "content_preview": (r["content"] or "")[:200],
        }
        rows.append(row)
        log(f"LONG {entry.get('id')}: {'PASS' if ok else 'FAIL'} prompt={row['prompt_tokens']} "
            f"ttft={row['ttft_s']}s tps={tps} {note}")
    ok = bool(rows) and all(r["ok"] for r in rows)
    flags = [] if ok else ["LONG_REQ_FAIL"]
    return {
        "ok": ok, "rows": rows, "gates": {"long_realistic": ok}, "flags": flags,
        "summary": {
            "n": len(rows), "pass": sum(1 for r in rows if r["ok"]),
            "median_tps": median_or_none([r["tps"] for r in rows]),
            "median_ttft_s": median_or_none([r["ttft_s"] for r in rows]),
        },
    }


def _run_capacity_level(srv, suite, cfg, level, workload_name, watch, abort_event):
    cc = cfg.get("capacity") or {}
    n = int(level["concurrency"])
    seconds = float(level.get("seconds", 15.0))
    entry = suite.get("workloads", {}).get(workload_name)
    if not entry:
        raise KeyError(f"workload {workload_name!r} not in prompt suite workloads")
    temp = cc.get("temperature", 1.0)
    extra_base = {}
    for k in ("top_p", "top_k"):
        if cc.get(k) is not None:
            extra_base[k] = cc[k]
    max_tokens = int(level.get("max_tokens") or cc.get("max_tokens") or entry.get("max_tokens", 512))
    seed_base = int(cc.get("seed_base", 1000))
    tools = resolve_tools(entry, suite)
    recs = []
    lock = threading.Lock()
    stop_at = time.time() + seconds
    min_reqs = int(level.get("min_requests", cc.get("min_requests", 1)))

    def worker(w):
        i = 0
        while time.time() < stop_at or i < min_reqs:
            if abort_event.is_set():
                break
            messages = build_prompt_messages(entry, suite, nonce_prefix=nonce(8))
            extra = dict(extra_base)
            extra["seed"] = seed_base + w * 1000 + i
            r = srv.chat(messages, max_tokens, temperature=temp, extra=extra, tools=tools,
                         abort_event=abort_event)
            r["worker"] = w
            r["iter"] = i
            with lock:
                recs.append(r)
            i += 1
            if abort_event.is_set():
                break

    m0 = srv.metrics()
    t_begin = time.time()
    threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(n)]
    for t in threads:
        t.start()
    warm = min(5.0, max(1.0, seconds * 0.2))
    time.sleep(warm)
    m_a, ts_a = srv.metrics(), time.time()
    remaining = stop_at - time.time()
    if remaining > 0:
        time.sleep(remaining)
    m_b, ts_b = srv.metrics(), time.time()
    for t in threads:
        t.join()
    m1 = srv.metrics()
    dm = delta_metrics(m0, m1)
    ok_recs = [
        r for r in recs
        if r["error"] is None and r["ttft"] is not None and r["usage"] and r["completion_tokens"]
    ]
    errors = [r["error"] for r in recs if r["error"]]
    span = (max(r["t_end"] for r in recs) - min(r["t0"] for r in recs)) if recs else 0.0
    gen_window = metric(m_b, "vllm:generation_tokens_total") - metric(m_a, "vllm:generation_tokens_total")
    aggregate_tps = round(gen_window / (ts_b - ts_a), 1) if ts_b > ts_a and gen_window > 0 else (
        round(sum((r["completion_tokens"] or 0) for r in ok_recs) / span, 1) if span > 0 else None
    )
    span_tps = round(sum((r["completion_tokens"] or 0) for r in ok_recs) / span, 1) if span > 0 else None
    per_stream = []
    for r in ok_recs:
        ct = r["completion_tokens"] or 0
        if ct > 8 and r["decode_time"] and r["decode_time"] > 0.1:
            per_stream.append(round((ct - 1) / r["decode_time"], 2))
    ttfts = sorted(r["ttft"] for r in ok_recs)
    p90 = ttfts[min(len(ttfts) - 1, int(0.9 * len(ttfts)))] if ttfts else None
    gen_sum = sum((r["completion_tokens"] or 0) for r in ok_recs)
    other_traffic = max(0, round(
        dm.get("vllm:generation_tokens_total", 0.0) - gen_sum
    ))
    ss = spec_stats(dm, int(cfg.get("spec_k", DEFAULT_SPEC_K)), None, None)
    preemptions = dm.get("vllm:num_preemptions_total", 0.0)
    loop_flag = any(looping(r["content"] + r["reasoning"]) for r in recs)
    row = {
        "workload": workload_name, "conc": n, "requests": len(recs), "ok": len(ok_recs),
        "errors": errors[:10], "error_count": len(errors), "span_s": round(span, 2),
        "gen_tokens": gen_sum, "aggregate_tps": aggregate_tps,
        "aggregate_span_tps": span_tps,
        "per_stream_tps_median": median_or_none(per_stream),
        "per_stream_tps_min": round(min(per_stream), 2) if per_stream else None,
        "per_stream_samples": len(per_stream),
        "ttft_median_s": round(statistics.median(ttfts), 2) if ttfts else None,
        "ttft_p90_s": round(p90, 2) if p90 else None,
        "completion_tokens_median": statistics.median(
            [r["completion_tokens"] for r in ok_recs]
        ) if ok_recs else None,
        "draft_accept_pct": ss["accept_pct"],
        "preemptions": round(preemptions, 2),
        "other_traffic_gen_tokens": other_traffic,
        "tool_calls_seen": sum(1 for r in ok_recs if r["tool_calls"]),
        "looping": loop_flag,
    }
    return row


def run_capacity(cfg, srv, suite, watch, abort_event):
    cc = cfg.get("capacity") or {}
    levels = cc.get("levels", [])
    workloads = cc.get("workloads", ["code", "prose"])
    rows = []
    flags = []
    for level in levels:
        for w in workloads:
            if abort_event.is_set():
                break
            row = _run_capacity_level(srv, suite, cfg, level, w, watch, abort_event)
            rows.append(row)
            log(f"C{row['conc']} {w}: {row['aggregate_tps']} tok/s total, "
                f"{row['per_stream_tps_median']} /stream, ttft {row['ttft_median_s']}s, "
                f"errors={row['error_count']} preempt={row['preemptions']}")
    if any(r["error_count"] for r in rows):
        flags.append("CAP_REQ_FAIL")
    if any(r["preemptions"] and r["preemptions"] > 0 for r in rows):
        flags.append("PREEMPT")
    if any(r["looping"] for r in rows):
        flags.append("LOOP")
    targets = cc.get("targets", {})
    gate_detail = {}
    for level in levels:
        n = int(level["concurrency"])
        tkey = f"c{n}"
        tdef = targets.get(tkey) or targets.get(str(n)) or {}
        for w in workloads:
            rows_w = [r for r in rows if r["conc"] == n and r["workload"] == w]
            if not rows_w:
                continue
            r = rows_w[0]
            min_key = f"{w}_min_tps"
            if min_key in tdef:
                val = tdef[min_key]
                passed = r["aggregate_tps"] is not None and r["aggregate_tps"] >= float(val) and r["error_count"] == 0 and (r["preemptions"] or 0) == 0
                gate_detail[f"{tkey}_{w}"] = {
                    "min_tps": float(val), "actual_tps": r["aggregate_tps"], "pass": passed
                }
    clean = all(r["error_count"] == 0 and (r["preemptions"] or 0) == 0 for r in rows)
    targets_ok = all(v["pass"] for v in gate_detail.values()) if gate_detail else True
    ok = bool(rows) and clean and targets_ok and "LOOP" not in flags
    gates = {"capacity_clean": clean, "capacity_targets": targets_ok, **{k: v["pass"] for k, v in gate_detail.items()}}
    return {
        "ok": ok, "rows": rows, "gates": gates, "flags": flags,
        "targets": gate_detail,
        "summary": {
            "levels": levels, "workloads": workloads,
            "targets_met": targets_ok, "clean": clean,
        },
    }


def _prefill_one(srv, length, seed, cfg, abort_event, cached=False, cached_doc=None):
    nonce_s = nonce()
    if cached and cached_doc is not None:
        doc = cached_doc
        suffix = "\n\nWhat is one word that appeared near the start of the document above? Reply with one word."
    else:
        doc = make_doc("prose", length, seed=seed, nonce=nonce_s)
        suffix = "\n\nReply with one short sentence."
    prompt = doc + suffix
    m0 = srv.metrics()
    r = srv.chat([{"role": "user", "content": prompt}], 1, temperature=0.0,
                 abort_event=abort_event)
    m1 = srv.metrics()
    dm = delta_metrics(m0, m1)
    pt = r["prompt_tokens"] or 0
    ttft = r["ttft"]
    return {
        "length": int(length), "cached": bool(cached), "ok": r["error"] is None and pt > 0 and ttft > 0,
        "prompt_tokens": pt, "ttft_s": round(ttft, 3),
        "prefill_tps": round(pt / ttft, 1) if pt and ttft > 0 else None,
        "cached_prompt_tokens": round(dm.get("vllm:prefix_cache_hits_total", 0.0)),
        "error": r["error"], "doc": doc if not cached else None,
    }


def run_prefill(cfg, srv, suite, watch, abort_event):
    c = cfg.get("prefill") or {}
    lengths = c.get("lengths", [4096, 8192, 32768, 65536, 100000])
    cached_lengths = set(int(x) for x in c.get("cached_lengths", [65536, 100000]))
    targets = c.get("targets", {})
    rows = []
    flags = []
    cached_docs = {}
    for L in lengths:
        if abort_event.is_set():
            break
        row = _prefill_one(srv, int(L), seed=2000 + int(L), cfg=cfg, abort_event=abort_event)
        doc = row.pop("doc")
        cached_docs[int(L)] = doc
        tkey = str(int(L))
        max_ttft = (targets.get(tkey) or {}).get("max_ttft_s")
        row["max_ttft_s"] = max_ttft
        row["target_met"] = bool(row["ok"] and (max_ttft is None or row["ttft_s"] <= max_ttft))
        rows.append(row)
        log(f"PREFILL {L}: prompt={row['prompt_tokens']} ttft={row['ttft_s']}s "
            f"{row['prefill_tps']} tok/s {'PASS' if row['target_met'] else 'FAIL'}")
        if int(L) in cached_lengths:
            if abort_event.is_set():
                break
            crow = _prefill_one(srv, int(L), seed=2000 + int(L), cfg=cfg,
                                abort_event=abort_event, cached=True, cached_doc=doc)
            crow.pop("doc", None)
            ckey = f"cached_{int(L)}"
            cmax = (targets.get(ckey) or {}).get("max_ttft_s")
            crow["max_ttft_s"] = cmax
            cache_ok = crow["cached_prompt_tokens"] > 0
            if not cache_ok:
                flags.append("NO_PREFIX_CACHE")
            crow["target_met"] = bool(crow["ok"] and cache_ok and (cmax is None or crow["ttft_s"] <= cmax))
            rows.append(crow)
            log(f"PREFILL cached {L}: prompt={crow['prompt_tokens']} cached={crow['cached_prompt_tokens']} "
                f"ttft={crow['ttft_s']}s {'PASS' if crow['target_met'] else 'FAIL'}")
    ok = bool(rows) and all(r["ok"] and r["target_met"] for r in rows)
    gates = {f"prefill_{r['length']}" + ("_cached" if r["cached"] else ""): r["target_met"] for r in rows}
    return {
        "ok": ok, "rows": rows, "gates": gates, "flags": flags,
        "summary": {f"{'cached_' if r['cached'] else ''}{r['length']}": {
            "prompt_tokens": r["prompt_tokens"], "ttft_s": r["ttft_s"],
            "prefill_tps": r["prefill_tps"], "cached_prompt_tokens": r["cached_prompt_tokens"],
            "max_ttft_s": r["max_ttft_s"], "target_met": r["target_met"],
        } for r in rows},
    }


def run_needles(cfg, srv, suite, watch, abort_event):
    c = cfg.get("needles") or {}
    lengths = c.get("lengths", [8192, 32768, 65536, 100000])
    n_codes = int(c.get("codes_per_doc", 3))
    cached_length = int(c.get("cached_length", max(int(x) for x in lengths))) if lengths else None
    temp = c.get("temperature", 0.0)
    max_tokens = int(c.get("max_tokens", 256))
    rows = []
    flags = []
    for L in lengths:
        if abort_event.is_set():
            break
        L = int(L)
        doc, codes, room = make_needle_doc(L, seed=3000 + L, nonce=nonce(), n_codes=n_codes)
        q1 = doc + "\n\nList every vault code number and its value mentioned in the document above. Answer only with the codes, one per line."
        m0 = srv.metrics()
        r = srv.chat([{"role": "user", "content": q1}], max_tokens, temperature=temp,
                     abort_event=abort_event)
        m1 = srv.metrics()
        dm = delta_metrics(m0, m1)
        txt = (r["content"] or "")
        hits = sum(1 for code in codes if code in txt)
        ok = r["error"] is None and hits == len(codes) and not looping(txt + r["reasoning"])
        row = {
            "length": L, "cached": False, "codes": codes, "room": room, "retrieval": f"{hits}/{len(codes)}",
            "ok": ok, "prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 3),
            "prefill_tps": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] and r["ttft"] > 0 else None,
            "cached_prompt_tokens": round(dm.get("vllm:prefix_cache_hits_total", 0.0)),
            "finish": r["finish"], "error": r["error"],
            "content_preview": txt[:200],
        }
        rows.append(row)
        log(f"NEEDLE {L}: {'PASS' if ok else 'FAIL'} {hits}/{len(codes)} "
            f"prompt={row['prompt_tokens']} ttft={row['ttft_s']}s")
        if L == cached_length:
            if abort_event.is_set():
                break
            q2 = doc + "\n\nWhat is the meeting room mentioned in the document above? Reply with just the room name."
            m0 = srv.metrics()
            r2 = srv.chat([{"role": "user", "content": q2}], max_tokens, temperature=temp,
                          abort_event=abort_event)
            m1 = srv.metrics()
            dm2 = delta_metrics(m0, m1)
            txt2 = (r2["content"] or "")
            room_hit = room.lower() in txt2.lower()
            cached_hits = round(dm2.get("vllm:prefix_cache_hits_total", 0.0))
            cache_ok = cached_hits > 0
            if not cache_ok:
                flags.append("NO_PREFIX_CACHE")
            ok2 = r2["error"] is None and room_hit and cache_ok
            crow = {
                "length": L, "cached": True, "room": room, "retrieval": "1/1" if room_hit else "0/1",
                "ok": ok2, "prompt_tokens": r2["prompt_tokens"], "ttft_s": round(r2["ttft"], 3),
                "prefill_tps": round(r2["prompt_tokens"] / r2["ttft"], 1) if r2["prompt_tokens"] and r2["ttft"] > 0 else None,
                "cached_prompt_tokens": cached_hits, "finish": r2["finish"], "error": r2["error"],
                "content_preview": txt2[:200],
            }
            rows.append(crow)
            log(f"NEEDLE cached {L}: {'PASS' if ok2 else 'FAIL'} room={room_hit} "
                f"cached_tokens={cached_hits} ttft={crow['ttft_s']}s")
    ok = bool(rows) and all(r["ok"] for r in rows)
    if not ok:
        flags.append("NEEDLE_FAIL")
    gates = {f"needle_{r['length']}" + ("_cached" if r["cached"] else ""): r["ok"] for r in rows}
    return {
        "ok": ok, "rows": rows, "gates": gates, "flags": flags,
        "summary": {
            "n": len(rows), "pass": sum(1 for r in rows if r["ok"]),
            "rows": [{"length": r["length"], "cached": r["cached"], "retrieval": r["retrieval"],
                      "ttft_s": r["ttft_s"], "cached_prompt_tokens": r["cached_prompt_tokens"]}
                     for r in rows],
        },
    }


def run_soak(cfg, srv, suite, watch, abort_event):
    c = cfg.get("soak") or {}
    concurrency = int(c.get("concurrency", 8))
    context_tokens = int(c.get("context_tokens", 1048576))
    max_tokens = int(c.get("max_tokens", 256))
    temp = c.get("temperature", 0.0)
    timeout = float(c.get("request_timeout_s", cfg.get("request_timeout_s", 14400)))
    pool_tokens = float(c.get("pool_tokens_fp8", 10233645))
    min_fill_pct = float(c.get("min_fill_pct", 75.0))
    max_fill_pct = float(c.get("max_fill_pct", 100.0))
    log(f"SOAK preparing {concurrency} docs of ~{context_tokens} tokens each")
    jobs = []
    for w in range(concurrency):
        code = "".join(random.choice(string.digits) for _ in range(6))
        doc = make_doc(
            "prose", context_tokens, seed=5000 + w,
            insert_text=f"The vault code is {code}.", insert_depth=0.9,
            nonce=f"{nonce()}-{w}",
        )
        jobs.append((w, code, doc))
    m0 = srv.metrics()
    t_begin = time.time()
    results = [None] * concurrency

    def one(w, code, doc):
        prompt = doc + "\n\nWhat is the vault code mentioned in the document above? Reply with just the code."
        r = srv.chat([{"role": "user", "content": prompt}], max_tokens, temperature=temp,
                     abort_event=abort_event, timeout=timeout)
        results[w] = (code, r)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(lambda j: one(*j), jobs))
    wall = time.time() - t_begin
    m1 = srv.metrics()
    dm = delta_metrics(m0, m1)
    rows = []
    total_prompt = 0
    all_ok = True
    for w, (code, r) in enumerate(results):
        ct = r["completion_tokens"] or 0
        hit = code in (r["content"] or "")
        ok = r["error"] is None and hit and not looping(r["content"] + r["reasoning"])
        total_prompt += r["prompt_tokens"] or 0
        all_ok = all_ok and ok
        row = {
            "worker": w, "code": code, "ok": ok, "retrieval": "1/1" if hit else "0/1",
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": ct,
            "ttft_s": round(r["ttft"], 2), "wall_s": round(r["wall"], 1),
            "finish": r["finish"], "error": r["error"],
        }
        rows.append(row)
    fill_pct = round(100.0 * total_prompt / pool_tokens, 2) if pool_tokens else None
    preemptions = dm.get("vllm:num_preemptions_total", 0.0)
    requests_running_after = round(metric(m1, "vllm:num_requests_running"))
    gen_tokens = round(dm.get("vllm:generation_tokens_total", 0.0))
    fill_ok = fill_pct is not None and min_fill_pct <= fill_pct <= max_fill_pct
    preempt_ok = preemptions == 0
    ok = all_ok and fill_ok and preempt_ok and not watch.tripped
    flags = []
    if not all_ok:
        flags.append("SOAK_REQ_FAIL")
    if not fill_ok:
        flags.append("SOAK_FILL_OUT_OF_RANGE")
    if not preempt_ok:
        flags.append("PREEMPT")
    summary = {
        "concurrency": concurrency, "context_tokens": context_tokens,
        "requests_ok": sum(1 for r in rows if r["ok"]), "requests": len(rows),
        "total_prompt_tokens": total_prompt, "pool_tokens_fp8": pool_tokens,
        "kv_fill_pct": fill_pct, "min_fill_pct": min_fill_pct, "max_fill_pct": max_fill_pct,
        "preemptions": preemptions, "requests_running_after": requests_running_after,
        "generation_tokens": gen_tokens, "wall_s": round(wall, 1),
    }
    return {
        "ok": ok, "rows": rows, "gates": {
            "soak_retrieval": all_ok, "soak_fill": fill_ok, "soak_preemptions": preempt_ok,
            "soak_memory": not watch.tripped,
        }, "flags": flags, "summary": summary,
    }


def _parity_record(r):
    token_ids = r.get("token_ids") or []
    return {
        "content": r["content"],
        "content_sha256": sha256_text(r["content"]),
        "tool_calls": r["tool_calls"],
        "finish": r["finish"],
        "completion_tokens": r["completion_tokens"],
        "prompt_tokens": r["prompt_tokens"],
        "reasoning_sha256": sha256_text(r["reasoning"]),
        "token_ids": token_ids,
        "token_ids_sha256": sha256_text(json.dumps(token_ids)) if token_ids else None,
        "prompt_token_ids_sha256": (
            sha256_text(json.dumps(r.get("prompt_token_ids") or []))
            if r.get("prompt_token_ids") else None
        ),
    }


def _compare_parity(cur, ref):
    diffs = []
    if cur.get("content") != ref.get("content"):
        diffs.append("content")
    if cur.get("tool_calls") != ref.get("tool_calls"):
        diffs.append("tool_calls")
    if cur.get("finish") != ref.get("finish"):
        diffs.append("finish")
    if cur.get("completion_tokens") != ref.get("completion_tokens"):
        diffs.append("completion_tokens")
    if cur.get("reasoning_sha256") != ref.get("reasoning_sha256"):
        diffs.append("reasoning")
    if cur.get("token_ids_sha256") or ref.get("token_ids_sha256"):
        if cur.get("token_ids_sha256") != ref.get("token_ids_sha256"):
            diffs.append("token_ids")
    if cur.get("prompt_tokens") != ref.get("prompt_tokens"):
        diffs.append("prompt_tokens")
    return diffs


def run_parity(cfg, srv, suite, watch, abort_event, capture_ref=None, ref_override=None):
    c = cfg.get("parity") or {}
    prompt_sets = c.get("prompt_sets", [c.get("prompt_set", "gold_prompts")])
    if isinstance(prompt_sets, str):
        prompt_sets = [prompt_sets]
    prompts = []
    for ps in prompt_sets:
        prompts.extend(select_prompts(suite, ps))
    temp = c.get("temperature", 0.0)
    seed = c.get("seed", cfg.get("seed", 1234))
    repeats = max(1, int(c.get("repeats", 1)))
    salt_requests = bool(c.get("salt_requests", False))
    capture_token_ids = bool(c.get("capture_token_ids", False))
    rows = []
    current = {}
    repeat_mismatches = []
    repeats_exact = 0
    for entry in prompts:
        if abort_event.is_set():
            break
        messages = build_prompt_messages(entry, suite)
        tools = resolve_tools(entry, suite)
        max_tokens = int(c.get("max_tokens_override") or entry.get("max_tokens", 128))
        run_recs = []
        run_raw = []
        for rep in range(repeats):
            if abort_event.is_set():
                break
            extra = {"seed": int(seed)}
            if salt_requests:
                extra["cache_salt"] = uuid.uuid4().hex
            m0 = srv.metrics()
            if capture_token_ids:
                r = srv.chat_full(messages, max_tokens, temperature=temp,
                                  extra=extra, tools=tools)
            else:
                r = srv.chat(messages, max_tokens, temperature=temp,
                             extra=extra, tools=tools, abort_event=abort_event)
            m1 = srv.metrics()
            dm = delta_metrics(m0, m1)
            rec = _parity_record(r)
            rec["error"] = r["error"]
            rec["ttft_s"] = round(r["ttft"], 3)
            rec["accept_len"] = spec_stats(dm, int(cfg.get("spec_k", DEFAULT_SPEC_K)),
                                           r["completion_tokens"] or 0, r["decode_time"])["accept_len"]
            run_recs.append(rec)
            run_raw.append(r)
        r = run_raw[0] if run_raw else {"error": "aborted"}
        rec = run_recs[0] if run_recs else _parity_record(r)
        rep_ok = len(run_recs) == repeats
        for i in range(1, len(run_recs)):
            diffs = _compare_parity(run_recs[i], run_recs[0])
            if diffs:
                rep_ok = False
                first_div = None
                if "token_ids" in diffs:
                    a_ids = run_recs[0].get("token_ids") or []
                    b_ids = run_recs[i].get("token_ids") or []
                    j = next((k for k, (x, y) in enumerate(zip(a_ids, b_ids)) if x != y),
                             min(len(a_ids), len(b_ids)))
                    first_div = {"index": j,
                                 "tokens": [a_ids[j] if j < len(a_ids) else None,
                                            b_ids[j] if j < len(b_ids) else None],
                                 "lengths": [len(a_ids), len(b_ids)]}
                repeat_mismatches.append({
                    "id": entry.get("id"), "run": i, "diff": diffs,
                    "first_divergence": first_div,
                })
        if rep_ok:
            repeats_exact += 1
        current[entry.get("id")] = rec
        rows.append({
            "id": entry.get("id"), "category": entry.get("category"), "ok": r["error"] is None,
            "content_sha256": rec["content_sha256"], "completion_tokens": r["completion_tokens"],
            "token_ids_sha256": rec.get("token_ids_sha256"),
            "finish": r["finish"], "tool_calls": len(r["tool_calls"]),
            "ttft_s": rec["ttft_s"], "error": r["error"],
            "repeats": len(run_recs), "repeat_exact": rep_ok,
        })
        log(f"PARITY {entry.get('id')}: {'captured' if capture_ref else 'ran'} "
            f"ct={r['completion_tokens']} rep={len(run_recs)}/{repeats} "
            f"exact={rep_ok} sha={rec['content_sha256'][:12]}")
    repeats_ok = (repeats == 1 and not repeat_mismatches) or (
        repeats_exact == len(prompts) and not repeat_mismatches and len(prompts) > 0)
    ref_path = capture_ref or ref_override or (resolve_path(c["reference"]) if c.get("reference") else None)
    capture = bool(capture_ref)
    if capture:
        payload = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "base_url": srv.base, "model": srv.model, "temperature": temp, "seed": seed,
            "reasoning_effort": cfg.get("reasoning_effort", DEFAULT_REASONING_EFFORT),
            "repeats": repeats, "capture_token_ids": capture_token_ids,
            "prompts": current,
        }
        os.makedirs(os.path.dirname(os.path.abspath(ref_path)), exist_ok=True)
        with open(ref_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        ok = bool(current) and all(r["ok"] for r in rows) and repeats_ok
        gates = {"parity_captured": ok, "parity_repeats": repeats_ok}
        flags = [] if ok else ["PARITY_REQ_FAIL"]
        if not repeats_ok:
            flags.append("PARITY_REPEAT_MISMATCH")
        summary = {"mode": "capture", "reference": ref_path, "captured": len(current),
                   "prompts": len(prompts),
                   "repeats": repeats, "repeat_exact_prompts": repeats_exact,
                   "repeat_mismatches": repeat_mismatches[:20]}
    else:
        if not ref_path or not os.path.exists(ref_path):
            ok = False
            gates = {"parity": False, "parity_repeats": repeats_ok}
            flags = ["NO_PARITY_REFERENCE"]
            if not repeats_ok:
                flags.append("PARITY_REPEAT_MISMATCH")
            summary = {
                "mode": "compare", "reference": ref_path, "captured": len(current),
                "prompts": len(prompts),
                "repeats": repeats, "repeat_exact_prompts": repeats_exact,
                "repeat_mismatches": repeat_mismatches[:20],
                "note": "capture a greedy reference first with --capture-ref results/greedy_ref.json",
            }
            log("PARITY no reference file:", ref_path)
        else:
            with open(ref_path, "r", encoding="utf-8") as f:
                ref = json.load(f)
            ref_prompts = ref.get("prompts", ref if isinstance(ref, dict) else {})
            matched = 0
            mismatches = []
            for pid, rec in current.items():
                rref = ref_prompts.get(pid)
                if rref is None:
                    mismatches.append({"id": pid, "diff": ["missing_in_reference"]})
                    continue
                diffs = _compare_parity(rec, rref)
                if diffs:
                    mismatches.append({"id": pid, "diff": diffs,
                                       "current_sha": rec["content_sha256"],
                                       "ref_sha": rref.get("content_sha256")})
                else:
                    matched += 1
            for pid in ref_prompts:
                if pid not in current:
                    mismatches.append({"id": pid, "diff": ["missing_in_current"]})
            ok = matched == len(current) and not mismatches and bool(current)
            gates = {"parity": ok, "parity_repeats": repeats_ok}
            flags = [] if ok else ["PARITY_MISMATCH"]
            if not repeats_ok:
                flags.append("PARITY_REPEAT_MISMATCH")
            summary = {
                "mode": "compare", "reference": ref_path, "matched": matched,
                "total": len(current), "mismatches": mismatches[:20],
                "prompts": len(prompts),
                "repeats": repeats, "repeat_exact_prompts": repeats_exact,
                "repeat_mismatches": repeat_mismatches[:20],
            }
            log(f"PARITY compare: {matched}/{len(current)} exact matches; "
                f"repeat exact {repeats_exact}/{len(prompts)}")
    ok = ok and repeats_ok and all(r["ok"] for r in rows)
    return {"ok": ok, "rows": rows, "gates": gates, "flags": flags, "summary": summary,
            "current": current if not capture else None}


def run_quirks(cfg, srv, suite, watch, abort_event):
    """Probe Muse vLLM request quirks; only the low-effort contract is a hard gate."""
    def base_body(messages, **kw):
        body = {
            "model": srv.model,
            "messages": messages,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "reasoning_effort": "low",
            "max_tokens": 512,
        }
        body.update(kw)
        return body

    probes = []
    # 1. low effort works, reasoning is separated and usage.reasoning_tokens is the known 0
    code, r, dt = srv.post_json(base_body([{"role": "user", "content": "What is 17 * 23?"}]))
    msg = (r.get("choices") or [{}])[0].get("message", {}) if isinstance(r, dict) else {}
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    usage = r.get("usage", {}) if isinstance(r, dict) else {}
    low_ok = code == 200 and bool(msg.get("content") or reasoning)
    probes.append({
        "probe": "reasoning_effort low", "http": code, "seconds": round(dt, 2),
        "content_chars": len(msg.get("content") or ""), "reasoning_chars": len(reasoning),
        "reasoning_field": "reasoning" if msg.get("reasoning") else (
            "reasoning_content" if msg.get("reasoning_content") else None),
        "completion_tokens": usage.get("completion_tokens"),
        "usage_reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "ok": low_ok,
    })
    # 2. invalid efforts should be rejected with 400 on this server
    for eff in ("none", "minimal", "LOW"):
        code, r, dt = srv.post_json(base_body([{"role": "user", "content": "What is 17 * 23?"}],
                                              reasoning_effort=eff, max_tokens=2048))
        err = r.get("error", r) if isinstance(r, dict) else str(r)[:200]
        probes.append({
            "probe": f"reasoning_effort {eff}", "http": code, "seconds": round(dt, 2),
            "expected_http": 400, "ok": code == 400, "error": str(err)[:240],
        })
    # 3. enable_thinking=false is ignored (still reasons); informational
    code, r, dt = srv.post_json(base_body(
        [{"role": "user", "content": "What is 17 * 23?"}],
        chat_template_kwargs={"enable_thinking": False}, max_tokens=2048))
    msg = (r.get("choices") or [{}])[0].get("message", {}) if isinstance(r, dict) else {}
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    probes.append({
        "probe": "enable_thinking false ignored", "http": code, "seconds": round(dt, 2),
        "reasoning_chars": len(reasoning),
        "ok": code == 200, "known_behavior": "still reasons; use reasoning_effort=low",
    })
    # 4. response_format json_object not enforced (informational, known quirk)
    order = ("Order #A-7731 was placed by Jordan Ellis (jordan.ellis@example.com) on 2026-12-02. "
             "Items: 2x USB-C cable at $9.99 each, 1x 65W charger at $34.50. "
             "Customer asked for gift wrap.")
    code, r, dt = srv.post_json(base_body(
        [{"role": "user", "content": "Extract the order details.\n\n" + order}],
        response_format={"type": "json_object"}))
    msg = (r.get("choices") or [{}])[0].get("message", {}) if isinstance(r, dict) else {}
    txt = (msg.get("content") or "").strip()
    parses_json = True
    try:
        json.loads(txt)
    except Exception:
        parses_json = False
    probes.append({
        "probe": "response_format json_object not enforced",
        "http": code, "seconds": round(dt, 2), "content_parses_as_json": parses_json,
        "ok": code == 200, "known_behavior": "ask for JSON in the prompt and strip fences",
    })
    # 5. tool_choice none not enforced (informational, known quirk)
    defs = suite.get("tool_defs", {})
    weather = defs.get("get_weather")
    if weather:
        code, r, dt = srv.post_json(base_body(
            [{"role": "user", "content": "What's the weather in Atlanta?"}],
            tools=[weather], tool_choice="none"))
        msg = (r.get("choices") or [{}])[0].get("message", {}) if isinstance(r, dict) else {}
        tcs = msg.get("tool_calls") or []
        probes.append({
            "probe": "tool_choice none not enforced", "http": code, "seconds": round(dt, 2),
            "tool_calls": len(tcs), "ok": code == 200,
            "known_behavior": "remove tools instead of tool_choice=none",
        })
    hard_ok = all(p["ok"] for p in probes if p["probe"].startswith("reasoning_effort"))
    return {
        "ok": hard_ok, "rows": probes,
        "gates": {"reasoning_effort_contract": hard_ok},
        "flags": [] if hard_ok else ["QUIRK_CONTRACT_FAIL"],
        "summary": {"probes": len(probes), "hard_ok": hard_ok},
    }


# ------------------------------------------------------------------ orchestration
SECTION_ORDER = ["c1", "long_realistic", "capacity", "prefill", "needles", "soak", "parity", "quirks"]
SECTION_RUNNERS = {
    "c1": run_c1,
    "long_realistic": run_long_realistic,
    "capacity": run_capacity,
    "prefill": run_prefill,
    "needles": run_needles,
    "soak": run_soak,
    "parity": run_parity,
    "quirks": run_quirks,
}


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_config(cfg_path, only=None, capture_ref=None, ref=None):
    cfg = load_config(cfg_path)
    suite = load_prompt_suite(cfg, cfg_path)
    sections = []
    for s in SECTION_ORDER:
        if s not in cfg:
            continue
        if only and s not in only:
            continue
        sec = cfg[s]
        if isinstance(sec, dict) and sec.get("enabled") is False:
            continue
        sections.append(s)
    problems = []
    if not os.path.exists(resolve_path(cfg.get("prompt_suite", ""), cfg_path)) and cfg.get("prompt_suite"):
        problems.append(f"prompt_suite missing: {cfg.get('prompt_suite')}")
    if suite:
        for s in sections:
            if s in ("c1", "long_realistic", "parity", "quirks"):
                pass
            if s == "capacity":
                for w in cfg["capacity"].get("workloads", []):
                    if w not in suite.get("workloads", {}):
                        problems.append(f"capacity workload missing: {w}")
    if "parity" in sections:
        # parity needs either capture or an existing reference; report rather than fail validate
        pass
    return cfg, suite, sections, problems


def run_config(cfg_path, only=None, out_path=None, capture_ref=None, ref=None,
               dry_run=False, no_fail=False):
    cfg, suite, sections, problems = validate_config(cfg_path, only, capture_ref, ref)
    if problems:
        sys.exit("config validation failed:\n  " + "\n  ".join(problems))
    log(f"config={cfg.get('name', os.path.basename(cfg_path))} base_url={cfg.get('base_url', DEFAULT_BASE_URL)} "
        f"model={cfg.get('model', DEFAULT_MODEL)} sections={','.join(sections)}")
    if dry_run:
        for s in sections:
            sec = cfg[s]
            if s == "capacity":
                levels = [x.get("concurrency") for x in sec.get("levels", [])]
                log(f"  {s}: levels={levels} workloads={sec.get('workloads')}")
            elif s == "prefill":
                log(f"  {s}: lengths={sec.get('lengths')} cached={sec.get('cached_lengths')}")
            elif s == "needles":
                log(f"  {s}: lengths={sec.get('lengths')}")
            elif s == "soak":
                log(f"  {s}: {sec.get('concurrency')} x {sec.get('context_tokens')} tokens")
            elif s == "c1":
                log(f"  {s}: prompt_set={sec.get('prompt_set', 'short_prompts')} reps={sec.get('reps', 1)}")
            elif s == "long_realistic":
                log(f"  {s}: prompt_set={sec.get('prompt_set', 'long_prompts')}")
            elif s == "parity":
                log(f"  {s}: prompt_sets={sec.get('prompt_sets', [sec.get('prompt_set', 'gold_prompts')])} "
                    f"reference={ref or sec.get('reference')} capture={bool(capture_ref)}")
            else:
                log(f"  {s}: {json.dumps(sec)[:160]}")
        return {"ok": True, "dry_run": True, "sections": sections}

    if cfg.get("require_ac") and not on_ac():
        sys.exit("refusing to run on battery (require_ac)")
    srv = Server(cfg)
    if not srv.healthy():
        ids = srv.model_ids()
        sys.exit(f"server not healthy at {srv.base} (model ids: {ids}); this harness never starts the server")
    log(f"server healthy: {srv.model} at {srv.base}")

    abort_event = threading.Event()
    mcfg = dict(cfg.get("memory") or {})
    if mcfg.get("probe"):
        probe = list(mcfg["probe"])
        for i, tok in enumerate(probe):
            if isinstance(tok, str) and ("/" in tok or tok.endswith(".sh")):
                rp = resolve_path(tok, cfg_path)
                if os.path.exists(rp):
                    probe[i] = rp
        mcfg["probe"] = probe
    watch = MemWatch(mcfg, lambda b: abort_event.set())
    if mcfg.get("probe"):
        watch.start()

    t_begin = time.time()
    results = {}
    flags = []
    gates = {}
    ok_all = True
    for s in sections:
        if abort_event.is_set():
            flags.append("MEM_CAP")
            ok_all = False
            break
        fn = SECTION_RUNNERS[s]
        log(f"=== section {s} ===")
        sec = cfg.get(s) or {}
        if isinstance(sec, dict) and sec.get("enabled") is False:
            continue
        try:
            if s == "parity":
                res = fn(cfg, srv, suite, watch, abort_event,
                         capture_ref=capture_ref, ref_override=ref)
            else:
                res = fn(cfg, srv, suite, watch, abort_event)
        except Exception as e:  # noqa
            res = {"ok": False, "rows": [], "gates": {s: False},
                   "flags": [f"{s.upper()}_EXCEPTION"], "error": repr(e),
                   "summary": {"error": repr(e)}}
            log(f"section {s} exception: {e!r}")
        results[s] = res
        ok_all = ok_all and bool(res.get("ok"))
        flags.extend(res.get("flags", []))
        gates.update({k if k.startswith(s) or s in k else f"{s}.{k}": v
                      for k, v in res.get("gates", {}).items()})

    watch.stop_event.set()
    if mcfg.get("probe") and watch.is_alive():
        watch.join(timeout=3)
    if watch.tripped:
        flags.append("MEM_CAP")
        ok_all = False
    flags = sorted(set(flags))
    elapsed = time.time() - t_begin

    mem_peak_gib = round(watch.peak / 2**30, 2) if watch.peak else None
    total_gib = mcfg.get("total_gib", 121.63)
    summary = {
        "name": cfg.get("name", os.path.basename(cfg_path)),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": os.path.abspath(cfg_path),
        "base_url": srv.base,
        "model": srv.model,
        "reasoning_effort": srv.extra_body.get("reasoning_effort"),
        "ok": bool(ok_all),
        "flags": flags,
        "gates": gates,
        "elapsed_s": round(elapsed, 1),
        "mem_peak_gib": mem_peak_gib,
        "mem_available_min_gib": round(total_gib - mem_peak_gib, 2) if mem_peak_gib is not None else None,
        "mem_cap_gib": mcfg.get("cap_gib"),
        "sections": results,
    }
    # flatten common fields for bench.py-style `show` and ledger grep
    flat = {}
    if "c1" in results and results["c1"].get("summary"):
        cs = results["c1"]["summary"]
        flat["c1_decode"] = cs.get("median_tps")
        flat["c1_ms_step"] = cs.get("median_ms_step")
        flat["c1_accept_len"] = cs.get("median_accept_len")
        flat["c1_ttft_median_s"] = cs.get("median_ttft_s")
    if "capacity" in results:
        for row in results["capacity"].get("rows", []):
            key = f"c{row['conc']}_{row['workload']}"
            flat[f"{key}_aggregate"] = row.get("aggregate_tps")
            flat[f"{key}_per_stream"] = row.get("per_stream_tps_median")
            flat[f"{key}_ttft_s"] = row.get("ttft_median_s")
            flat[f"{key}_errors"] = row.get("error_count")
    if "prefill" in results:
        for row in results["prefill"].get("rows", []):
            if row.get("cached"):
                flat[f"prefill_cached_{row['length']}_ttft_s"] = row.get("ttft_s")
            else:
                flat[f"prefill_{row['length']}"] = row.get("prefill_tps")
                flat[f"prefill_{row['length']}_ttft_s"] = row.get("ttft_s")
    if "needles" in results and results["needles"].get("summary"):
        flat["needles_pass"] = f"{results['needles']['summary'].get('pass')}/{results['needles']['summary'].get('n')}"
    if "soak" in results and results["soak"].get("summary"):
        ss = results["soak"]["summary"]
        flat["soak_fill_pct"] = ss.get("kv_fill_pct")
        flat["soak_ok"] = f"{ss.get('requests_ok')}/{ss.get('requests')}"
    if "parity" in results and results["parity"].get("summary"):
        ps = results["parity"]["summary"]
        flat["parity"] = f"{ps.get('matched', ps.get('captured'))}/{ps.get('total', ps.get('captured'))}"
        flat["parity_repeats_exact"] = f"{ps.get('repeat_exact_prompts')}/{ps.get('prompts')}"
    summary["flat"] = flat

    # resolve output path
    results_dir = resolve_path(cfg.get("results_dir", "results"), cfg_path)
    os.makedirs(results_dir, exist_ok=True)
    if out_path:
        out = os.path.abspath(out_path)
    else:
        out = os.path.join(results_dir, f"{summary['name']}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    ledger_path = resolve_path(cfg.get("ledger", DEFAULT_LEDGER), cfg_path)
    ledger_row = {
        "name": summary["name"], "time": summary["time"], "ok": summary["ok"],
        "flags": summary["flags"], "elapsed_s": summary["elapsed_s"],
        "mem_peak_gib": summary["mem_peak_gib"],
        "mem_available_min_gib": summary["mem_available_min_gib"],
        "result_path": out, **flat,
    }
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ledger_row) + "\n")
    print(json.dumps(ledger_row, indent=1))
    log(f"wrote {out} and appended {ledger_path}")
    if not ok_all and not no_fail:
        sys.exit(1)
    return summary


def show(path):
    path = path or resolve_path(DEFAULT_LEDGER)
    if not os.path.exists(path):
        sys.exit(f"ledger not found: {path}")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        print("ledger is empty")
        return
    cap_cols = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre_cols = sorted({k for d in rows for k in d if k.startswith("prefill_") and k.endswith("_ttft_s")})
    cols = ["c1_decode", "c1_ms_step", *cap_cols, "needles_pass", "soak_fill_pct", "parity",
            "mem_peak_gib", "mem_available_min_gib"]
    print("name".ljust(28) + "".join(k[:16].rjust(18) for k in cols) + "  ok  flags")
    for d in rows:
        print(d.get("name", "-")[:28].ljust(28)
              + "".join(str(d.get(k, d.get("flat", {}).get(k, "-")))[:16].rjust(18) for k in cols)
              + f"  {str(d.get('ok', '-')):5s}  {','.join(d.get('flags', []))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run a config against an existing server")
    r.add_argument("config")
    r.add_argument("--only", default="", help="comma-separated sections: " + ",".join(SECTION_ORDER))
    r.add_argument("--out", default="")
    r.add_argument("--capture-ref", default="", help="write greedy parity reference to this path")
    r.add_argument("--ref", default="", help="compare greedy parity against this reference")
    r.add_argument("--dry-run", action="store_true", help="validate and print plan without contacting server")
    r.add_argument("--no-fail", action="store_true", help="exit 0 even if gates fail")
    v = sub.add_parser("validate", help="validate config and prompt suite")
    v.add_argument("config")
    v.add_argument("--only", default="")
    s = sub.add_parser("show", help="show ledger table")
    s.add_argument("ledger", nargs="?", default="")
    a = ap.parse_args()
    if not a.cmd:
        ap.print_help()
        sys.exit(2)
    if a.cmd == "show":
        show(a.ledger)
    elif a.cmd == "validate":
        cfg, suite, sections, problems = validate_config(
            a.config, [x for x in a.only.split(",") if x] or None
        )
        print(json.dumps({"ok": not problems, "problems": problems, "sections": sections}, indent=1))
        if problems:
            sys.exit(1)
    else:
        only = [x for x in a.only.split(",") if x] if a.only else None
        run_config(a.config, only=only, out_path=a.out or None,
                   capture_ref=a.capture_ref or None, ref=a.ref or None,
                   dry_run=a.dry_run, no_fail=a.no_fail)


if __name__ == "__main__":
    main()
