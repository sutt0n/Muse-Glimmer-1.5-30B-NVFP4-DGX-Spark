#!/usr/bin/env python3
"""Repeat-determinism and first-divergence logprob probe for Muse Glimmer.

Modes:
  repeat --runs 10 --prompt-set gold_prompts,long_prompts --out results/determinism_repeat.json
  score  --prefix-file prefix.json --reps 5

`repeat` sends non-streaming /v1/chat/completions requests at temperature=0 with a
fixed seed, unique cache_salt per repeat, raw token IDs (`return_token_ids`,
`return_tokens_as_token_ids`) and top-20 logprobs, then reports exact token-sequence
equality per prompt plus first-divergence token IDs and top-1/top-2 logprob margins.

`score` teacher-forces an exact prefix through /v1/completions (`prompt_logprobs`,
`add_special_tokens:false`) to compare prefill-path distributions at the divergence
point. The prefix file may be a raw list of token IDs or a dict with
`prefix_token_ids` and optional `candidates` (each candidate is appended to the
prefix so the last prompt_logprobs entry is the distribution at that position).
"""
import argparse
import json
import os
import sys
import time
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_muse as bm

BASE = os.environ.get("MUSE_BASE_URL", bm.DEFAULT_BASE_URL)
MODEL = os.environ.get("MUSE_MODEL", bm.DEFAULT_MODEL)
SEED = 20261219


def post(base, path, body, timeout=1800):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def _tid(entry):
    tok = entry.get("token") or ""
    if isinstance(tok, str) and tok.startswith("token_id:"):
        return int(tok.split(":", 1)[1])
    if entry.get("token_id") is not None:
        return int(entry["token_id"])
    return None


def _plp_values(plp_entry):
    """Normalize a prompt_logprobs entry ({token_id_str: {logprob: ...}}) to [(id, lp)]."""
    vals = []
    if not isinstance(plp_entry, dict):
        return vals
    for k, v in plp_entry.items():
        try:
            tid = int(k)
        except (TypeError, ValueError):
            tid = _tid(v) if isinstance(v, dict) else None
            if tid is None:
                continue
        lp = v.get("logprob") if isinstance(v, dict) else v
        if lp is None:
            continue
        vals.append((int(tid), float(lp)))
    return vals


def margin_from_entry(entry):
    if not entry:
        return None
    vals = []
    if _tid(entry) is not None and entry.get("logprob") is not None:
        vals.append((_tid(entry), float(entry["logprob"])))
    for alt in entry.get("top_logprobs") or []:
        tid = _tid(alt)
        if tid is not None and alt.get("logprob") is not None:
            vals.append((tid, float(alt["logprob"])))
    d = {}
    for tid, lp in vals:
        d[tid] = max(lp, d.get(tid, -1e30))
    ordered = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
    if not ordered:
        return None
    if len(ordered) < 2:
        return {"top1_id": ordered[0][0], "top1_lp": ordered[0][1],
                "top2_id": None, "top2_lp": None, "margin": None}
    return {"top1_id": ordered[0][0], "top1_lp": ordered[0][1],
            "top2_id": ordered[1][0], "top2_lp": ordered[1][1],
            "margin": ordered[0][1] - ordered[1][1]}


def _norm_lp_entry(entry):
    """Return {token_id: logprob} for a chat logprobs content entry (top-20 + chosen)."""
    out = {}
    if not entry:
        return out
    tid = _tid(entry)
    if tid is not None and entry.get("logprob") is not None:
        out[tid] = max(float(entry["logprob"]), out.get(tid, -1e30))
    for alt in entry.get("top_logprobs") or []:
        atid = _tid(alt)
        if atid is not None and alt.get("logprob") is not None:
            out[atid] = max(float(alt["logprob"]), out.get(atid, -1e30))
    return out


def logprob_diffs(runs):
    """Max abs logprob delta vs run 0 over matched token positions and top-20 keys."""
    if len(runs) < 2:
        return None
    base_lp = runs[0].get("logprobs") or []
    max_top1 = 0.0
    max_top20 = 0.0
    n_pos = 0
    for r in runs[1:]:
        lp = r.get("logprobs") or []
        n = min(len(base_lp), len(lp))
        for i in range(n):
            a = _norm_lp_entry(base_lp[i])
            b = _norm_lp_entry(lp[i])
            if not a or not b:
                continue
            n_pos += 1
            if a and b:
                # chosen token is the max-entry token in each; compare on union when present
                for tid in set(a) & set(b):
                    max_top20 = max(max_top20, abs(a[tid] - b[tid]))
            ma = max(a.items(), key=lambda kv: (kv[1], -kv[0]))
            mb = max(b.items(), key=lambda kv: (kv[1], -kv[0]))
            max_top1 = max(max_top1, abs(ma[1] - mb[1]))
    return {"matched_positions": n_pos,
            "top1_max_abs_diff": max_top1,
            "top20_max_abs_diff": max_top20}


def chat_once(base, messages, tools, max_tokens, current_date=None, top_p=None, top_k=None):
    body = {
        "model": MODEL, "messages": messages, "max_tokens": int(max_tokens),
        "temperature": 0.0, "seed": SEED, "stream": False,
        "reasoning_effort": "low", "include_reasoning": True,
        "logprobs": True, "top_logprobs": 20,
        "return_token_ids": True, "return_tokens_as_token_ids": True,
        "cache_salt": uuid.uuid4().hex,
    }
    if current_date:
        body["chat_template_kwargs"] = {"current_date": str(current_date)}
    if top_p is not None:
        body["top_p"] = float(top_p)
    if top_k is not None:
        body["top_k"] = int(top_k)
    if tools:
        body["tools"] = tools
    data = post(base, "/v1/chat/completions", body)
    ch = data["choices"][0]
    msg = ch.get("message") or {}
    lp = ch.get("logprobs") or {}
    content_lp = lp.get("content") or []
    token_ids = ch.get("token_ids")
    if not token_ids:
        token_ids = [_tid(e) for e in content_lp if _tid(e) is not None]
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "prompt_token_ids": data.get("prompt_token_ids") or [],
        "token_ids": token_ids or [],
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "content": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish": ch.get("finish_reason"),
        "usage": usage,
        "reasoning_tokens": details.get("reasoning_tokens"),
        "logprobs": content_lp,
    }


def _extract_prompt_logprobs(data):
    plp = data.get("prompt_logprobs")
    if plp is None:
        chs = data.get("choices") or []
        if chs:
            plp = chs[0].get("prompt_logprobs")
    return plp or []


def score_prefix(base, prefix_ids, reps=3, candidates=None):
    rows = []
    if candidates:
        for cand in candidates:
            prompt_ids = list(prefix_ids) + [int(cand)]
            reps_rows = []
            for _ in range(reps):
                body = {
                    "model": MODEL, "prompt": prompt_ids, "max_tokens": 1,
                    "temperature": 0.0, "seed": SEED, "stream": False,
                    "prompt_logprobs": 20, "add_special_tokens": False,
                    "cache_salt": uuid.uuid4().hex,
                }
                data = post(base, "/v1/completions", body)
                plp = _extract_prompt_logprobs(data)
                last = plp[-1] if plp else None
                vals = sorted(_plp_values(last), key=lambda kv: (-kv[1], kv[0]))
                cand_lp = next((lp for tid, lp in vals if tid == int(cand)), None)
                reps_rows.append({
                    "n": len(vals),
                    "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
                    "candidate": int(cand),
                    "candidate_lp": cand_lp,
                    "candidate_rank": (next((i + 1 for i, (tid, _) in enumerate(vals)
                                             if tid == int(cand)), None)),
                    "top1_id": vals[0][0] if vals else None,
                    "top1_lp": vals[0][1] if vals else None,
                    "top2_id": vals[1][0] if len(vals) > 1 else None,
                    "top2_lp": vals[1][1] if len(vals) > 1 else None,
                    "margin": (vals[0][1] - vals[1][1]) if len(vals) > 1 else None,
                    "top20": vals[:20],
                })
            rows.append({
                "candidate": int(cand),
                "reps": reps,
                "exact_across_reps": all(r["top1_id"] == reps_rows[0]["top1_id"]
                                         and r["top1_lp"] == reps_rows[0]["top1_lp"]
                                         for r in reps_rows[1:]) if reps_rows else None,
                "runs": reps_rows,
            })
        return rows
    # Fallback: raw prefix list, report the distribution for the last prompt token
    # (as in the blueprint Appendix A; this is prompt_logprobs[-1] for the prefix).
    for _ in range(reps):
        body = {
            "model": MODEL, "prompt": list(prefix_ids), "max_tokens": 1,
            "temperature": 0.0, "seed": SEED, "stream": False,
            "prompt_logprobs": 20, "add_special_tokens": False,
            "cache_salt": uuid.uuid4().hex,
        }
        data = post(base, "/v1/completions", body)
        plp = _extract_prompt_logprobs(data)
        last = plp[-1] if plp else None
        vals = sorted(_plp_values(last), key=lambda kv: (-kv[1], kv[0]))
        rows.append({
            "n": len(vals),
            "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
            "top1_id": vals[0][0] if vals else None,
            "top1_lp": vals[0][1] if vals else None,
            "top2_id": vals[1][0] if len(vals) > 1 else None,
            "top2_lp": vals[1][1] if len(vals) > 1 else None,
            "margin": (vals[0][1] - vals[1][1]) if len(vals) > 1 else None,
            "top20": vals[:20],
        })
    return rows


def _write_out(out_path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, out_path)


def run_repeat(args):
    base = args.base_url
    suite_path = args.suite or os.path.join(bm.ROOT, "prompts/muse_prompts.json")
    with open(suite_path, "r", encoding="utf-8") as f:
        suite = json.load(f)
    prompts = []
    for ps in args.prompt_set.split(","):
        prompts.extend(bm.select_prompts(suite, ps))
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = []
    summary = {"prompts": 0, "deterministic_prompts": 0,
               "matched_runs": 0, "total_runs": 0, "unique_sequences_total": 0,
               "all_exact": True}
    for entry in prompts:
        messages = bm.build_prompt_messages(entry, suite)
        tools = bm.resolve_tools(entry, suite)
        max_tokens = int(args.max_tokens or entry.get("max_tokens", 256))
        runs = []
        for _ in range(args.runs):
            try:
                runs.append(chat_once(
                    base, messages, tools, max_tokens,
                    current_date=getattr(args, "current_date", None),
                    top_p=getattr(args, "top_p", None),
                    top_k=getattr(args, "top_k", None),
                ))
            except Exception as e:
                runs.append({"error": repr(e)})
        ok_runs = [r for r in runs if not r.get("error")]
        seqs = [tuple(r.get("token_ids") or []) for r in ok_runs]
        unique = sorted(set(seqs))
        # treat error runs as distinct sequences for determinism accounting
        exact = (not any(r.get("error") for r in runs)) and len(unique) == 1 and len(ok_runs) == len(runs)
        div = None
        if len(unique) > 1:
            base_run = ok_runs[0]
            base_ids = base_run.get("token_ids") or []

            def _first_diff(ids):
                if ids == base_ids:
                    return None
                for i, (x, y) in enumerate(zip(base_ids, ids)):
                    if x != y:
                        return i
                return min(len(base_ids), len(ids))

            run_diffs = [_first_diff(r.get("token_ids") or []) if not r.get("error") else None
                         for r in runs]
            cand = [d for d in run_diffs if d is not None]
            # Common prefix shared by ALL runs: earliest divergence from run 0.
            j = min(cand) if cand else 0
            margins = []
            tokens = []
            for r in runs:
                if r.get("error"):
                    margins.append(None)
                    tokens.append(None)
                    continue
                ids = r.get("token_ids") or []
                tokens.append(ids[j] if j < len(ids) else None)
                lps = r.get("logprobs") or []
                margins.append(margin_from_entry(lps[j]) if j < len(lps) else None)
            pref = (base_run.get("prompt_token_ids") or []) + base_ids[:j]
            div = {
                "index": j,
                "tokens": tokens,
                "margins": margins,
                "run_diff_indices": run_diffs,
                "prefix_len": len(pref),
                "prefix_token_ids": pref,
                "prefix_token_ids_sha256": bm.sha256_text(json.dumps(pref)),
                "base_len": len(base_ids),
                "run_lengths": [len(r.get("token_ids") or []) if not r.get("error") else None
                                for r in runs],
                "differing_run_indices": [
                    i for i, r in enumerate(runs)
                    if (r.get("token_ids") or []) != base_ids
                ],
            }
        if len(ok_runs) >= 2:
            # compare every run against run 0 for max logprob delta
            lpd = logprob_diffs(ok_runs)
        else:
            lpd = None
        row = {
            "id": entry.get("id"), "runs": args.runs,
            "exact_runs": exact,
            "unique_sequences": len(unique) if not any(r.get("error") for r in runs)
                                else len(unique) + sum(1 for r in runs if r.get("error")),
            "completion_tokens": [r.get("usage", {}).get("completion_tokens") for r in runs],
            "reasoning_tokens": [r.get("reasoning_tokens") for r in runs],
            "token_counts": [len(r.get("token_ids") or []) for r in runs],
            "token_sha256": [bm.sha256_text(json.dumps(r.get("token_ids") or [])) for r in runs],
            "token_ids_first": (ok_runs[0].get("token_ids") or []) if ok_runs else [],
            "prompt_tokens": [len(r.get("prompt_token_ids") or []) for r in runs],
            "prompt_token_ids_sha256": [
                bm.sha256_text(json.dumps(r.get("prompt_token_ids") or [])) for r in runs
            ],
            "finish": [r.get("finish") for r in runs],
            "logprob_diffs": lpd,
            "first_divergence": div,
            "errors": [r.get("error") for r in runs if r.get("error")],
        }
        out.append(row)
        summary["prompts"] += 1
        summary["deterministic_prompts"] += 1 if exact else 0
        summary["total_runs"] += args.runs
        summary["matched_runs"] += sum(1 for h in row["token_sha256"]
                                       if h == row["token_sha256"][0]) if ok_runs else 0
        summary["unique_sequences_total"] += row["unique_sequences"]
        summary["all_exact"] = summary["all_exact"] and exact
        print(json.dumps({
            "id": row["id"], "exact_runs": row["exact_runs"],
            "unique_sequences": row["unique_sequences"],
            "token_counts": row["token_counts"],
            "first_divergence": (None if div is None else {
                k: div[k] for k in ("index", "tokens", "margins", "run_diff_indices",
                                    "base_len", "run_lengths")
            }),
            "logprob_diffs": lpd,
            "errors": row["errors"],
        }, ensure_ascii=False), flush=True)
        if args.out:
            _write_out(args.out, {
                "base_url": base, "model": MODEL, "seed": SEED,
                "prompt_set": args.prompt_set, "runs": args.runs,
                "started": started, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "summary": summary, "rows": out,
            })
    payload = {
        "base_url": base, "model": MODEL, "seed": SEED,
        "prompt_set": args.prompt_set, "runs": args.runs,
        "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": summary, "rows": out,
    }
    if args.out:
        _write_out(args.out, payload)
    print("SUMMARY", json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--suite", default=None)
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("repeat")
    r.add_argument("--prompt-set", default="gold_prompts,long_prompts")
    r.add_argument("--runs", type=int, default=10)
    r.add_argument("--max-tokens", type=int, default=None)
    r.add_argument("--current-date", default=None)
    r.add_argument("--top-p", type=float, default=None)
    r.add_argument("--top-k", type=int, default=None)
    r.add_argument("--out", default="results/determinism_repeat.json")
    r.set_defaults(fn=run_repeat)
    s = sub.add_parser("score")
    s.add_argument("--prefix-file", required=True)
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--out", default=None)

    def _score(a):
        obj = json.load(open(a.prefix_file))
        if isinstance(obj, dict):
            prefix = obj.get("prefix_token_ids") or obj.get("prefix") or []
            candidates = obj.get("candidates") or obj.get("tokens")
        else:
            prefix = obj
            candidates = None
        candidates = [c for c in (candidates or []) if c is not None]
        res = score_prefix(a.base_url, prefix, a.reps, candidates or None)
        payload = {
            "prefix_len": len(prefix), "reps": a.reps,
            "candidates": candidates, "rows": res,
            "base_url": a.base_url, "model": MODEL, "seed": SEED,
        }
        text = json.dumps(payload, indent=1)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            open(a.out, "w", encoding="utf-8").write(text)
        print(text)

    s.set_defaults(fn=_score)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
