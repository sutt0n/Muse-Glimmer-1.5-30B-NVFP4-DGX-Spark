#!/usr/bin/env python3
"""First-divergence margin analysis for a parity-determinism run.

Given a parity result JSON (with captured `current` prompts) and a greedy reference,
replays each mismatching prompt against the live server and records the decode-path
top-20 logprob distribution at the first divergent token position.  Run once on the
candidate server (`--expect candidate`) and again on the reference server
(`--expect reference`) to obtain both sides of the tie-divergence policy.
"""
import argparse
import json
import os
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_muse as bm
import determinism_probe as dp


def load_prompts(cfg, cfg_path):
    suite_path = bm.resolve_path(cfg.get("prompt_suite", "prompts/muse_prompts.json"), cfg_path)
    with open(suite_path, "r", encoding="utf-8") as f:
        suite = json.load(f)
    parity_cfg = cfg.get("parity") or {}
    prompt_sets = parity_cfg.get("prompt_sets", [parity_cfg.get("prompt_set", "gold_prompts")])
    if isinstance(prompt_sets, str):
        prompt_sets = [prompt_sets]
    out = {}
    order = []
    for ps in prompt_sets:
        for entry in bm.select_prompts(suite, ps):
            out[entry.get("id")] = entry
            order.append(entry.get("id"))
    return suite, out, order


def margin_summary(entry):
    m = dp.margin_from_entry(entry)
    if not m:
        return None, []
    norm = dp._norm_lp_entry(entry)
    top20 = sorted(norm.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    return m, [{"id": tid, "logprob": lp} for tid, lp in top20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--parity", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--expect", choices=["candidate", "reference"], default="candidate")
    args = ap.parse_args()

    cfg_path = bm.resolve_path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(bm.resolve_path(args.parity), "r", encoding="utf-8") as f:
        parity_res = json.load(f)
    with open(bm.resolve_path(args.ref), "r", encoding="utf-8") as f:
        ref_doc = json.load(f)
    ref_prompts = ref_doc.get("prompts", ref_doc)
    current = ((parity_res.get("sections") or {}).get("parity") or {}).get("current") or {}
    if not current:
        sys.exit("parity result has no captured current prompts (was it a capture run?)")

    suite, entries, order = load_prompts(cfg, cfg_path)
    srv = bm.Server(cfg)
    if not srv.healthy():
        sys.exit(f"server not healthy at {srv.base}")
    p = cfg.get("parity") or {}
    temp = p.get("temperature", 0.0)
    seed = int(p.get("seed", cfg.get("seed", 1234)))
    max_tokens_override = p.get("max_tokens_override")

    rows = []
    matches = 0
    mismatches = 0
    errors = 0
    for pid in order:
        cur = current.get(pid)
        ref = ref_prompts.get(pid)
        if cur is None or ref is None:
            rows.append({"id": pid, "error": "missing_in_parity_or_reference"})
            errors += 1
            continue
        diffs = bm._compare_parity(cur, ref)
        cids = cur.get("token_ids") or []
        rids = ref.get("token_ids") or []
        match = not diffs
        if match:
            matches += 1
            rows.append({"id": pid, "match": True, "cur_len": len(cids), "ref_len": len(rids)})
            continue
        mismatches += 1
        j = next((i for i, (x, y) in enumerate(zip(cids, rids)) if x != y),
                 min(len(cids), len(rids)))
        cur_tok = cids[j] if j < len(cids) else None
        ref_tok = rids[j] if j < len(rids) else None
        expected_seq = cids if args.expect == "candidate" else rids
        expected_tok = cur_tok if args.expect == "candidate" else ref_tok
        row = {
            "id": pid,
            "match": False,
            "diff": diffs,
            "cur_len": len(cids),
            "ref_len": len(rids),
            "first_divergence_index": j,
            "cur_token_id": cur_tok,
            "ref_token_id": ref_tok,
            "margin_expect": args.expect,
            "error": None,
        }
        if expected_tok is None:
            row["margin"] = None
            row["note"] = "divergence at end of sequence; no token to score"
            rows.append(row)
            continue
        entry_prompt = entries.get(pid) or {}
        messages = bm.build_prompt_messages(entry_prompt, suite)
        tools = bm.resolve_tools(entry_prompt, suite)
        max_tokens = int(max_tokens_override or entry_prompt.get("max_tokens", 128))
        extra = {"seed": seed, "cache_salt": uuid.uuid4().hex}
        r = srv.chat_full(messages, max_tokens, temperature=temp, extra=extra, tools=tools)
        ids = r.get("token_ids") or []
        lps = r.get("logprobs") or []
        row["error"] = r.get("error")
        row["replay_len"] = len(ids)
        row["replay_token_ids_exact"] = ids == expected_seq
        row["replay_token_at_j"] = ids[j] if j < len(ids) else None
        row["logprobs_len"] = len(lps)
        if r.get("error") or j >= len(lps):
            row["margin"] = None
            if not r.get("error"):
                row["error"] = f"missing logprobs at index {j}"
            errors += 1
            rows.append(row)
            continue
        m, top20 = margin_summary(lps[j])
        row["margin"] = m
        row["top20"] = top20
        row["top1_is_cur_token"] = bool(m and m.get("top1_id") == cur_tok)
        row["top1_is_ref_token"] = bool(m and m.get("top1_id") == ref_tok)
        row["cur_token_in_top20"] = any(x["id"] == cur_tok for x in top20)
        row["ref_token_in_top20"] = any(x["id"] == ref_tok for x in top20)
        top2_ids = [x["id"] for x in top20[:2]]
        row["cur_token_in_top2"] = cur_tok in top2_ids
        row["ref_token_in_top2"] = ref_tok in top2_ids
        if m is not None and m.get("margin") is not None:
            row["margin_le_0125"] = m["margin"] <= 0.125
            # Candidate-side tie evidence only; final tie eligibility needs the
            # reference server's own margin at this position.
            row["tie_side_evidence"] = bool(
                m["margin"] <= 0.125 and ref_tok in top2_ids
                and (m.get("top1_id") in (cur_tok, ref_tok))
            )
        rows.append(row)

    payload = {
        "base_url": srv.base,
        "candidate": args.label or cfg.get("name"),
        "parity_result": args.parity,
        "reference": args.ref,
        "expect": args.expect,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": {
            "prompts": matches + mismatches + errors,
            "matches": matches,
            "mismatches": mismatches,
            "errors": errors,
            "margins_measured": sum(1 for r in rows if r.get("margin")),
            "tie_side_evidence": sum(1 for r in rows if r.get("tie_side_evidence")),
        },
        "rows": rows,
    }
    out_path = bm.resolve_path(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(json.dumps(payload["summary"], indent=1))
    for r in rows:
        if not r.get("match"):
            m = r.get("margin") or {}
            print(json.dumps({
                "id": r["id"], "j": r.get("first_divergence_index"),
                "cur_tok": r.get("cur_token_id"), "ref_tok": r.get("ref_token_id"),
                "top1": m.get("top1_id"), "top2": m.get("top2_id"),
                "margin": m.get("margin"), "replay_exact": r.get("replay_token_ids_exact"),
                "tie_side": r.get("tie_side_evidence"),
            }))


if __name__ == "__main__":
    main()
