#!/usr/bin/env python3
"""Run the Layer-3 qualification gates for Muse Glimmer 1.5 on an existing server.

This is a thin orchestrator around scripts/bench_muse.py.  It NEVER starts, stops,
or restarts the server (and never touches Qwen4 on :8014).

  python3 scripts/gate_runner.py --plan configs/gate-all.json --dry-run
  python3 scripts/gate_runner.py --plan configs/gate-all.json
  python3 scripts/gate_runner.py --plan configs/gate-all.json --capture-parity results/greedy_ref_opt5a.json
  python3 scripts/gate_runner.py --plan configs/gate-all.json --include-soak
  setsid nohup python3 scripts/gate_runner.py --plan configs/gate-all.json --include-soak \
      > results/gate-all.log 2>&1 < /dev/null & disown

Stage order is baseline/capacity/prefill/needles/parity then optional long soaks.
Parity stage: on a fresh baseline, pass --capture-parity PATH once to write the
greedy reference; later runs compare exactly against configs/parity-gold.json's
`parity.reference` (or --parity-ref PATH).  Exit code is non-zero if any required
stage fails (or optional soak fails when included).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(HERE, "bench_muse.py")


def load_plan(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_server(base_url, model):
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=15) as r:
            data = json.loads(r.read() or b"{}")
        ids = [m.get("id") for m in data.get("data", [])]
        ok = bool(ids) and (model in ids or not ids)
        return ok, ids
    except Exception as e:
        return False, repr(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="configs/gate-all.json")
    ap.add_argument("--only", default="", help="comma-separated stage names")
    ap.add_argument("--include-soak", action="store_true", help="also run soak_stages (long!)")
    ap.add_argument("--continue-on-fail", action="store_true")
    ap.add_argument("--capture-parity", default="", help="capture greedy parity reference to this path")
    ap.add_argument("--parity-ref", default="", help="compare greedy parity against this reference path")
    ap.add_argument("--dry-run", action="store_true", help="print commands without contacting server")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    plan_path = a.plan if os.path.isabs(a.plan) else os.path.join(ROOT, a.plan)
    if not os.path.exists(plan_path):
        sys.exit(f"plan not found: {plan_path}")
    plan = load_plan(plan_path)
    base_url = plan.get("base_url", "http://127.0.0.1:8806")
    model = plan.get("model", "muse-glimmer-1.5-30b")
    stages = list(plan.get("stages", []))
    if a.include_soak:
        stages.extend(plan.get("soak_stages", []))
    if a.only:
        names = set(x.strip() for x in a.only.split(",") if x.strip())
        stages = [s for s in stages if s.get("name") in names]
    if not stages:
        sys.exit("no stages selected")

    out_dir = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(ROOT, a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if not a.dry_run:
        ok, info = check_server(base_url, model)
        if not ok:
            sys.exit(f"server not healthy at {base_url} ({info}); gate_runner never starts the server")
        print(f"server healthy at {base_url}; models={info}", flush=True)

    summary = {
        "plan": plan.get("name", os.path.basename(plan_path)),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_url": base_url, "model": model,
        "capture_parity": a.capture_parity or None,
        "parity_ref": a.parity_ref or None,
        "stages": [],
    }
    failed = []
    for stage in stages:
        name = stage.get("name", "stage")
        cfg_rel = stage["config"]
        cfg_path = cfg_rel if os.path.isabs(cfg_rel) else os.path.join(ROOT, cfg_rel)
        out_path = os.path.join(out_dir, f"{name}.json")
        cmd = [sys.executable, BENCH, "run", cfg_path, "--out", out_path]
        if stage.get("parity"):
            if a.capture_parity:
                cap = a.capture_parity if os.path.isabs(a.capture_parity) else os.path.join(ROOT, a.capture_parity)
                os.makedirs(os.path.dirname(cap), exist_ok=True)
                cmd += ["--capture-ref", cap]
            elif a.parity_ref:
                ref = a.parity_ref if os.path.isabs(a.parity_ref) else os.path.join(ROOT, a.parity_ref)
                cmd += ["--ref", ref]
        print("\n=== stage", name, "===", flush=True)
        print("$", " ".join(cmd), flush=True)
        if a.dry_run:
            summary["stages"].append({"name": name, "dry_run": True, "cmd": cmd})
            continue
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        elapsed = round(time.time() - t0, 1)
        result = None
        if os.path.exists(out_path):
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    result = json.load(f)
            except Exception:
                result = None
        ok = rc == 0 and (result is None or result.get("ok", True))
        flags = result.get("flags", []) if isinstance(result, dict) else []
        flat = result.get("flat", {}) if isinstance(result, dict) else {}
        rec = {"name": name, "config": cfg_rel, "ok": ok, "returncode": rc,
               "elapsed_s": elapsed, "flags": flags, "flat": flat, "result_path": out_path}
        summary["stages"].append(rec)
        print(f"stage {name}: {'PASS' if ok else 'FAIL'} in {elapsed}s flags={flags}", flush=True)
        if not ok:
            failed.append(name)
            if not a.continue_on_fail:
                print(f"stopping after failed stage {name} (use --continue-on-fail to continue)", flush=True)
                break

    summary["ok"] = not failed and all(s.get("ok", True) for s in summary["stages"])
    summary["failed"] = failed
    ts = time.strftime("%Y%m%d_%H%M%S")
    spath = os.path.join(out_dir, f"gate-summary-{ts}.json")
    if not a.dry_run:
        with open(spath, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        print(f"\ngate summary: {spath}")
        print("overall:", "PASS" if summary["ok"] else "FAIL", "failed:", failed)
    else:
        print(json.dumps(summary, indent=1))
    if not summary["ok"] and not a.dry_run:
        sys.exit(1)


if __name__ == "__main__":
    main()
