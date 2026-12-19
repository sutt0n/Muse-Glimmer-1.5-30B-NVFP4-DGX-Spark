#!/usr/bin/env python3
"""Muse Glimmer 1.5 30B ceilings on one DGX Spark (GB10), from configs/ceiling-muse-gb10.json.

Stock skill ceiling.py treats every draft token as an independent weight-read pass
(draft_bytes = drafts * ...) and ignores sliding-window attention.  DFlash-2 is a
block drafter: one 1.870 GB drafter read per target step regardless of k=15.  This
script keeps the stock ceiling.py-compatible JSON as input and computes:

  * C1 physical bandwidth floor: (15.052 + 1.870) GB / 230.3 GB/s
  * tokens/step = 1 + accept_len; C1 ceiling = accept_len / step_floor
  * C32/C64 recipe capacity references (bandwidth-only aggregate is not a true
    ceiling when speculative verify compute and attention dominate)
  * prefill / TTFT ceilings (all-NVFP4 optimistic and mixed-precision practical)
  * KV pool / unified-memory headroom and startup lower bounds

Standard library only.  Usage: python3 scripts/ceiling_muse.py configs/ceiling-muse-gb10.json
"""
import json
import sys


def main(path):
    m = json.load(open(path, "r", encoding="utf-8"))
    muse = m.get("muse", {})
    bw = float(m["bandwidth_gbs"])
    target_gb = float(muse.get("target_bytes_gb", m["dense_gb"]))
    draft_gb = float(muse.get("drafter_bytes_gb", m["draft_layer_gb"]))
    total_gb = target_gb + draft_gb
    floor_ms_exact = total_gb / bw * 1000.0
    floor_ms_recipe = float(muse.get("recipe_floor_ms_step", floor_ms_exact))
    step_s = floor_ms_recipe / 1000.0
    per_accept = 1.0 / step_s

    print("=" * 78)
    print("Muse Glimmer 1.5 30B NVFP4 + DFlash-2 on DGX Spark GB10")
    print("=" * 78)
    print(f"Hardware: {muse.get('hardware', 'GB10, 48 SMs, 121.6 GiB unified LPDDR5X')}")
    print(f"Measured cold-DRAM bandwidth: {bw:.1f} GB/s")
    print(f"Active target bytes/step: {target_gb:.3f} GB")
    print(f"Drafter bytes/step (DFlash-2 block draft): {draft_gb:.3f} GB")
    print(f"Total bytes/step: {total_gb:.3f} GB")
    print(f"Physical floor: {total_gb:.3f} / {bw:.1f} = {floor_ms_exact:.3f} ms/step")
    print(f"Recipe design floor: {floor_ms_recipe:.2f} ms/step "
          f"(implies {total_gb / (floor_ms_recipe / 1000.0):.2f} GB/s effective)")
    print(f"No-spec target-only floor: {target_gb / bw * 1000.0:.2f} ms/step")
    print(f"Tokens/step = 1 + accept_len; C1 ceiling = accept_len / {step_s:.5f} s/step")
    print()

    print("C1 single-user decode ceiling by accept_len (short context):")
    print(f"  {'accept_len':>10} {'tok/s':>10} {'ms/step':>10} {'note'}")
    notes = {
        1.0: "no draft accepted",
        4.48: "recipe prose accept_len (Opt5a drafter)",
        4.92: "recipe code accept_len (Opt5a drafter)",
        5.878: "80 tok/s break-even at physical floor",
        6.11: "Opt5a greedy deterministic median",
        6.18: "Opt5b int4 median",
        6.71: "Opt5a reasoning accept_len",
        7.35: "high-acceptance example",
    }
    accept_vals = sorted(set(float(x) for x in muse.get("accept_lengths", [1.0, 4.48, 4.92, 5.878, 6.11, 6.18, 6.71, 7.35])))
    for a in accept_vals:
        print(f"  {a:10.3f} {a * per_accept:10.2f} {floor_ms_recipe:10.2f}  {notes.get(a, '')}")
    target_tps = float(muse.get("c1_target_tps", 80.0))
    target_ms = float(muse.get("c1_target_ms_step", 78.0))
    need_accept_floor = target_tps / per_accept
    need_accept_78 = target_tps * target_ms / 1000.0
    print(f"\nTarget: median >= {target_tps:.0f} tok/s OR <= {target_ms:.0f} ms/step")
    print(f"  accept_len needed for {target_tps:.0f} tok/s at {floor_ms_recipe:.2f} ms/step floor: {need_accept_floor:.3f}")
    print(f"  accept_len needed for {target_tps:.0f} tok/s at {target_ms:.0f} ms/step: {need_accept_78:.3f}")
    det_tps = float(muse.get("det_opt5a_tps", 76.0))
    det_ms = float(muse.get("det_opt5a_ms_step", 80.41))
    det_accept = float(muse.get("det_opt5a_accept_len", 6.11))
    suite_ms = float(muse.get("suite_opt5a_ms_step", 79.58))
    print(f"  Recipe Opt5a deterministic C1: {det_tps:.1f} tok/s, {det_ms:.2f} ms/step, "
          f"accept_len {det_accept:.2f} ({floor_ms_recipe / det_ms * 100:.1f}% of floor)")
    print(f"  Recipe Opt5a 72-prompt suite median: {suite_ms:.2f} ms/step "
          f"({floor_ms_recipe / suite_ms * 100:.1f}% of floor)")
    print(f"  At {target_ms:.0f} ms/step with accept_len {det_accept:.2f}: "
          f"{det_accept / (target_ms / 1000.0):.1f} tok/s")
    print()

    # ---------------- prefill / TTFT
    active_b = float(m["active_params_b"])
    attn_layers = int(m["attn_layers"])
    heads = int(m["attn_heads"])
    hd = int(m["head_dim"])
    peak_tflops = float(m["peak_tflops"])
    mfu = float(m["mfu"])
    pf = muse.get("prefill", {})
    mlp_params_b = float(pf.get("mlp_params_b", 20.733))
    attn_proj_params_b = float(pf.get("attn_proj_params_b", 3.013))
    swa_layers = int(pf.get("swa_layers", 39))
    swa_window = int(pf.get("swa_window", 2048))
    nvfp4_peak = float(pf.get("nvfp4_peak_tflops", 509.5))
    bf16_peak = float(pf.get("bf16_peak_tflops", 128.4))
    fp8_peak = float(pf.get("fp8_peak_tflops", 255.0))
    mfu_pf = float(pf.get("mfu", 0.5))
    p_nvfp4 = nvfp4_peak * 1e12 * mfu_pf
    p_bf16 = bf16_peak * 1e12 * mfu_pf
    p_fp8 = fp8_peak * 1e12 * mfu_pf
    lengths = [int(x) for x in pf.get("lengths", [4096, 8192, 32768, 65536, 100000, 1048576])]
    measured = pf.get("measured_prefill", {})
    measured_ttft = pf.get("measured_ttft_s", {})

    print("Prefill / TTFT ceilings (text-only, 52 layers, 13 full + 39 SWA attention):")
    print(f"  Active decoder linear params: {active_b:.3f}B "
          f"(MLP {mlp_params_b:.3f}B + attention projections {attn_proj_params_b:.3f}B)")
    print(f"  Practical compute peaks (MFU {mfu_pf:.2f}): NVFP4 {p_nvfp4/1e12:.1f} TFLOPS, "
          f"FP8 {p_fp8/1e12:.1f} TFLOPS, BF16 {p_bf16/1e12:.1f} TFLOPS")
    print(f"  {'L':>8} {'GFLOPs/tok':>11} {'all-NVFP4':>11} {'mixed':>9} {'TTFT_LB mixed':>14} "
          f"{'measured tok/s':>15} {'% mixed':>8}")
    prefill_rows = {}
    for L in lengths:
        mlp_flops = 2.0 * mlp_params_b * 1e9
        attn_proj_flops = 2.0 * attn_proj_params_b * 1e9
        attn_global = 4.0 * attn_layers * heads * hd * (L / 2.0)
        attn_swa = 4.0 * swa_layers * heads * hd * (min(L, swa_window) / 2.0)
        total_flops = mlp_flops + attn_proj_flops + attn_global + attn_swa
        all_fp4_tps = p_nvfp4 / total_flops
        mixed_time_per_tok = (
            mlp_flops / p_nvfp4
            + attn_proj_flops / p_bf16
            + (attn_global + attn_swa) / p_fp8
        )
        mixed_tps = 1.0 / mixed_time_per_tok
        ttft_lb = L / mixed_tps + floor_ms_recipe / 1000.0
        m_tps = measured.get(str(L))
        pct = (m_tps / mixed_tps * 100.0) if m_tps else None
        prefill_rows[L] = {
            "gflops_per_tok": round(total_flops / 1e9, 2),
            "all_nvfp4_tps": round(all_fp4_tps),
            "mixed_tps": round(mixed_tps),
            "ttft_lb_s": round(ttft_lb, 2),
            "measured_tps": m_tps,
            "measured_ttft_s": measured_ttft.get(str(L)),
            "pct_mixed": round(pct, 1) if pct else None,
        }
        print(f"  {L:8d} {total_flops/1e9:11.2f} {all_fp4_tps:11.0f} {mixed_tps:9.0f} "
              f"{ttft_lb:13.2f}s {str(m_tps or 'n/a'):>15} {str(round(pct,1) if pct else 'n/a'):>8}")
    print("  Mixed assumes MLP NVFP4 W4A4, attention projections BF16, attention core FP8;")
    print("  all-NVFP4 is the optimistic stock-ceiling.py bound; SWA term is fixed by window 2048.")
    cached = pf.get("measured_cached_ttft_s")
    if cached:
        print(f"  Measured 100K cached-prefix TTFT: {cached}s (recipe Opt5a, 102,912 cached tokens)")
    print(f"  Short-prompt TTFT floor: one decode step {floor_ms_recipe:.2f} ms + tokenize/schedule "
          f"(recipe measured 0.24-0.28 s)")
    print()

    # ---------------- KV / memory
    kv = muse.get("kv_memory", {})
    pool = int(kv.get("pool_tokens_fp8", 10233645))
    pool_gib = float(kv.get("pool_gib", 68.4))
    opt_pool = int(kv.get("pool_tokens_opt", 17522471))
    max_len = int(kv.get("max_len", 1048576))
    print("KV pool and unified-memory headroom:")
    print(f"  FP8 pool: {pool:,} tokens = {pool_gib:.1f} GiB = {pool / max_len:.2f}x a full 1M context")
    print(f"  Effective bytes/token (incl. hybrid/SWA/block/draft overhead): "
          f"{pool_gib * 2**30 / pool:.0f} B/token")
    print(f"  Optional int4_per_token_head + draft fp8: {opt_pool:,} tokens = "
          f"{opt_pool / max_len:.2f}x a full 1M context")
    global_bytes = int(kv.get("global_layers", 13)) * 2 * int(kv.get("kv_heads", 2)) * int(kv.get("head_dim", 128)) * 1
    swa_bytes = int(kv.get("swa_layers", 39)) * 2 * int(kv.get("kv_heads", 2)) * int(kv.get("head_dim", 128)) * int(kv.get("swa_window", 2048))
    print(f"  Theoretical FP8 global-layer KV: 13 * 2 * 2 * 128 * 1 = {global_bytes} B/token")
    print(f"  Theoretical 1M-token stream: global {global_bytes * max_len / 2**30:.2f} GiB + "
          f"SWA fixed {swa_bytes / 2**20:.1f} MiB = {(global_bytes * max_len + swa_bytes) / 2**30:.2f} GiB")
    mem = muse.get("memory", {})
    total_gib = float(mem.get("total_gib", 121.63))
    mem_frac = float(mem.get("mem_frac", 0.84))
    weights = float(mem.get("weights_runtime_gib", 24.7))
    act = float(mem.get("act_graph_gib", 8.31))
    vllm_budget = total_gib * mem_frac
    slack = vllm_budget - (weights + act + pool_gib)
    outside = total_gib - vllm_budget
    print(f"  Unified memory: {total_gib:.2f} GiB; MEM_FRAC {mem_frac:.2f} -> vLLM budget {vllm_budget:.2f} GiB")
    print(f"  weights+runtime {weights:.2f} + activations/graphs {act:.2f} + KV {pool_gib:.2f} "
          f"= {weights + act + pool_gib:.2f} GiB (slack inside budget {slack:.2f} GiB)")
    print(f"  OS/headroom outside vLLM budget at MEM_FRAC {mem_frac:.2f}: {outside:.2f} GiB "
          f"(= total - budget; recipe measured MemAvailable ~17 GiB under C64/500K)")
    print(f"  Note: {_task_os_note(kv)}")
    print()

    # ---------------- startup
    st = muse.get("startup", {})
    weight_gib = float(st.get("model_load_gib", 18.48))
    disk_gbs = float(st.get("nvme_gbs", 6.3))
    disk_floor_s = weight_gib * 2**30 / (disk_gbs * 1e9)
    pagecache_floor_s = weight_gib * 2**30 / (bw * 1e9)
    print("Startup lower bounds:")
    print(f"  Weight load {weight_gib:.2f} GiB from cold NVMe (O_DIRECT {disk_gbs} GB/s): {disk_floor_s:.2f} s")
    print(f"  Weight load from page cache at {bw} GB/s: {pagecache_floor_s:.2f} s")
    print(f"  Recipe startup: warm boot {st.get('warm_boot_s', 347)} s, first boot {st.get('first_boot_s', 558)} s")
    print(f"  Worker startup sample: {st.get('worker_startup_s', 227.7)} s "
          f"(load {st.get('load_s', 4.9)} s, compile {st.get('compile_s', 1.0)} s, "
          f"JIT warmup {st.get('jit_s', 8.6)} s, graphs {st.get('cuda_graphs_s', 13.7)} s)")
    print()

    # ---------------- capacity references
    cap = muse.get("capacity", {})
    if cap:
        print("C32/C64 capacity reference (recipe Opt5a, K=15, Meta sampling temp 1.0 top_p .95 top_k 64):")
        for level in ("c4", "c32", "c64"):
            d = cap.get(level)
            if not d:
                continue
            print(f"  {level.upper()}: " + ", ".join(
                f"{w} {v.get('total_tps')} tok/s (stream {v.get('per_stream_tps')}, "
                f"TTFT {v.get('ttft_s')}s)" for w, v in d.items() if w in ("code", "prose")
            ))
        print("  All levels: 0 errors, 0 preemptions; capacity targets are recipe-measured references,")
        print("  not bandwidth-only ceilings (batched verify + attention compute dominates at C32/C64).")
        print()
    print("=" * 78)


def _task_os_note(kv):
    return ("the ~24 GiB OS figure is the MEM_FRAC=0.80 boot headroom "
            "(121.63-97.30=24.33 GiB); at MEM_FRAC=0.84 headroom is 19.46 GiB. "
            "The 68.4 GiB KV pool is the Opt5a MEM_FRAC=0.84 figure.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
