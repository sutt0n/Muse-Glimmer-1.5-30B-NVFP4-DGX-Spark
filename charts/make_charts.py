#!/usr/bin/env python3
"""Build the README charts from results/*.json (matplotlib). Our measured numbers only.

  python3 charts/make_charts.py            # writes charts/*.png
"""
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

# Validated categorical order (blue, orange, aqua, yellow); text never wears series color.
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
SUB = "Muse Glimmer 1.5 30B NVFP4 + DFlash-2, vLLM, one DGX Spark (GB10)"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "legend.frameon": False, "axes.axisbelow": True, "savefig.dpi": 160, "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
})


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p, encoding="utf-8-sig")) if os.path.exists(p) else None


def head(fig, title, sub=SUB):
    fig.text(0.01, 1.005 + 0.24 / fig.get_figheight(), title, fontsize=19, fontweight="bold", color=INK, ha="left",
             va="bottom")
    fig.text(0.01, 1.005, sub, fontsize=12, color=INK2, ha="left", va="bottom")


def bars(ax, xs, vals, color, labels=True, fmt="{:.0f}", width=0.6, offset=0.0):
    for x, v in zip(xs, vals):
        if v is None:
            continue
        ax.add_patch(FancyBboxPatch((x + offset - width / 2, 0), width, v, boxstyle="round,pad=0,rounding_size=0.06",
                                    mutation_aspect=max(1e-9, ax.get_ylim()[1] / 25), linewidth=0, facecolor=color))
        if labels:
            ax.text(x + offset, v, " " + fmt.format(v), ha="center", va="bottom", fontsize=11, color=INK)


# ---------------------------------------------------------------- 1. concurrency
def chart_concurrency():
    d = load("sweep_final.json") or load("sweep.json")
    if not d:
        return
    rows = d["rows"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    for wl, col, name in (("code", S1, "Code"), ("prose", S2, "Prose")):
        rs = sorted([r for r in rows if r["workload"] == wl], key=lambda r: r["conc"])
        if not rs:
            continue
        xs = [r["conc"] for r in rs]
        agg = [r["aggregate_tps"] for r in rs]
        per = [r["per_stream_tps_median"] for r in rs]
        a1.plot(xs, agg, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=name)
        a2.plot(xs, per, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=name)
        a1.annotate(f"{agg[-1]:.0f}", (xs[-1], agg[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=12, color=INK, fontweight="bold")
        a2.annotate(f"{per[0]:.0f}", (xs[0], per[0]), xytext=(8, 7), textcoords="offset points", va="bottom",
                    fontsize=12, color=INK, fontweight="bold")
    for a, t in ((a1, "Total throughput, all streams (tok/s)"), (a2, "Throughput per stream (tok/s)")):
        a.set_xscale("log", base=2)
        a.set_xticks([1, 2, 4, 8, 16, 32, 64])
        a.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
        a.set_xlabel("Concurrent requests")
        a.set_title(t, loc="left", fontsize=14, color=INK)
        a.set_ylim(bottom=0)
        a.grid(axis="x", visible=False)
    a1.legend(loc="upper left")
    a2.set_ylim(top=max(r["per_stream_tps_median"] for r in rows) * 1.12)
    fig.text(0.01, -0.04, "Total = every token the server generated per second (steady state). Per stream = each "
             "request's own speed after its first token (median), so it can exceed the total at 1 request.",
             fontsize=11, color=INK2)
    head(fig, "Throughput from 1 to 64 concurrent requests",
         SUB + "; Opt5a final recipe; reasoning_effort low, closed loop, unique prompts")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "concurrency.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 2. categories
def chart_categories():
    ds = [d for d in (load(f"suite_opt5a_r{i}.json") for i in (1, 2, 3)) if d]
    if ds:
        base = ds[0]
        summ = {}
        for c, base_c in base["summary"].items():
            vals = [d["summary"][c] for d in ds if c in d["summary"]]
            if not vals:
                continue
            x = dict(base_c)
            x["throughput_median_tps"] = statistics.median(v["throughput_median_tps"] for v in vals)
            x["ttft_median_s"] = statistics.median(v["ttft_median_s"] for v in vals)
            summ[c] = x
        label = "Opt5a 3-run median"
    else:
        d = load("suite.json")
        if not d:
            return
        summ = d["summary"]
        label = "day-0 baseline"
    order = [c for c in ("code", "prose", "math", "json", "narrative", "sql", "tool", "image") if c in summ]
    names = {"code": "Code", "prose": "Prose", "math": "Math", "json": "JSON", "narrative": "Narrative",
             "sql": "SQL", "tool": "Tool call", "image": "Vision"}
    thr = [summ[c]["throughput_median_tps"] for c in order]
    ttft = [summ[c]["ttft_median_s"] for c in order]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ys = list(range(len(order)))[::-1]
    for a, vals, fmt, t in ((a1, thr, "{:.0f}", "Throughput, single stream (tok/s, median)"),
                            (a2, ttft, "{:.2f} s", "Time to first token (median)")):
        a.barh(ys, vals, height=0.56, color=S1, linewidth=0)
        for y, v in zip(ys, vals):
            if v is not None:
                a.text(v, y, "  " + fmt.format(v), va="center", fontsize=11.5, color=INK)
        a.set_yticks(ys)
        a.set_yticklabels([names[c] for c in order], color=INK)
        a.set_title(t, loc="left", fontsize=14, color=INK)
        a.grid(axis="y", visible=False)
        a.set_xlim(0, max(v for v in vals if v is not None) * 1.25)
    a2.set_yticklabels([])
    pass_txt = ", ".join(f"{names[c]} {summ[c]['pass']}/{summ[c]['n']}" for c in order)
    head(fig, "Throughput and first-token time by prompt type", SUB + f"; {label}, one request at a time, reasoning_effort low")
    fig.text(0.01, -0.04, "Checks passed: " + pass_txt, fontsize=11, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "categories.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 3. long context
def chart_long():
    d = load("suite_long_final.json") or load("suite_long.json")
    if not d:
        return
    rows = [r for r in d["rows"] if r["category"] == "long_ctx" and r.get("ttft_s")]
    fresh = sorted([r for r in rows if "fresh" in r["name"]], key=lambda r: r["prompt_tokens"] or 0)
    rep = [r for r in rows if "cached" in r["name"]]
    if not fresh:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    labs = [f"{round(r['prompt_tokens'] / 1000)}K" for r in fresh]
    xs = list(range(len(fresh)))
    a1.bar(xs, [r["ttft_s"] for r in fresh], width=0.56, color=S1, linewidth=0, label="Cold prompt")
    for x, r in zip(xs, fresh):
        a1.text(x, r["ttft_s"], f"{r['ttft_s']:.1f} s", ha="center", va="bottom", fontsize=11.5, color=INK)
    if rep:
        r = rep[0]
        x = len(fresh)
        a1.bar([x], [r["ttft_s"]], width=0.56, color=S2, linewidth=0, label="Same prefix again (cache)")
        a1.text(x, r["ttft_s"], f"{r['ttft_s']:.1f} s", ha="center", va="bottom", fontsize=11.5, color=INK)
        labs.append(f"{round(r['prompt_tokens'] / 1000)}K\nrepeat")
        xs.append(x)
    a1.set_xticks(xs)
    a1.set_xticklabels(labs)
    a1.set_title("Time to first token", loc="left", fontsize=14, color=INK)
    a1.grid(axis="x", visible=False)
    a1.legend(loc="upper left")
    pre = [r["prefill_tps"] for r in fresh]
    a2.bar(range(len(fresh)), pre, width=0.56, color=S1, linewidth=0)
    for x, v in enumerate(pre):
        a2.text(x, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=11.5, color=INK)
    a2.set_xticks(range(len(fresh)))
    a2.set_xticklabels([f"{round(r['prompt_tokens'] / 1000)}K" for r in fresh])
    a2.set_ylim(0, max(pre) * 1.25)
    a2.set_title("Cold prefill throughput (prompt tok/s)", loc="left", fontsize=14, color=INK)
    a2.grid(axis="x", visible=False)
    a2.set_xlabel("Prompt length (tokens)")
    head(fig, "Long prompts: prefill and first-token time", SUB + "; Opt5a final recipe; cold prompts are unique, the repeat reuses the 103K prefix")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "long_context.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 4. KV pool
def chart_kv():
    d = load("kv_pool_final.json") or load("kv_pool.json")
    if not d:
        return
    fig = plt.figure(figsize=(13, 3.9))
    fig.text(0.01, 0.80, f"{d['pool_tokens'] / 1e6:.2f}M tokens", fontsize=44, fontweight="bold", color=INK,
             ha="left", va="center")
    fig.text(0.47, 0.86, f"KV cache pool, {d['kv_dtype']}, {d['kv_gib']:.1f} GiB", fontsize=14, color=INK,
             ha="left", va="center")
    fig.text(0.47, 0.74, f"{d['pool_tokens'] / d['max_len']:.2f}x a full {d['max_len']:,}-token context "
             f"(MEM_FRAC {d['mem_frac']})", fontsize=14, color=INK2, ha="left", va="center")
    fig.text(0.01, 0.53, f"Unified memory, {d['total_gib']:.1f} GiB", fontsize=12, color=INK2, ha="left")
    rng = sorted(d.get("pool_tokens_all_boots", {}).values())
    if len(rng) > 1:
        fig.text(0.47, 0.62, f"{rng[0] / 1e6:.2f}M to {rng[-1] / 1e6:.2f}M tokens across our boots", fontsize=12,
                 color=INK2, ha="left", va="center")
    ax = fig.add_axes([0.01, 0.30, 0.98, 0.18])
    parts = [("Weights + runtime", d["weights_runtime_gib"], S1), ("KV cache pool", d["kv_gib"], S2),
             ("Activations + graphs", d["act_graph_gib"], S3), ("OS + headroom", d["os_gib"], S4)]
    total = sum(p[1] for p in parts)
    x = 0
    gap = total * 0.003
    for i, (name, v, col) in enumerate(parts):
        ax.add_patch(FancyBboxPatch((x + gap / 2, 0), v - gap, 1, boxstyle="round,pad=0,rounding_size=0.3",
                                    mutation_aspect=1 / (total / 4), linewidth=0, facecolor=col))
        ax.text(x + v / 2, -0.25 - (0.75 if i == 2 else 0), f"{name}  {v:.1f} GiB", ha="center", va="top",
                fontsize=11.5, color=INK)
        x += v
    ax.set_xlim(0, total)
    ax.set_ylim(0, 1)
    ax.axis("off")
    head(fig, f"A {d['pool_tokens'] / 1e6:.1f}M-token KV pool at 1M context on one Spark")
    fig.savefig(os.path.join(HERE, "kv_pool.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 5. drafter
def chart_drafter():
    cfgs = [(k, load(f"drafter_k{k}.json")) for k in (15, 7, 4)]
    cfgs = [(k, d) for k, d in cfgs if d]
    if not cfgs:
        return
    cats = [c for c in ("code", "prose", "reasoning") if c in cfgs[0][1]["summary"]]
    names = {"code": "Code", "prose": "Prose", "reasoning": "Reasoning (high)"}
    cols = [S1, S2, S3]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    w = 0.8 / len(cfgs)
    for i, (k, d) in enumerate(cfgs):
        off = (i - (len(cfgs) - 1) / 2) * w
        thr = [d["summary"][c]["throughput_median_tps"] for c in cats]
        ln = [d["summary"][c]["accept_len"] for c in cats]
        a1.bar([x + off for x in range(len(cats))], thr, width=w * 0.92, color=cols[i], linewidth=0,
               label=f"{k} draft tokens")
        a2.bar([x + off for x in range(len(cats))], ln, width=w * 0.92, color=cols[i], linewidth=0,
               label=f"{k} draft tokens")
        for x, v in enumerate(thr):
            a1.text(x + off, v, f"{v:.0f}", ha="center", va="bottom", fontsize=11, color=INK)
        for x, v in enumerate(ln):
            a2.text(x + off, v, f"{v:.1f}", ha="center", va="bottom", fontsize=11, color=INK)
    for a, t in ((a1, "Throughput, single stream (tok/s, median)"), (a2, "Tokens per target pass (mean)")):
        a.set_xticks(range(len(cats)))
        a.set_xticklabels([names[c] for c in cats], color=INK)
        a.set_title(t, loc="left", fontsize=14, color=INK)
        a.grid(axis="x", visible=False)
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3)
    a1.set_ylim(0, a1.get_ylim()[1] * 1.08)
    a2.set_ylim(0, a2.get_ylim()[1] * 1.08)
    head(fig, "DFlash-2 draft length: throughput and accepted tokens", SUB + "; num_speculative_tokens 15 vs 7, one request at a time")
    fig.tight_layout()
    fig.subplots_adjust(top=0.80)
    fig.savefig(os.path.join(HERE, "drafter.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 6. deterministic stack
def chart_deterministic():
    d = load("deterministic_comparison.json")
    if not d:
        return
    prof = d["profiles"]
    keys = ["opt5a", "e3", "humming_ordered_screen"]
    labels = ["Opt5a", "E3", "Humming\nordered*"]
    cols = [S1, S2, S3]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [0.85, 1.75, 1.05]})
    # C1 step time
    xs = list(range(len(keys)))
    vals = [prof[k]["c1_ms"] for k in keys]
    a1.bar(xs, vals, color=cols, width=0.62)
    a1.axhline(78.0, color=INK2, ls="--", lw=1.2)
    a1.text(-0.42, 79.0, "target 78 ms", va="bottom", ha="left", fontsize=9.5, color=INK2)
    for x, v in zip(xs, vals):
        a1.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=11, color=INK)
    a1.set_xticks(xs)
    a1.set_xticklabels(labels, fontsize=10)
    a1.set_ylim(0, 92)
    a1.set_ylabel("ms/step")
    a1.set_title("C1 step time (lower better)", loc="left", fontsize=14, color=INK)
    a1.grid(axis="x", visible=False)
    # concurrency
    metrics = [("c32_code", "C32 code"), ("c32_prose", "C32 prose"),
               ("c64_code", "C64 code"), ("c64_prose", "C64 prose")]
    width = 0.24
    all_vals = []
    for pi, k in enumerate(keys):
        off = (pi - (len(keys) - 1) / 2) * width
        vv = [prof[k][m] for m, _ in metrics]
        all_vals.extend(vv)
        a2.bar([i + off for i in range(len(metrics))], vv, width=width * 0.92,
               color=cols[pi], label=prof[k]["label"])
        for i, v in enumerate(vv):
            a2.text(i + off, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8, rotation=90, color=INK)
    a2.set_xticks(range(len(metrics)))
    a2.set_xticklabels([lab for _, lab in metrics], fontsize=10)
    a2.set_ylabel("aggregate tok/s")
    a2.set_ylim(0, max(all_vals) * 1.28)
    a2.set_title("Concurrent throughput (C32/C64)", loc="left", fontsize=14, color=INK)
    a2.grid(axis="x", visible=False)
    a2.legend(loc="upper left", fontsize=8)
    # prefill
    pm = [("prefill_32k_s", "32K"), ("prefill_100k_s", "100K")]
    for pi, k in enumerate(("opt5a", "e3", "humming_ordered_screen")):
        off = (pi - 1.0) * 0.27
        vv = [prof[k][m] for m, _ in pm]
        if any(v is None for v in vv):
            continue
        a3.bar([i + off for i in range(len(pm))], vv, width=0.25, color=cols[pi], label=prof[k]["label"])
        for i, v in enumerate(vv):
            a3.text(i + off, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=9, color=INK)
    a3.set_xticks(range(len(pm)))
    a3.set_xticklabels([lab for _, lab in pm], fontsize=10)
    a3.set_ylabel("cold TTFT (s)")
    a3.set_ylim(0, max(prof["opt5a"]["prefill_100k_s"], prof["e3"]["prefill_100k_s"]) * 1.22)
    a3.set_title("Cold prefill (lower better)", loc="left", fontsize=14, color=INK)
    a3.grid(axis="x", visible=False)
    a3.legend(loc="upper left", fontsize=7)
    head(fig, "Deterministic stack on one DGX Spark", SUB + "; measured on this Spark 2026-12-19/20")
    probe_note = ""
    pa = d.get("probe_a")
    if pa:
        probe_note = (f" Probe A nsys: T_serial {pa['t_serial_est_us']:.2f} µs, "
                      f"tail {pa['predicted_target_tail_ms']:.2f} ms/step ({pa['tail_fraction_pct']:.2f}%), below material.")
    fig.text(0.01, -0.08, "*Humming ordered: deterministic (10/10 ref, probe 100/100, 0.0 Δ), prefill/needles/long pass, "
             "but full capacity gate missed one subgate in each of two runs; parity vs E3 2/10; not promoted."
             + probe_note,
             fontsize=10.0, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "deterministic.png"))
    plt.close(fig)


if __name__ == "__main__":
    for f in (chart_concurrency, chart_categories, chart_long, chart_kv, chart_drafter, chart_deterministic):
        f()
        print("ok", f.__name__)
