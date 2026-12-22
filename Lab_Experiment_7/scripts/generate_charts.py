#!/usr/bin/env python3
"""
generate_charts.py - Generates benchmark and profiling charts for Experiment 7
Course: Parallel & GPU Computing (PGC) | Experiment 7: Profiling and GPU Utilization

Reads profiler trace metrics and nvidia-smi CSV logs from data/ alongside
the 200-batch timed execution measurements on an NVIDIA GeForce RTX 5060 Ti.
"""

import csv
import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("images", exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]

# Muted engineering palette (consistent with Experiments 5 & 6)
c_base = "#B85D43"     # Muted Terracotta (Baseline)
c_opt = "#387864"      # Muted Sage Teal (Optimized)
c_blue = "#2B5C8F"     # Deep Slate Blue
c_purple = "#5B5F97"   # Muted Indigo
c_slate = "#64748B"    # Slate Gray
c_dark = "#1E293B"     # Slate Dark
c_gray = "#475569"     # Slate Mid

# ============================================================================
# Empirical Measurements (NVIDIA GeForce RTX 5060 Ti, 200 batches, 67 MB/batch)
# ============================================================================
# 200-batch timed workload
timed_total_s = [3.890, 1.947]
timed_per_batch_ms = [19.45, 9.73]
timed_throughput = [51.4, 102.7]

# Profiled 10-batch trace window (from analyze_trace.py)
window_ms = [219.46, 109.26]
kernel_busy_ms = [94.48, 94.33]
kernel_util_pct = [43.1, 86.3]
copy_busy_ms = [115.98, 49.92]
overlap_ms = [0.00, 38.38]
gap_total_ms = [109.13, 1.67]

# Per-kernel breakdown (from analyze_trace.py)
# GEMM (compute-bound), add_ + mul_ + relu (elementwise), reduce (reduction)
gemm_ms = [62.59, 61.86]
elem_ms = [10.44 + 10.30 + 9.80, 10.73 + 10.38 + 9.98]
reduce_ms = [1.35, 1.37]

# HtoD and DtoH copy breakdown
htod_ms = [115.92, 49.77]
dtoh_ms = [0.07, 0.15]


def style_axes(ax):
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, linestyle=":", color="#E2E8F0", alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_smi_csv(path):
    utils, mems = [], []
    with open(path, encoding="utf-16") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2:
                utils.append(int(row[0].strip().rstrip(" %")))
                mems.append(int(row[1].strip().split()[0]))
    return np.array(utils), np.array(mems)


base_util_series, base_mem_series = load_smi_csv("data/smi_baseline.csv")
opt_util_series, opt_mem_series = load_smi_csv("data/smi_optimized.csv")


# ============================================================================
# 1. Master 4-Panel Performance & Profiling Dashboard
# ============================================================================
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15.5, 10.5), facecolor="#FAFBFC")

modes = ["Baseline\n(Pageable + 1 Stream)", "Optimized\n(Pinned + 2 Streams)"]
x = np.arange(len(modes))

# Panel A: 200-Batch Timed Throughput & Runtime
b1 = ax1.bar(modes, timed_throughput, width=0.45, color=[c_base, c_opt], edgecolor=c_dark, linewidth=1.2)
ax1.set_title("(A) 200-Batch Timed Throughput (67 MB/batch)", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax1.set_ylabel("Throughput (batches/s) — Higher is Better", fontsize=10, fontweight="bold", color=c_gray)
ax1.set_ylim(0, 125)
style_axes(ax1)
for bar, tp, tot, pb in zip(b1, timed_throughput, timed_total_s, timed_per_batch_ms):
    ax1.text(bar.get_x() + bar.get_width() / 2, tp + 3,
             f"{tp:.1f} batches/s\n({tot:.3f}s | {pb:.2f} ms/batch)",
             ha="center", va="bottom", fontsize=9, fontweight="bold", color=c_dark,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))

# Panel B: Profiled Window, Copy Time, Overlap, and >50 us Idle Gaps
metrics = ["Profiled\nWindow", "Kernel\nBusy", "Copy\nBusy", "Copy/Kernel\nOverlap", "Idle Gaps\n(>50 us)"]
base_vals = [window_ms[0], kernel_busy_ms[0], copy_busy_ms[0], overlap_ms[0], gap_total_ms[0]]
opt_vals = [window_ms[1], kernel_busy_ms[1], copy_busy_ms[1], overlap_ms[1], gap_total_ms[1]]
xm = np.arange(len(metrics))
w = 0.36
r_b = ax2.bar(xm - w / 2, base_vals, w, label="Baseline", color=c_base, edgecolor=c_dark, linewidth=1.0)
r_o = ax2.bar(xm + w / 2, opt_vals, w, label="Optimized", color=c_opt, edgecolor=c_dark, linewidth=1.0)
ax2.set_title("(B) 10-Batch Profiler Trace Breakdown (ms)", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax2.set_ylabel("Duration (ms)", fontsize=10, fontweight="bold", color=c_gray)
ax2.set_xticks(xm)
ax2.set_xticklabels(metrics, fontsize=9, fontweight="bold")
ax2.set_ylim(0, 255)
style_axes(ax2)
ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
for bar in r_b:
    h = bar.get_height()
    ax2.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color=c_base)
for bar in r_o:
    h = bar.get_height()
    ax2.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color=c_opt)

# Panel C: GPU Utilization (Trace Busy/Span % & Peak nvidia-smi %)
util_cats = ["Trace Busy / Span\nUtilization (%)", "Peak nvidia-smi\nSampled Utilization (%)"]
xu = np.arange(len(util_cats))
r_ub = ax3.bar(xu - w / 2, [kernel_util_pct[0], int(base_util_series.max())], w,
               label="Baseline", color=c_base, edgecolor=c_dark, linewidth=1.1)
r_uo = ax3.bar(xu + w / 2, [kernel_util_pct[1], int(opt_util_series.max())], w,
               label="Optimized", color=c_opt, edgecolor=c_dark, linewidth=1.1)
ax3.set_title("(C) GPU Utilization Comparison", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax3.set_ylabel("GPU Utilization (%)", fontsize=10, fontweight="bold", color=c_gray)
ax3.set_xticks(xu)
ax3.set_xticklabels(util_cats, fontsize=9.5, fontweight="bold")
ax3.set_ylim(0, 118)
style_axes(ax3)
ax3.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
for bar in r_ub:
    h = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}%",
             ha="center", va="bottom", fontsize=9, fontweight="bold", color=c_base)
for bar in r_uo:
    h = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.1f}%",
             ha="center", va="bottom", fontsize=9, fontweight="bold", color=c_opt)

# Panel D: Kernel & Copy Time Composition (Stacked)
p_gemm = ax4.bar(modes, gemm_ms, width=0.45, label="GEMM (Compute-Bound)", color=c_blue, edgecolor=c_dark, linewidth=1.0)
p_elem = ax4.bar(modes, elem_ms, width=0.45, bottom=gemm_ms, label="Elementwise (ReLU/Mul/Add)", color=c_purple, edgecolor=c_dark, linewidth=1.0)
bot2 = np.array(gemm_ms) + np.array(elem_ms)
p_red = ax4.bar(modes, reduce_ms, width=0.45, bottom=bot2, label="Row Sum Reduction", color=c_slate, edgecolor=c_dark, linewidth=1.0)
bot3 = bot2 + np.array(reduce_ms)
p_cpy = ax4.bar(modes, copy_busy_ms, width=0.45, bottom=bot3, label="Memcpy Busy Time (HtoD + DtoH)", color=c_base, alpha=0.85, edgecolor=c_dark, linewidth=1.0)
ax4.set_title("(D) Total Kernel & Copy Busy Time Composition", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax4.set_ylabel("Cumulative Busy Time (ms)", fontsize=10, fontweight="bold", color=c_gray)
ax4.set_ylim(0, 250)
style_axes(ax4)
ax4.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5, loc="upper right")
for i, (kb, cb) in enumerate(zip(kernel_busy_ms, copy_busy_ms)):
    ax4.text(i, kb + cb + 4, f"Kernel: {kb:.2f} ms\nCopy: {cb:.2f} ms",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_dark,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))

plt.suptitle("Experiment 7: Profiling and GPU Utilization — Baseline vs. Optimized (RTX 5060 Ti)",
             fontsize=14, fontweight="bold", color=c_dark, y=0.995)
plt.tight_layout()
plt.savefig("images/performance_comparison_dashboard.png", dpi=200, bbox_inches="tight")
plt.close()


# ============================================================================
# 2. Profiler Timeline Breakdown & Idle Gap Reduction
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), facecolor="#FAFBFC")

b_win = ax1.bar(xm - w / 2, base_vals, w, label="Baseline (trace_baseline.json)", color=c_base, edgecolor=c_dark, linewidth=1.1)
b_opt = ax1.bar(xm + w / 2, opt_vals, w, label="Optimized (trace_optimized.json)", color=c_opt, edgecolor=c_dark, linewidth=1.1)
ax1.set_title("Profiler Window, Copy/Kernel Overlap & Idle Gaps", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax1.set_ylabel("Time (ms)", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_xticks(xm)
ax1.set_xticklabels(metrics, fontsize=9.2, fontweight="bold")
ax1.set_ylim(0, 255)
style_axes(ax1)
ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)
for bar in b_win:
    h = bar.get_height()
    ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=c_base)
for bar in b_opt:
    h = bar.get_height()
    ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=c_opt)

# Right panel: 200-batch execution time & speedup
bars_t = ax2.bar(modes, timed_total_s, width=0.44, color=[c_base, c_opt], edgecolor=c_dark, linewidth=1.2)
ax2.set_title("200-Batch End-to-End Execution Time (2.00x Speedup)", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax2.set_ylabel("Total Execution Time (s) — Lower is Better", fontsize=10.5, fontweight="bold", color=c_gray)
ax2.set_ylim(0, 4.7)
style_axes(ax2)
for bar, tot, pb, tp in zip(bars_t, timed_total_s, timed_per_batch_ms, timed_throughput):
    ax2.text(bar.get_x() + bar.get_width() / 2, tot + 0.12,
             f"{tot:.3f} s\n({pb:.2f} ms/batch | {tp:.1f} b/s)",
             ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=c_dark,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))

plt.suptitle("CUDA Stream Overlapping & Pinned Memory Impact on GPU Utilization",
             fontsize=13.5, fontweight="bold", color=c_dark, y=1.01)
plt.tight_layout()
plt.savefig("images/profiler_timeline_breakdown.png", dpi=200, bbox_inches="tight")
plt.close()


# ============================================================================
# 3. Kernel Classification & Host-Device Transfer Analysis
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), facecolor="#FAFBFC")

# Left: Pageable vs Pinned Copy Times
copy_cats = ["Memcpy HtoD\n(10 Profiled Calls)", "Memcpy DtoH\n(10 Profiled Calls)", "Total Copy\nBusy Time"]
xc = np.arange(len(copy_cats))
r_cb = ax1.bar(xc - w / 2, [htod_ms[0], dtoh_ms[0], copy_busy_ms[0]], w,
               label="Baseline (Pageable)", color=c_base, edgecolor=c_dark, linewidth=1.1)
r_co = ax1.bar(xc + w / 2, [htod_ms[1], dtoh_ms[1], copy_busy_ms[1]], w,
               label="Optimized (Pinned)", color=c_opt, edgecolor=c_dark, linewidth=1.1)
ax1.set_title("Host-Device Memory Transfer Latency (10 Batches)", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax1.set_ylabel("Transfer Time (ms) — Lower is Better", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_xticks(xc)
ax1.set_xticklabels(copy_cats, fontsize=9.5, fontweight="bold")
ax1.set_ylim(0, 138)
style_axes(ax1)
ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)
for bar in r_cb:
    h = bar.get_height()
    ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=c_base)
for bar in r_co:
    h = bar.get_height()
    ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=c_opt)

# Right: Kernel Breakdown (Compute-Bound vs Memory-Bound Hints)
k_cats = ["GEMM\n(cutlass_sgemm)\n[Compute-Bound]", "Elementwise\n(ReLU / Mul / Add)\n[Memory-Bound]", "Row Reduction\n(sum dim=1)\n[Memory-Bound]"]
xk = np.arange(len(k_cats))
r_kb = ax2.bar(xk - w / 2, [gemm_ms[0], elem_ms[0], reduce_ms[0]], w,
               label="Baseline", color=c_blue, edgecolor=c_dark, linewidth=1.1)
r_ko = ax2.bar(xk + w / 2, [gemm_ms[1], elem_ms[1], reduce_ms[1]], w,
               label="Optimized", color=c_purple, edgecolor=c_dark, linewidth=1.1)
ax2.set_title("GPU Kernel Breakdown by Operation Category", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax2.set_ylabel("Cumulative Kernel Time (ms)", fontsize=10.5, fontweight="bold", color=c_gray)
ax2.set_xticks(xk)
ax2.set_xticklabels(k_cats, fontsize=9, fontweight="bold")
ax2.set_ylim(0, 76)
style_axes(ax2)
ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)
for bar in r_kb:
    h = bar.get_height()
    ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=c_blue)
for bar in r_ko:
    h = bar.get_height()
    ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=c_purple)

plt.suptitle("Memory Transfer Optimization (Pageable vs. Pinned) & Kernel Execution Profile",
             fontsize=13.5, fontweight="bold", color=c_dark, y=1.01)
plt.tight_layout()
plt.savefig("images/kernel_and_transfer_analysis.png", dpi=200, bbox_inches="tight")
plt.close()


# ============================================================================
# 4. nvidia-smi Sampling Profile (Raw CSV Time Series)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9), facecolor="#FAFBFC")

t_base = np.arange(len(base_util_series)) * 0.1
t_opt = np.arange(len(opt_util_series)) * 0.1

ax1.plot(t_base, base_util_series, color=c_base, lw=1.6, label=f"Baseline (413 samples, peak {base_util_series.max()}%)")
ax1.plot(t_opt, opt_util_series, color=c_opt, lw=1.8, label=f"Optimized (183 samples, peak {opt_util_series.max()}%)")
ax1.set_title("nvidia-smi GPU Utilization Trace (100 ms Polling)", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax1.set_xlabel("Sampling Time (s) — Includes Idle/Startup Margins", fontsize=10, fontweight="bold", color=c_gray)
ax1.set_ylabel("GPU Core Utilization (%)", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_ylim(-3, 112)
style_axes(ax1)
ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)

ax2.plot(t_base, base_mem_series, color=c_base, lw=1.6, label=f"Baseline (peak {base_mem_series.max()} MiB)")
ax2.plot(t_opt, opt_mem_series, color=c_opt, lw=1.8, label=f"Optimized (peak {opt_mem_series.max()} MiB)")
ax2.set_title("nvidia-smi GPU Memory Usage Trace (MiB)", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax2.set_xlabel("Sampling Time (s) — Includes Idle/Startup Margins", fontsize=10, fontweight="bold", color=c_gray)
ax2.set_ylabel("VRAM Used (MiB)", fontsize=10.5, fontweight="bold", color=c_gray)
style_axes(ax2)
ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)

plt.suptitle("Board-Level nvidia-smi Telemetry (Baseline vs. Double-Buffered Optimized Run)",
             fontsize=13.5, fontweight="bold", color=c_dark, y=1.01)
plt.tight_layout()
plt.savefig("images/smi_utilization_profile.png", dpi=200, bbox_inches="tight")
plt.close()

print("Experiment 7 charts generated successfully.")
