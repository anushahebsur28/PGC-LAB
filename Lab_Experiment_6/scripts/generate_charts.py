#!/usr/bin/env python3
"""
generate_charts.py - Generates benchmark performance charts for Experiment 6
Course: Parallel & GPU Computing (PGC) | Experiment 6: Memory Optimization in CUDA

Uses empirical measurements recorded across 3 complete runs (plus the supplementary
transpose-only validation run) on an NVIDIA GeForce RTX 5060 Ti (sm_120).
"""

import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("images", exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]

# ============================================================================
# Empirical Benchmark Data (NVIDIA GeForce RTX 5060 Ti, sm_120)
# ============================================================================
runs = ["Run 1", "Run 2", "Run 3", "Average"]

# Part A: 4096 x 4096 Matrix Transpose (Block 32x32, Grid 128x128)
uncoalesced_ms = [0.791, 0.822, 0.814, 0.809]
coalesced_ms = [0.455, 0.447, 0.429, 0.444]

uncoalesced_bw = [169.65, 163.28, 164.85, 165.93]
coalesced_bw = [294.91, 300.29, 312.94, 302.71]

transpose_speedups = [1.74, 1.84, 1.90, 1.83]

# Supplementary initial transpose-only validation (excluded from 3-run averages)
supp_uncoalesced_ms = 0.823
supp_coalesced_ms = 0.423
supp_uncoalesced_bw = 163.00
supp_coalesced_bw = 317.00
supp_speedup = 1.94

# Part B: 1024 x 1024 Naive Matrix Multiplication
matmul_ms = [1.546, 1.527, 1.516, 1.530]
matmul_gflops = [1388.80, 1406.63, 1416.18, 1403.87]

# Muted engineering palette (consistent with Experiment 5)
c_uncoal = "#B85D43"   # Muted Terracotta (Uncoalesced)
c_coal = "#387864"     # Muted Sage Teal (Coalesced)
c_blue = "#2B5C8F"     # Deep Slate Blue
c_purple = "#5B5F97"   # Muted Indigo
c_slate = "#64748B"    # Slate Gray
c_dark = "#1E293B"     # Slate Dark
c_gray = "#475569"     # Slate Mid


def style_axes(ax):
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, linestyle=":", color="#E2E8F0", alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================================
# 1. Master 4-Panel Performance Dashboard
# ============================================================================
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15.5, 10.5), facecolor="#FAFBFC")

x = np.arange(len(runs))
w = 0.35

# Panel A: Transpose Execution Time
b1 = ax1.bar(x - w / 2, uncoalesced_ms, w, label="Uncoalesced (Global Strided Write)", color=c_uncoal, edgecolor=c_dark, linewidth=1.1)
b2 = ax1.bar(x + w / 2, coalesced_ms, w, label="Coalesced (Shared Memory + Padding)", color=c_coal, edgecolor=c_dark, linewidth=1.1)
ax1.set_title("(A) Part A: Matrix Transpose Time (4096 x 4096)", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax1.set_ylabel("Execution Time (ms) — Lower is Better", fontsize=10, fontweight="bold", color=c_gray)
ax1.set_xticks(x)
ax1.set_xticklabels(runs, fontweight="bold")
ax1.set_ylim(0, 1.02)
style_axes(ax1)
ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)

for bar in b1:
    h = bar.get_height()
    ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=c_uncoal)
for bar in b2:
    h = bar.get_height()
    ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=c_coal)

# Panel B: Transpose Effective Bandwidth
b3 = ax2.bar(x - w / 2, uncoalesced_bw, w, label="Uncoalesced BW (GB/s)", color=c_uncoal, edgecolor=c_dark, linewidth=1.1)
b4 = ax2.bar(x + w / 2, coalesced_bw, w, label="Coalesced BW (GB/s)", color=c_coal, edgecolor=c_dark, linewidth=1.1)
ax2.set_title("(B) Part A: Effective Memory Bandwidth (GB/s)", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax2.set_ylabel("Bandwidth (GB/s) — Higher is Better", fontsize=10, fontweight="bold", color=c_gray)
ax2.set_xticks(x)
ax2.set_xticklabels(runs, fontweight="bold")
ax2.set_ylim(0, 365)
style_axes(ax2)
ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)

for bar in b3:
    h = bar.get_height()
    ax2.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=c_uncoal)
for bar in b4:
    h = bar.get_height()
    ax2.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=c_coal)

# Panel C: Coalesced Transpose Speedup
speedup_colors = [c_blue, c_blue, c_blue, c_coal]
b5 = ax3.bar(runs, transpose_speedups, width=0.45, color=speedup_colors, edgecolor=c_dark, linewidth=1.1)
ax3.axhline(1.0, color=c_uncoal, linestyle="--", linewidth=1.4, label="Uncoalesced Baseline (1.00x)")
ax3.set_title("(C) Part A: Coalesced vs. Uncoalesced Speedup", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax3.set_ylabel("Speedup Factor (x)", fontsize=10, fontweight="bold", color=c_gray)
ax3.set_ylim(0, 2.35)
style_axes(ax3)
ax3.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)

for bar, val in zip(b5, transpose_speedups):
    ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.2f}x",
             ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=c_dark,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))

# Panel D: Naive Matrix Multiplication GFLOPS
matmul_colors = [c_purple, c_purple, c_purple, c_blue]
b6 = ax4.bar(runs, matmul_gflops, width=0.45, color=matmul_colors, edgecolor=c_dark, linewidth=1.1)
ax4.set_title("(D) Part B: Naive Matrix Multiplication Throughput (1024 x 1024)", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax4.set_ylabel("Compute Throughput (GFLOPS)", fontsize=10, fontweight="bold", color=c_gray)
ax4.set_ylim(1200, 1480)
style_axes(ax4)

for bar, gf, ms in zip(b6, matmul_gflops, matmul_ms):
    ax4.text(bar.get_x() + bar.get_width() / 2, gf + 8, f"{gf:.2f} GFLOPS\n({ms:.3f} ms)",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_dark,
             bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))

plt.suptitle("Experiment 6: Memory Optimization in CUDA — Performance Dashboard (RTX 5060 Ti)",
             fontsize=14, fontweight="bold", color=c_dark, y=0.995)
plt.tight_layout()
plt.savefig("images/performance_comparison_dashboard.png", dpi=200, bbox_inches="tight")
plt.close()

# ============================================================================
# 2. Matrix Transpose Execution Time & Bandwidth Comparison
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), facecolor="#FAFBFC")

r1 = ax1.bar(x - w / 2, uncoalesced_ms, w, label="Uncoalesced Transpose", color=c_uncoal, edgecolor=c_dark, linewidth=1.1)
r2 = ax1.bar(x + w / 2, coalesced_ms, w, label="Coalesced Transpose (Shared Mem)", color=c_coal, edgecolor=c_dark, linewidth=1.1)
ax1.set_title("Execution Time: Uncoalesced vs. Coalesced (4096 x 4096)", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax1.set_ylabel("Execution Time (ms) — Lower is Better", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_xticks(x)
ax1.set_xticklabels(runs, fontweight="bold")
ax1.set_ylim(0, 1.02)
style_axes(ax1)
ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)

for bar in r1:
    h = bar.get_height()
    ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=c_uncoal)
for bar in r2:
    h = bar.get_height()
    ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=c_coal)

r3 = ax2.bar(x - w / 2, uncoalesced_bw, w, label="Uncoalesced Bandwidth", color=c_uncoal, edgecolor=c_dark, linewidth=1.1)
r4 = ax2.bar(x + w / 2, coalesced_bw, w, label="Coalesced Bandwidth", color=c_coal, edgecolor=c_dark, linewidth=1.1)
ax2.set_title("Effective Memory Bandwidth: Uncoalesced vs. Coalesced", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax2.set_ylabel("Effective Bandwidth (GB/s) — Higher is Better", fontsize=10.5, fontweight="bold", color=c_gray)
ax2.set_xticks(x)
ax2.set_xticklabels(runs, fontweight="bold")
ax2.set_ylim(0, 365)
style_axes(ax2)
ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)

for bar in r3:
    h = bar.get_height()
    ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=c_uncoal)
for bar in r4:
    h = bar.get_height()
    ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=c_coal)

plt.suptitle("Part A: Global Memory Coalescing & Shared-Memory Tiling Impact",
             fontsize=13.5, fontweight="bold", color=c_dark, y=1.01)
plt.tight_layout()
plt.savefig("images/transpose_execution_and_bandwidth.png", dpi=200, bbox_inches="tight")
plt.close()

# ============================================================================
# 3. Transpose Speedup Analysis (Including Supplementary Validation Note)
# ============================================================================
sp_labels = ["Run 1", "Run 2", "Run 3", "3-Run\nAverage", "Initial Validation*\n(Transpose-Only)"]
sp_values = transpose_speedups + [supp_speedup]
sp_colors = [c_blue, c_blue, c_blue, c_coal, c_slate]

fig, ax = plt.subplots(figsize=(9.2, 5.2), facecolor="#FAFBFC")
bars = ax.bar(sp_labels, sp_values, width=0.48, color=sp_colors, edgecolor=c_dark, linewidth=1.2)
ax.axhline(1.0, color=c_uncoal, linestyle="--", linewidth=1.5, label="Uncoalesced Baseline (1.00x)")
ax.set_title("Matrix Transpose Speedup: Coalesced vs. Uncoalesced (4096 x 4096)", fontsize=13, fontweight="bold", color=c_dark, pad=14)
ax.set_ylabel("Speedup Factor (x)", fontsize=10.5, fontweight="bold", color=c_gray)
ax.set_ylim(0, 2.35)
style_axes(ax)
ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)

for bar, val in zip(bars, sp_values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.2f}x",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color=c_dark,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=1))

fig.text(0.5, -0.02, "*Initial transpose-only validation (0.823 ms vs 0.423 ms) is supplementary and excluded from the 3-run average (1.83x).",
         ha="center", fontsize=8.5, style="italic", color=c_gray)

plt.tight_layout()
plt.savefig("images/transpose_speedup_analysis.png", dpi=200, bbox_inches="tight")
plt.close()

# ============================================================================
# 4. Naive Matrix Multiplication Performance (Part B)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), facecolor="#FAFBFC")

mm_colors = [c_purple, c_purple, c_purple, c_blue]
b_ms = ax1.bar(runs, matmul_ms, width=0.45, color=mm_colors, edgecolor=c_dark, linewidth=1.1)
ax1.set_title("Naive MatMul Execution Time (1024 x 1024)", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax1.set_ylabel("Execution Time (ms) — Lower is Better", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_ylim(1.40, 1.62)
style_axes(ax1)

for bar, val in zip(b_ms, matmul_ms):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:.3f} ms",
             ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=c_dark,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))

b_gf = ax2.bar(runs, matmul_gflops, width=0.45, color=mm_colors, edgecolor=c_dark, linewidth=1.1)
ax2.set_title("Naive MatMul Compute Throughput (GFLOPS)", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax2.set_ylabel("Performance (GFLOPS) — Higher is Better", fontsize=10.5, fontweight="bold", color=c_gray)
ax2.set_ylim(1300, 1465)
style_axes(ax2)

for bar, val in zip(b_gf, matmul_gflops):
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 5, f"{val:.2f}",
             ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=c_dark,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))

plt.suptitle("Part B: Naive CUDA Matrix Multiplication Across Complete Runs (1024 x 1024)",
             fontsize=13.5, fontweight="bold", color=c_dark, y=1.01)
plt.tight_layout()
plt.savefig("images/naive_matmul_performance.png", dpi=200, bbox_inches="tight")
plt.close()

print("Experiment 6 charts generated successfully.")
