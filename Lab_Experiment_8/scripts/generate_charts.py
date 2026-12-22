#!/usr/bin/env python3
"""
generate_charts.py - Generates benchmark visualizations for Experiment 8
Course: Parallel & GPU Computing (PGC) | Experiment 8: Mixed Precision Model Training

Reads empirical measurements directly from data/results.csv (using the latest
sweep row per (mode, batch_size), matching step5_compare.py) on an
NVIDIA GeForce RTX 5060 Ti running CIFAR-10.
"""

import csv
import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("images", exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]

# Muted engineering palette (consistent with Experiments 5-7)
c_fp32 = "#B85D43"     # Muted Terracotta (FP32)
c_amp = "#387864"      # Muted Sage Teal (AMP)
c_blue = "#2B5C8F"     # Deep Slate Blue
c_purple = "#5B5F97"   # Muted Indigo
c_dark = "#1E293B"     # Slate Dark
c_gray = "#475569"     # Slate Mid


def style_axes(ax):
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, linestyle=":", color="#E2E8F0", alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# Load latest row per (mode, batch_size) from data/results.csv
rows = {}
with open("data/results.csv", newline="") as f:
    for r in csv.DictReader(f):
        rows[(r["mode"], int(r["batch_size"]))] = r

batch_sizes = sorted({bs for (_, bs) in rows})
bs_labels = [str(bs) for bs in batch_sizes]
x = np.arange(len(batch_sizes))
w = 0.36

fp32_time = [float(rows[("FP32", bs)]["avg_epoch_s"]) for bs in batch_sizes]
amp_time = [float(rows[("AMP", bs)]["avg_epoch_s"]) for bs in batch_sizes]

fp32_mem = [float(rows[("FP32", bs)]["peak_mem_mb"]) for bs in batch_sizes]
amp_mem = [float(rows[("AMP", bs)]["peak_mem_mb"]) for bs in batch_sizes]

fp32_acc = [float(rows[("FP32", bs)]["final_acc"]) for bs in batch_sizes]
amp_acc = [float(rows[("AMP", bs)]["final_acc"]) for bs in batch_sizes]

speedups = [t32 / t16 for t32, t16 in zip(fp32_time, amp_time)]
mem_saved_pct = [100.0 * (1.0 - m16 / m32) for m32, m16 in zip(fp32_mem, amp_mem)]


# ============================================================================
# 1. Master 4-Panel Performance Dashboard
# ============================================================================
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10.8), facecolor="#FAFBFC")

# Panel A: Average Epoch Time
b1 = ax1.bar(x - w / 2, fp32_time, w, label="FP32 (Baseline)", color=c_fp32, edgecolor=c_dark, linewidth=1.0)
b2 = ax1.bar(x + w / 2, amp_time, w, label="AMP (FP16 + GradScaler)", color=c_amp, edgecolor=c_dark, linewidth=1.0)
ax1.set_title("(A) Average Time per Epoch Across Batch Sizes", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax1.set_xlabel("Batch Size", fontsize=10, fontweight="bold", color=c_gray)
ax1.set_ylabel("Avg Epoch Time (s) — Lower is Better", fontsize=10, fontweight="bold", color=c_gray)
ax1.set_xticks(x)
ax1.set_xticklabels(bs_labels, fontweight="bold")
ax1.set_ylim(0, 47)
style_axes(ax1)
ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
for bar in b1:
    h = bar.get_height()
    ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=c_fp32)
for bar in b2:
    h = bar.get_height()
    ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=c_amp)

# Panel B: Peak GPU Memory
b3 = ax2.bar(x - w / 2, fp32_mem, w, label="FP32 Peak Memory", color=c_fp32, edgecolor=c_dark, linewidth=1.0)
b4 = ax2.bar(x + w / 2, amp_mem, w, label="AMP Peak Memory", color=c_amp, edgecolor=c_dark, linewidth=1.0)
ax2.set_title("(B) Peak GPU Memory Allocated (MB)", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax2.set_xlabel("Batch Size", fontsize=10, fontweight="bold", color=c_gray)
ax2.set_ylabel("Peak Memory (MB) — Lower is Better", fontsize=10, fontweight="bold", color=c_gray)
ax2.set_xticks(x)
ax2.set_xticklabels(bs_labels, fontweight="bold")
ax2.set_ylim(0, 15200)
style_axes(ax2)
ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
for bar in b3:
    h = bar.get_height()
    ax2.annotate(f"{int(h)}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", color=c_fp32)
for bar in b4:
    h = bar.get_height()
    ax2.annotate(f"{int(h)}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", color=c_amp)

# Panel C: AMP Speedup Factor
sp_colors = [c_fp32 if s < 1.0 else (c_amp if s > 5.0 else c_blue) for s in speedups]
b5 = ax3.bar(bs_labels, speedups, width=0.52, color=sp_colors, edgecolor=c_dark, linewidth=1.0)
ax3.axhline(1.0, color=c_fp32, linestyle="--", linewidth=1.3, label="FP32 Parity (1.00x)")
ax3.set_title("(C) AMP Speedup Over FP32 (FP32 Time / AMP Time)", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax3.set_xlabel("Batch Size", fontsize=10, fontweight="bold", color=c_gray)
ax3.set_ylabel("Speedup Factor (x)", fontsize=10, fontweight="bold", color=c_gray)
ax3.set_ylim(0, 13.4)
style_axes(ax3)
ax3.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
for bar, val in zip(b5, speedups):
    ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}x",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_dark)

# Panel D: Test Accuracy Comparison
b6 = ax4.bar(x - w / 2, fp32_acc, w, label="FP32 Test Accuracy", color=c_blue, edgecolor=c_dark, linewidth=1.0)
b7 = ax4.bar(x + w / 2, amp_acc, w, label="AMP Test Accuracy", color=c_purple, edgecolor=c_dark, linewidth=1.0)
ax4.set_title("(D) Final Test Accuracy Across Batch Sizes (CIFAR-10, 5 Epochs)", fontsize=11.5, fontweight="bold", color=c_dark, pad=10)
ax4.set_xlabel("Batch Size", fontsize=10, fontweight="bold", color=c_gray)
ax4.set_ylabel("Test Accuracy (%)", fontsize=10, fontweight="bold", color=c_gray)
ax4.set_xticks(x)
ax4.set_xticklabels(bs_labels, fontweight="bold")
ax4.set_ylim(0, 88)
style_axes(ax4)
ax4.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
for bar in b6:
    h = bar.get_height()
    ax4.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=c_blue)
for bar in b7:
    h = bar.get_height()
    ax4.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=c_purple)

plt.suptitle("Experiment 8: Mixed Precision (FP16 AMP) vs. FP32 Training Dashboard (RTX 5060 Ti)",
             fontsize=14, fontweight="bold", color=c_dark, y=0.995)
plt.tight_layout()
plt.savefig("images/performance_comparison_dashboard.png", dpi=200, bbox_inches="tight")
plt.close()


# ============================================================================
# 2. AMP Speedup & Memory Savings Chart
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), facecolor="#FAFBFC")

bars_sp = ax1.bar(bs_labels, speedups, width=0.52, color=sp_colors, edgecolor=c_dark, linewidth=1.1)
ax1.axhline(1.0, color=c_fp32, linestyle="--", linewidth=1.4, label="FP32 Baseline (1.00x)")
ax1.set_title("AMP Speedup Over FP32 by Batch Size", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax1.set_xlabel("Batch Size", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_ylabel("Speedup Factor (x)", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_ylim(0, 13.5)
style_axes(ax1)
ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)
for bar, val in zip(bars_sp, speedups):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}x",
             ha="center", va="bottom", fontsize=9, fontweight="bold", color=c_dark)

bars_ms = ax2.bar(bs_labels, mem_saved_pct, width=0.52, color=c_amp, edgecolor=c_dark, linewidth=1.1)
ax2.set_title("GPU Peak Memory Saved by AMP (%)", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax2.set_xlabel("Batch Size", fontsize=10.5, fontweight="bold", color=c_gray)
ax2.set_ylabel("Memory Saved (%)", fontsize=10.5, fontweight="bold", color=c_gray)
ax2.set_ylim(0, 68)
style_axes(ax2)
for bar, val in zip(bars_ms, mem_saved_pct):
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%",
             ha="center", va="bottom", fontsize=9, fontweight="bold", color=c_dark)

plt.suptitle("Experiment 8: Speedup & Memory Savings Across Batch Sizes (32 to 4096)",
             fontsize=13.5, fontweight="bold", color=c_dark, y=1.01)
plt.tight_layout()
plt.savefig("images/amp_speedup_and_memory_savings.png", dpi=200, bbox_inches="tight")
plt.close()


# ============================================================================
# 3. Batch Scaling Curves (Epoch Time & Peak Memory vs Batch Size)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), facecolor="#FAFBFC")

ax1.plot(x, fp32_time, marker="o", markersize=8, lw=2.5, color=c_fp32, label="FP32 Avg Epoch Time")
ax1.plot(x, amp_time, marker="s", markersize=8, lw=2.5, color=c_amp, linestyle="--", label="AMP Avg Epoch Time")
ax1.set_title("Epoch Latency Scaling with Batch Size", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax1.set_xlabel("Batch Size", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_ylabel("Avg Time per Epoch (s)", fontsize=10.5, fontweight="bold", color=c_gray)
ax1.set_xticks(x)
ax1.set_xticklabels(bs_labels, fontweight="bold")
ax1.set_ylim(0, 46)
style_axes(ax1)
ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)
for xi, tf, ta in zip(x, fp32_time, amp_time):
    offset_f = (-8, -14) if xi == 0 else (0, 8)
    ax1.annotate(f"{tf:.2f}s", (xi, tf), xytext=offset_f, textcoords="offset points",
                 ha="center", fontsize=8.2, fontweight="bold", color=c_fp32)
    offset_a = (0, 8) if xi == 0 else (0, -14)
    ax1.annotate(f"{ta:.2f}s", (xi, ta), xytext=offset_a, textcoords="offset points",
                 ha="center", fontsize=8.2, fontweight="bold", color=c_amp)

ax2.plot(x, fp32_mem, marker="o", markersize=8, lw=2.5, color=c_fp32, label="FP32 Peak Memory")
ax2.plot(x, amp_mem, marker="s", markersize=8, lw=2.5, color=c_amp, linestyle="--", label="AMP Peak Memory")
ax2.set_title("Peak GPU Memory Scaling with Batch Size", fontsize=12, fontweight="bold", color=c_dark, pad=12)
ax2.set_xlabel("Batch Size", fontsize=10.5, fontweight="bold", color=c_gray)
ax2.set_ylabel("Peak Allocated GPU Memory (MB)", fontsize=10.5, fontweight="bold", color=c_gray)
ax2.set_xticks(x)
ax2.set_xticklabels(bs_labels, fontweight="bold")
ax2.set_ylim(0, 14800)
style_axes(ax2)
ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)
for xi, mf, ma in zip(x, fp32_mem, amp_mem):
    ax2.annotate(f"{int(mf)}", (xi, mf), xytext=(0, 8), textcoords="offset points",
                 ha="center", fontsize=8, fontweight="bold", color=c_fp32)
    ax2.annotate(f"{int(ma)}", (xi, ma), xytext=(0, -14), textcoords="offset points",
                 ha="center", fontsize=8, fontweight="bold", color=c_amp)

plt.suptitle("Batch Size Scaling Behavior: FP32 vs. Mixed Precision (AMP)",
             fontsize=13.5, fontweight="bold", color=c_dark, y=1.01)
plt.tight_layout()
plt.savefig("images/batch_scaling_time_and_memory.png", dpi=200, bbox_inches="tight")
plt.close()

print("Experiment 8 charts generated successfully.")
