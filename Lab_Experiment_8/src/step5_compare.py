import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Read results.csv (if a run was repeated, the latest row is used)
rows = {}
with open("results.csv") as f:
    for r in csv.DictReader(f):
        rows[(r["mode"], int(r["batch_size"]))] = r

batch_sizes = sorted({bs for (_, bs) in rows})


def num(r, key):
    try:
        return float(r[key])
    except (ValueError, TypeError):
        return None


def get(mode, bs, key):
    r = rows.get((mode, bs))
    v = num(r, key) if r else None
    return v if v is not None else 0


print("FINAL EXPERIMENTAL RESULTS")
print("=" * 72)
print(
    f"{'Batch':>6} | {'Mode':>5} | {'Avg Time':>9} | {'Total Time':>10} | "
    f"{'Accuracy':>9} | {'Memory MB':>9}"
)
print("-" * 72)
for bs in batch_sizes:
    for mode in ("FP32", "AMP"):
        r = rows.get((mode, bs))
        if r:
            print(
                f"{bs:>6} | {mode:>5} | {r['avg_epoch_s']:>9} | {r['total_s']:>10} | "
                f"{r['final_acc'] + '%':>9} | {r['peak_mem_mb']:>9}"
            )

print("\nAMP PERFORMANCE IMPROVEMENTS")
print("=" * 48)
for bs in batch_sizes:
    t32, t16 = get("FP32", bs, "avg_epoch_s"), get("AMP", bs, "avg_epoch_s")
    m32, m16 = get("FP32", bs, "peak_mem_mb"), get("AMP", bs, "peak_mem_mb")
    a32, a16 = get("FP32", bs, "final_acc"), get("AMP", bs, "final_acc")
    if t32 and t16 and m32 and m16:
        print(f"\nBatch size: {bs}")
        print(f"Speed-up: {t32 / t16:.2f}x")
        print(f"Memory saved: {100 * (1 - m16 / m32):.2f}%")
        print(f"Accuracy difference: {a16 - a32:+.2f} percentage points")

print()
for mode in ("FP32", "AMP"):
    ok = [bs for bs in batch_sizes if get(mode, bs, "avg_epoch_s") > 0]
    print(f"Largest batch size that fits ({mode}):", max(ok) if ok else "none")

# 3-panel comparison chart
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
w = 0.38
specs = [
    (axes[0], "avg_epoch_s", "Training Time Comparison", "Seconds"),
    (axes[1], "peak_mem_mb", "GPU Memory Comparison", "MB"),
    (axes[2], "final_acc", "Test Accuracy Comparison", "Accuracy (%)"),
]
for ax, key, title, ylabel in specs:
    for k, mode in enumerate(("FP32", "AMP")):
        vals = [get(mode, bs, key) for bs in batch_sizes]
        ax.bar([i + k * w for i in range(len(batch_sizes))], vals, w, label=mode)
    ax.set_xticks([i + w / 2 for i in range(len(batch_sizes))])
    ax.set_xticklabels(batch_sizes)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig("comparison.png", dpi=150)
print("\nComparison chart saved: comparison.png")
print("Analysis completed successfully.")
