import gc
import torch
from lab_common import EPOCHS, run_experiment, save_result

BATCH_SIZES = [32, 64, 128, 256, 512, 1024, 2048, 4096]

for use_amp in (False, True):
    for bs in BATCH_SIZES:
        label = "AMP" if use_amp else "FP32"
        print("=" * 46)
        print(f"STARTING {label} | BATCH SIZE = {bs}")
        print("=" * 46)
        try:
            result = run_experiment(use_amp, bs)
        except torch.cuda.OutOfMemoryError:
            result = None
        if result is None:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[{label}] batch={bs} -> OUT OF MEMORY")
            result = {
                "mode": label,
                "batch_size": bs,
                "epochs": EPOCHS,
                "avg_epoch_s": "OOM",
                "total_s": "OOM",
                "final_acc": "OOM",
                "peak_mem_mb": "OOM",
            }
        else:
            print(f"\nRESULT: {result}")
        save_result(result)
        print("Saved to results.csv\n")

print("=" * 46)
print("BATCH SIZE SWEEP COMPLETED")
print("=" * 46)
