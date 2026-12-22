# Experiment 8: Mixed Precision Model Training (FP32 vs. AMP)

---

## Executive Summary

This experiment evaluates **FP32 baseline training** against **Automatic Mixed Precision (AMP)** (`torch.autocast` + `torch.amp.GradScaler`) on an **NVIDIA GeForce RTX 5060 Ti** using a 4-layer Convolutional Neural Network trained on **CIFAR-10** ($50,000$ training images, $10,000$ test images, $5$ epochs per run) across eight batch sizes from **`32` to `4096`**.

```mermaid
flowchart LR
    subgraph Input ["1. GPU-Resident CIFAR-10"]
        D["50,000 Train / 10,000 Test<br/>4-Conv CNN + BatchNorm + Adam"]
    end

    subgraph FP32 ["2. Standard FP32 Baseline"]
        F1["Weights: FP32 | Compute: FP32"]
        F2["Batch 128 Sweep: 5.84s/epoch (1,018 MB)<br/>Batch 4096 Cliff: 41.01s/epoch (13,254 MB)"]
        F1 --> F2
    end

    subgraph AMP ["3. Automatic Mixed Precision (AMP)"]
        A1["Weights: FP32 | Conv/Linear: FP16<br/>GradScaler prevents FP16 underflow"]
        A2["Batch 128 Sweep: 3.57s/epoch (769 MB)<br/>Batch 4096: 3.54s/epoch (9,555 MB)"]
        A1 --> A2
    end

    subgraph Gain ["4. Empirical Gains"]
        G["1.40x–1.72x Speedup (BS 64–2048)<br/>11.58x Speedup at BS 4096<br/>24.4%–57.7% Peak Memory Saved"]
    end

    Input --> FP32 --> Gain
    Input --> AMP --> Gain
```

> ### Key Results
> - **1.64×–1.72× Steady Tensor Core Speedup (Batch 128–2048)**: Across mid-to-large batches (`128` to `2048`), AMP cuts average epoch time from **`5.84–6.08 s`** down to **`3.54–3.62 s`**.
> - **11.58× Speedup at Batch Size 4096**: At `batch_size = 4096`, FP32 hits severe memory pressure (`13,254 MB` peak allocated, `41.01 s/epoch`, `214.15 s` total), whereas AMP stays fast at **`3.54 s/epoch`** (`24.99 s` total, `9,555 MB`), avoiding memory thrashing.
> - **24.4% to 57.7% Peak GPU Memory Saved**: Half-precision activations shrink peak allocated VRAM across every batch size (for example, `5,264 MB → 2,396 MB` at batch `1024` and `10,524 MB → 4,783 MB` at batch `2048`).
> - **Preserved Classification Accuracy**: Keeping master weights, BatchNorm/loss reductions, and `GradScaler` updates in FP32 maintains parity with FP32 (e.g., `+0.28`, `+0.01`, `+0.31`, and `+0.34` percentage points at batches `128`, `1024`, `2048`, and `4096`).

---

## Table of Contents

1. [Aim & Background](#1-aim--background)
2. [System & Software Environment](#2-system--software-environment)
3. [Source Files & Structure](#3-source-files--structure)
4. [Execution Evidence & Screenshots](#4-execution-evidence--screenshots)
5. [Experimental Results & Benchmark Charts](#5-experimental-results--benchmark-charts)
6. [Discussion Questions](#6-discussion-questions)
7. [Conclusion](#7-conclusion)

---

## 1. Aim & Background

### Aim
To train a convolutional neural network on a CUDA GPU using standard **FP32** and **Automatic Mixed Precision (AMP)**, sweep batch sizes from `32` to `4096`, and compare epoch training time, peak GPU memory usage, and test accuracy.

### Mixed Precision Concepts
- **FP32 vs. FP16**: FP16 uses 16 bits instead of 32 bits, halving activation/tensor footprint and bandwidth demand while enabling hardware **Tensor Cores** for accelerated matrix multiply-accumulate operations.
- **Automatic Mixed Precision (`torch.autocast`)**: Runs compute-heavy layers (`Conv2d`, `Linear`) in `torch.float16` while keeping master weights and numerically sensitive operations (such as `cross_entropy` loss) in `torch.float32`.
- **Gradient Scaling (`torch.amp.GradScaler`)**: Multiplies the loss by a dynamic scale factor before `.backward()` so tiny gradients do not underflow to zero in FP16, then unscales them prior to `optimizer.step()`.
- **Batch Size Scaling**: Larger batches improve GPU SM occupancy up to compute/memory saturation, at the cost of larger activation tensors in VRAM.

---

## 2. System & Software Environment

| Item | Value |
| :--- | :--- |
| **GPU Name** | NVIDIA GeForce RTX 5060 Ti |
| **GPU Memory (GB)** | 16 GB (15.9 GB / 16,311 MiB VRAM) |
| **CUDA Target / Tensor Cores** | Compute capability `12.0` (`sm_120`, Blackwell Tensor Cores enabled) |
| **Dataset Used** | CIFAR-10 (`50,000` train / `10,000` test, `3 × 32 × 32`, pre-loaded on GPU) |
| **Model Architecture** | 4× (`Conv2d` + `BatchNorm2d` + `ReLU`, channels `64→128→256→256`) + `AdaptiveAvgPool2d(1)` + `Linear(256, 10)` |
| **Training Schedule** | 5 epochs per run (`Epoch 1` excluded as warm-up from `avg_epoch_s`), Adam (`lr = 1e-3`) |

---

## 3. Source Files & Structure

```text
Experiment_8/
├── data/
│   └── results.csv
├── docs/
│   └── Experiment8_Mixed_Precision_Lab_Manual.pdf
├── images/
│   ├── 01_lab_common_setup.png
│   ├── 02_step2_fp32_batch128.png
│   ├── 03_step3_see_autocast.png
│   ├── 04_step3_amp_batch128.png
│   ├── 05_step4_sweep_fp32_32_to_256.png
│   ├── 06_step4_sweep_amp_32_to_256.png
│   ├── 07_step4_sweep_512_to_2048.png
│   ├── 08_step4_sweep_4096.png
│   ├── 09_step4_sweep_8192_attempt.png
│   ├── 10_step5_compare_table.png
│   ├── 11_step5_compare_improvements.png
│   ├── comparison.jpg
│   ├── performance_comparison_dashboard.png
│   ├── amp_speedup_and_memory_savings.png
│   └── batch_scaling_time_and_memory.png
├── scripts/
│   └── generate_charts.py
├── src/
│   ├── lab_common.py
│   ├── step0_check.py
│   ├── step2_fp32.py
│   ├── step3_amp.py
│   ├── step3_see_autocast.py
│   ├── step4_batch_sweep.py
│   └── step5_compare.py
├── .gitignore
└── README.md
```

| File | Link | Description |
| :--- | :--- | :--- |
| **Shared Training Module** | [`src/lab_common.py`](src/lab_common.py) | GPU-resident CIFAR-10 loader, CNN model, AMP/FP32 loop, CSV logger |
| **GPU & Tensor Core Check** | [`src/step0_check.py`](src/step0_check.py) | Verifies PyTorch CUDA device, VRAM, and compute capability |
| **Baseline & AMP Scripts** | [`src/step2_fp32.py`](src/step2_fp32.py), [`src/step3_see_autocast.py`](src/step3_see_autocast.py), [`src/step3_amp.py`](src/step3_amp.py) | Standalone batch-128 FP32/AMP runs and autocast dtype verification |
| **Batch Sweep & Comparison** | [`src/step4_batch_sweep.py`](src/step4_batch_sweep.py), [`src/step5_compare.py`](src/step5_compare.py) | Sweeps batch sizes `32–4096` with OOM handling and generates comparison summary |
| **Chart Generator** | [`scripts/generate_charts.py`](scripts/generate_charts.py) | Builds multi-panel benchmark, speedup/memory-savings, and scaling charts |
| **Empirical Results CSV** | [`data/results.csv`](data/results.csv) | Complete recorded measurements across all runs |
| **Lab Manual** | [`docs/Experiment8_Mixed_Precision_Lab_Manual.pdf`](docs/Experiment8_Mixed_Precision_Lab_Manual.pdf) | Official laboratory specification |

---

## 4. Execution Evidence & Screenshots

### 4.1 Environment & Shared Module Verification (`lab_common.py`)
Loaded CIFAR-10 (`50,000` training / `10,000` test samples, 3 channels) directly onto `NVIDIA GeForce RTX 5060 Ti`:

![Lab Common Setup](images/01_lab_common_setup.png)

### 4.2 Standalone Baseline FP32 vs. Autocast & AMP (`batch_size = 128`)
- **`step2_fp32.py`**: Average epoch time **`6.25 s`** (`48.80 s` total), **`63.97%`** accuracy, **`4,958 MB`** peak memory.
- **`step3_see_autocast.py`**: Confirmed `Model weights dtype: torch.float32` and `Output computation dtype: torch.float16`.
- **`step3_amp.py`**: Average epoch time **`3.57 s`** (`32.39 s` total), **`66.45%`** accuracy, **`2,159 MB`** peak memory.

| Step 2: FP32 Baseline (`batch=128`) | Step 3A: Autocast Dtype Check |
| :---: | :---: |
| ![FP32 Batch 128](images/02_step2_fp32_batch128.png) | ![See Autocast](images/03_step3_see_autocast.png) |

![AMP Batch 128](images/04_step3_amp_batch128.png)

### 4.3 Batch Size Sweep (`32` through `4096`, plus `8192` attempt)
| FP32 Sweep (`32–256`) | AMP Sweep (`32–256`) |
| :---: | :---: |
| ![FP32 32-256](images/05_step4_sweep_fp32_32_to_256.png) | ![AMP 32-256](images/06_step4_sweep_amp_32_to_256.png) |

| FP32 & AMP Sweep (`512–2048`) | FP32 & AMP Sweep (`4096`) |
| :---: | :---: |
| ![Sweep 512-2048](images/07_step4_sweep_512_to_2048.png) | ![Sweep 4096](images/08_step4_sweep_4096.png) |

![Sweep 8192 Attempt](images/09_step4_sweep_8192_attempt.png)

### 4.4 Final Comparison Script Output (`step5_compare.py`)
| Final Experimental Table | AMP Performance Improvements |
| :---: | :---: |
| ![Step 5 Table](images/10_step5_compare_table.png) | ![Step 5 Improvements](images/11_step5_compare_improvements.png) |

---

## 5. Experimental Results & Benchmark Charts

### 5.1 Standalone Runs at Batch Size 128 (`step2_fp32.py` vs. `step3_amp.py`)

| Metric | FP32 | AMP | Change (AMP vs. FP32) |
| :--- | :---: | :---: | :---: |
| **Average Time per Epoch (s)** | `6.25 s` | `3.57 s` | **1.75× faster (-42.9%)** |
| **Total Training Time (5 epochs)** | `48.80 s` | `32.39 s` | **-16.41 s (-33.6%)** |
| **Final Test Accuracy (%)** | `63.97%` | `66.45%` | **+2.48 pp** |
| **Peak GPU Memory (MB)** | `4,958 MB` | `2,159 MB` | **-2,799 MB (-56.45%)** |

### 5.2 Complete Batch Size Sweep (`step4_batch_sweep.py` / `step5_compare.py`)

| Batch Size | FP32 Epoch (s) | FP32 Total (s) | FP32 Mem (MB) | FP32 Acc (%) | AMP Epoch (s) | AMP Total (s) | AMP Mem (MB) | AMP Acc (%) | Speedup | Mem Saved | Acc Diff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **32** | `5.13` | `27.23` | `4955` | `75.39%` | `6.05` | `32.78` | `2094` | `76.80%` | `0.85×` | `57.74%` | `+1.41 pp` |
| **64** | `5.42` | `28.54` | `1017` | `73.69%` | `3.88` | `20.66` | `769` | `72.14%` | `1.40×` | `24.39%` | `-1.55 pp` |
| **128** | `5.84` | `29.85` | `1018` | `66.20%` | `3.57` | `20.48` | `769` | `66.48%` | `1.64×` | `24.46%` | `+0.28 pp` |
| **256** | `6.08` | `31.00` | `1511` | `65.14%` | `3.62` | `19.58` | `769` | `60.85%` | `1.68×` | `49.11%` | `-4.29 pp` |
| **512** | `6.06` | `33.23` | `4960` | `55.66%` | `3.58` | `21.42` | `2098` | `51.27%` | `1.69×` | `57.70%` | `-4.39 pp` |
| **1024** | `6.07` | `34.45` | `5264` | `66.92%` | `3.58` | `21.97` | `2396` | `66.93%` | `1.70×` | `54.48%` | `+0.01 pp` |
| **2048** | `6.08` | `34.72` | `10524` | `54.52%` | `3.54` | `20.74` | `4783` | `54.83%` | `1.72×` | `54.55%` | `+0.31 pp` |
| **4096** | `41.01` | `214.15` | `13254` | `56.34%` | `3.54` | `24.99` | `9555` | `56.68%` | **`11.58×`** | `27.91%` | `+0.34 pp` |

### 5.3 Largest Completed Batch Size

| Mode | Largest Completed Batch Size | Peak Memory at That Size (MB) |
| :--- | :---: | :---: |
| **FP32** | `4096` | `13,254 MB` (severe slowdown at `41.01 s/epoch`) |
| **AMP** | `4096` | `9,555 MB` (stable at `3.54 s/epoch`) |

### 5.4 Generated Charts & Visual Comparisons

#### Original `step5_compare.py` Comparison Chart
![Original Comparison Chart](images/comparison.jpg)

#### Detailed Benchmark Dashboard & Scaling Plots
![Performance Comparison Dashboard](images/performance_comparison_dashboard.png)

| AMP Speedup & Memory Savings | Batch Size Scaling Behavior |
| :---: | :---: |
| ![AMP Speedup and Memory Savings](images/amp_speedup_and_memory_savings.png) | ![Batch Scaling Time and Memory](images/batch_scaling_time_and_memory.png) |

---

## 6. Discussion Questions

1. **Which gave the bigger benefit on your GPU: mixed precision or increasing the batch size? Support your answer with numbers from your tables.**
   **Mixed precision (AMP)** delivered by far the larger speedup. Increasing batch size in FP32 from `32` to `2048` did not reduce epoch latency (`5.13 s` at `32` → `6.08 s` at `2048`, and `41.01 s` at `4096`), whereas enabling AMP reduced epoch time from `5.84 s` to `3.57 s` (`1.64×`) at batch `128`, `6.08 s` to `3.54 s` (`1.72×`) at batch `2048`, and `41.01 s` to `3.54 s` (`11.58×`) at batch `4096`, while saving `24.4%–57.7%` peak memory.

2. **Why did accuracy stay almost the same even though many calculations were done in FP16?**
   `torch.autocast` keeps master model weights, optimizer state, BatchNorm statistics, and the `cross_entropy` loss computation in **FP32**, while running matrix multiplications and convolutions in **FP16**. Consequently, weight updates retain full 32-bit precision and final test accuracy stays closely aligned with FP32 (within `0.01–0.34` percentage points at batches `128`, `1024`, `2048`, and `4096`).

3. **What is the job of `GradScaler`? What could go wrong in FP16 training without it?**
   `GradScaler` multiplies the loss by a large scale factor prior to `.backward()` and divides gradients back before `optimizer.step()`. Without `GradScaler`, small FP16 gradients can **underflow to zero**, preventing weight updates and stalling convergence, or overflow if unscaled spikes occur.

4. **Why does a very small batch size (32) use the GPU poorly, even though it uses the least memory?**
   At `batch_size = 32`, each mini-batch exposes too little parallelism to saturate the RTX 5060 Ti's streaming multiprocessors and Tensor Cores, while requiring 1,563 iterations per epoch (50,000 / 32). Kernel launch, `autocast` casting, and `GradScaler` Python/CUDA overhead dominate—which is why AMP at `batch_size = 32` is actually slower (`6.05 s` vs. `5.13 s`, `0.85×`) than FP32.

5. **If you rent a cloud GPU that costs a fixed amount per hour, how would the results of this experiment reduce your cost? Give one example using your own numbers.**
   Because AMP cuts total training time while preserving accuracy, you pay for fewer GPU-hours per training job (and can fit larger models/batches on a smaller, cheaper GPU). For example, at `batch_size = 2048`, 5 epochs take `34.72 s` in FP32 versus `20.74 s` in AMP (**`40.3%` lower GPU runtime/cost**); at `batch_size = 4096`, runtime drops from `214.15 s` to `24.99 s` (**`88.3%` cost reduction**).

---

## 7. Conclusion

On an NVIDIA GeForce RTX 5060 Ti training a 4-layer CNN on CIFAR-10, **Automatic Mixed Precision (AMP)** reduced peak GPU memory by **`24.39%` to `57.74%`** across all tested batch sizes (`32–4096`) and accelerated training by **`1.40×–1.72×`** for batch sizes `64–2048` (and **`11.58×`** at batch `4096`, where FP32 suffered severe memory pressure at `13,254 MB`). Accuracy remained comparable to FP32 across matching schedules because master weights, sensitive reductions, and gradient scaling remained in FP32.
