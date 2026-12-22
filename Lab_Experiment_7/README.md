# Experiment 7: Profiling and GPU Utilization

---

## Executive Summary

This experiment profiles a batch-based CUDA workload on an **NVIDIA GeForce RTX 5060 Ti** using **PyTorch Profiler** (`torch.profiler`), **Perfetto**, and **`nvidia-smi`** telemetry to identify host-to-device memory transfer bottlenecks and GPU idle gaps, and then evaluates an optimized asynchronous pipeline that overlaps data transfers with kernel execution.

Two execution modes are benchmarked across **200 timed batches** ($16384 \times 1024$ Float32, **67 MB/batch**, 3 repetitions of GEMM + ReLU + in-place `mul_`/`add_` + row-wise sum reduction) and profiled over **10 batches**:
1. **Baseline (`--mode baseline`)**: Pageable host memory, single default CUDA stream (`stream 7`), blocking HtoD/DtoH copies.
2. **Optimized (`--mode optimized`)**: Pinned host memory (`pin_memory()`), dedicated copy and compute CUDA streams (`stream 29` and `stream 33`), **double buffering** across two device buffers, `non_blocking=True` transfers, and `torch.cuda.Event` synchronization.

```mermaid
flowchart LR
    subgraph Baseline ["Baseline (Single Stream + Pageable)"]
        direction TB
        B1["Pageable HtoD Copy<br/>115.92 ms (10 calls)"] --> B2["Compute Kernels<br/>94.48 ms"]
        B2 --> B3["Blocking DtoH + Idle Gaps<br/>109.13 ms gaps > 50 us"]
        B3 --> B4["Window: 219.46 ms<br/>Busy/Span Util: 43.1%"]
    end

    subgraph Optimized ["Optimized (2 Streams + Pinned + Double Buffer)"]
        direction TB
        O1["Copy Stream (stream 29)<br/>Pinned HtoD: 49.77 ms"] ---|"38.38 ms Overlap<br/>CUDA Events (copied / freed)"| O2["Compute Stream (stream 33)<br/>Kernels: 94.33 ms"]
        O1 --> O3["Idle Gaps > 50 us: 1.67 ms<br/>Window: 109.26 ms"]
        O2 --> O3
        O3 --> O4["Busy/Span Util: 86.3%<br/>2.00x End-to-End Speedup"]
    end

    Baseline -->|"Pinned Memory + Double Buffering"| Optimized
```

> ### Key Results
> - **2.00× End-to-End Workload Speedup**: Across 200 timed batches, total execution drops from **`3.890 s`** (`19.45 ms/batch`, `51.4 batches/s`) to **`1.947 s`** (`9.73 ms/batch`, `102.7 batches/s`) while preserving an identical checksum (`4.198830e+09`).
> - **2.00× GPU Utilization (Busy/Span) Gain**: Within the 10-batch profiled window, total span shrinks from **`219.46 ms`** to **`109.26 ms`**, doubling GPU kernel busy/span utilization from **`43.1%`** to **`86.3%`**.
> - **38.38 ms of Copy/Kernel Overlap**: Asynchronous copy and compute streams achieve **`38.38 ms`** of concurrent execution (`0.00 ms` in baseline), slashing total `>50 µs` kernel-to-kernel idle gaps by **98.5%** (from **`109.13 ms`** down to **`1.67 ms`**).
> - **2.33× Faster Host-to-Device Copies**: Switching from pageable to pinned host memory reduces 10-batch `Memcpy HtoD` time from **`115.92 ms`** to **`49.77 ms`**.

---

## Table of Contents

1. [Aim & Experiment Overview](#1-aim--experiment-overview)
2. [Software, Hardware & Repository Structure](#2-software-hardware--repository-structure)
3. [Implementation Details](#3-implementation-details)
4. [Execution Procedure](#4-execution-procedure)
5. [Execution Evidence & Perfetto Timelines](#5-execution-evidence--perfetto-timelines)
6. [Measured Profiler Results, `nvidia-smi` & Charts](#6-measured-profiler-results-nvidia-smi--charts)
7. [Kernel Behavior & Bottleneck Analysis](#7-kernel-behavior--bottleneck-analysis)
8. [Conclusions](#8-conclusions)

---

## 1. Aim & Experiment Overview

### Aim
To profile a batch-based GPU workload, quantify time spent in host/device memory transfers and idle GPU gaps, and evaluate an optimized implementation that overlaps data transfer with computation.

### Architectural Comparison

| Aspect | Baseline (`--mode baseline`) | Optimized (`--mode optimized`) |
| :--- | :--- | :--- |
| **Host Memory** | Pageable host memory | Pinned host memory (`pin_memory()`) |
| **CUDA Streams** | Default / single stream execution | Separate copy (`copy_s`) and compute (`comp_s`) streams |
| **Buffering** | Sequential single-buffer batch handling | Two device buffers (double buffering, `buf[0]` & `buf[1]`) |
| **Transfers** | Blocking `.cuda()` / `.cpu()` transfers | `non_blocking=True` asynchronous transfers |
| **Synchronization** | Implicit blocking stream behavior | `torch.cuda.Event` (`copied[k]`, `freed[k]`) coordination |

The optimized path prefetches batch $i+1$ on the copy stream while the compute stream processes batch $i$. CUDA events ensure a device buffer is never overwritten before its previous computation completes (`copy_s.wait_event(freed[k])`), and computation waits only for its own batch's copy (`comp_s.wait_event(copied[k])`).

---

## 2. Software, Hardware & Repository Structure

### Environment Requirements
- **Execution GPU**: NVIDIA GeForce RTX 5060 Ti (with working NVIDIA driver and `nvidia-smi`)
- **Runtime**: Python 3.9+ with CUDA-enabled PyTorch (`torch.profiler`)
- **Timeline Inspection**: [Perfetto UI](https://ui.perfetto.dev/) for Chrome trace visualization (`trace_baseline.json`, `trace_optimized.json`)

### Folder Structure

```text
Experiment_7/
├── data/
│   ├── smi_baseline.csv
│   ├── smi_optimized.csv
│   ├── trace_baseline.json
│   └── trace_optimized.json
├── images/
│   ├── 01_baseline_execution.png
│   ├── 02_optimized_execution.png
│   ├── 03_trace_comparison.png
│   ├── 04_perfetto_baseline_timeline.png
│   ├── 05_perfetto_optimized_timeline.png
│   ├── performance_comparison_dashboard.png
│   ├── profiler_timeline_breakdown.png
│   ├── kernel_and_transfer_analysis.png
│   └── smi_utilization_profile.png
├── scripts/
│   └── generate_charts.py
├── src/
│   ├── analyze_trace.py
│   └── gpu_workload.py
├── .gitignore
└── README.md
```

| File | Link | Description |
| :--- | :--- | :--- |
| **Workload Runner** | [`src/gpu_workload.py`](src/gpu_workload.py) | Baseline & double-buffered CUDA stream workload + PyTorch profiler export |
| **Trace Analyzer** | [`src/analyze_trace.py`](src/analyze_trace.py) | Parses Chrome trace `X` events to compute busy/span utilization, overlap, and gaps |
| **Chart Generator** | [`scripts/generate_charts.py`](scripts/generate_charts.py) | Generates comparison dashboards, timeline breakdowns, and `nvidia-smi` plots |
| **Profiler Traces** | [`data/trace_baseline.json`](data/trace_baseline.json), [`data/trace_optimized.json`](data/trace_optimized.json) | Captured 10-batch Chrome JSON traces for Perfetto and `analyze_trace.py` |
| **Telemetry Logs** | [`data/smi_baseline.csv`](data/smi_baseline.csv), [`data/smi_optimized.csv`](data/smi_optimized.csv) | Board-level `nvidia-smi` utilization & VRAM logs sampled at `100 ms` intervals |

---

## 3. Implementation Details

- **`src/gpu_workload.py`**:
  - Defines `make_host_batches()`, `make_weights()`, `compute()`, `run_baseline()`, and `run_optimized()`.
  - Each batch ($16,384 \times 1,024$ Float32 = `67 MB`) executes `reps = 3` iterations of:
    1. Matrix multiplication (`y = y @ w` $\rightarrow$ `cutlass_80_simt_sgemm_128x128_8x4_nn`)
    2. ReLU activation (`torch.relu(y)`)
    3. In-place scaling & bias (`y.mul_(0.5).add_(1.0)`)
    4. Row-wise sum reduction (`y.sum(dim=1)`)
  - Defaults: `--batches 200`, `--rows 16384`, `--cols 1024`, `--reps 3`, `--profile-batches 10` (profiling runs as a separate 10-batch pass after the 200-batch timed benchmark).
- **`src/analyze_trace.py`**:
  - Reads Chrome trace events with phase `"X"`.
  - Merges overlapping `kernel` and `gpu_memcpy`/`gpu_memset` intervals, computes kernel busy time divided by the profiled window span, calculates `copy`/`kernel` overlap duration, and counts kernel-to-kernel idle gaps exceeding `50 µs`.
  - Labels kernels via name hints (`gemm`, `sgemm`, `cutlass`, `cublas`, `conv`, `wmma` $\rightarrow$ `compute-bound`; all others $\rightarrow$ `memory-bound`).

---

## 4. Execution Procedure

```powershell
# 1. Verify environment and CUDA device
python --version
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"

# 2. Run Baseline (Terminal 1: nvidia-smi sampler | Terminal 2: workload)
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
python gpu_workload.py --mode baseline --profile

# 3. Run Optimized (Terminal 1: nvidia-smi sampler | Terminal 2: workload)
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
python gpu_workload.py --mode optimized --profile

# 4. Compare baseline and optimized profiler traces
python analyze_trace.py trace_baseline.json trace_optimized.json
```

---

## 5. Execution Evidence & Perfetto Timelines

### 5.1 Baseline Execution (`--mode baseline --profile`)
Total timed execution is **`3.890 s`** (`19.45 ms/batch`, `51.4 batches/s`). `Memcpy HtoD (Pageable -> Device)` takes **`115.915 ms`** across 10 profiled calls (**`55.08%`** of self CUDA time):

![Baseline Execution Output](images/01_baseline_execution.png)

---

### 5.2 Optimized Execution (`--mode optimized --profile`)
Total timed execution drops to **`1.947 s`** (`9.73 ms/batch`, `102.7 batches/s` — a **`2.00×`** end-to-end speedup). `Memcpy HtoD (Pinned -> Device)` completes in **`49.768 ms`** across 10 profiled calls (**`34.50%`** of self CUDA time):

![Optimized Execution Output](images/02_optimized_execution.png)

---

### 5.3 Trace Analyzer Comparison (`analyze_trace.py`)
Side-by-side comparison of `trace_baseline.json` vs. `trace_optimized.json` showing the profiled window shrinking from `219.46 ms` to `109.26 ms`, GPU busy/span utilization doubling from `43.1%` to `86.3%`, and `38.38 ms` of copy/kernel overlap:

![Trace Comparison Output](images/03_trace_comparison.png)

---

### 5.4 Perfetto Trace Timelines (Baseline vs. Optimized)
- **Baseline (`stream 7`)**: All transfers and kernels execute sequentially on a single CUDA stream; every pageable `Memcpy HtoD` stalls subsequent kernel launches, leaving wide idle gaps between compute bursts:

![Baseline Perfetto Timeline](images/04_perfetto_baseline_timeline.png)

- **Optimized (`stream 29` copy + `stream 33` compute)**: Pinned memory copies execute asynchronously on dedicated copy `stream 29` concurrently with compute kernels on `stream 33`, eliminating inter-batch transfer stalls:

![Optimized Perfetto Timeline](images/05_perfetto_optimized_timeline.png)

---

## 6. Measured Profiler Results, `nvidia-smi` & Charts

### 6.1 200-Batch Timed Workload Summary

| Metric | Baseline | Optimized | Improvement |
| :--- | :---: | :---: | :---: |
| **Total Time (200 batches)** | `3.890 s` | `1.947 s` | **2.00× faster** |
| **Latency per Batch** | `19.45 ms` | `9.73 ms` | **-50.0% latency** |
| **Throughput** | `51.4 batches/s` | `102.7 batches/s` | **+99.8% throughput** |
| **Output Checksum** | `4.198830e+09` | `4.198830e+09` | **Exact match** |

### 6.2 10-Batch Profiler Trace Metrics (`trace_baseline.json` vs. `trace_optimized.json`)

| Profiler Metric | Baseline | Optimized | Change |
| :--- | :---: | :---: | :---: |
| **Profiled Window** | `219.46 ms` | `109.26 ms` | **-50.2%** |
| **Kernel Busy Time** | `94.48 ms` | `94.33 ms` | Nearly unchanged |
| **Kernel Busy / Window** | `43.1%` | `86.3%` | **+43.2 pp (2.00×)** |
| **Copy Busy Time** | `115.98 ms` | `49.92 ms` | **-57.0%** |
| **Copy / Kernel Overlap** | `0.00 ms` | `38.38 ms` | **+38.38 ms concurrent** |
| **Idle Gaps > 50 µs** | `9` | `9` | Same count |
| **Total Duration of >50 µs Gaps** | `109.13 ms` | `1.67 ms` | **-98.5% idle time** |
| **GPU Kernel Events** | `130` | `130` | Same workload |
| **GPU Memory-Copy Events** | `20` | `20` | Same workload |

### 6.3 `nvidia-smi` Telemetry Summary

| Telemetry Metric | Baseline (`data/smi_baseline.csv`) | Optimized (`data/smi_optimized.csv`) | Notes |
| :--- | :---: | :---: | :--- |
| **Total Samples (100 ms interval)** | `413` | `183` | Includes startup/idle margins |
| **Full-Capture Mean Utilization** | `7.44%` | `10.41%` | Diluted by pre/post-run idle periods |
| **Peak Sampled GPU Utilization** | `82%` | `99%` | Nearly full core saturation in optimized mode |
| **Peak VRAM Used** | `1827 MiB` | `2087 MiB` | Reflects double-buffered device allocation |

### 6.4 Visual Benchmark Analysis

![Performance Comparison Dashboard](images/performance_comparison_dashboard.png)

| Timeline & Idle Gap Reduction | Transfer & Kernel Operation Breakdown |
| :---: | :---: |
| ![Profiler Timeline Breakdown](images/profiler_timeline_breakdown.png) | ![Kernel and Transfer Analysis](images/kernel_and_transfer_analysis.png) |

![nvidia-smi Utilization Profile](images/smi_utilization_profile.png)

---

## 7. Kernel Behavior & Bottleneck Analysis

1. **Eliminating Transfer-Induced Idle Gaps**:
   In baseline mode, kernel busy time is `94.48 ms`, yet the profiled window stretches to `219.46 ms` because blocking pageable copies create `109.13 ms` of `>50 µs` idle gaps between compute bursts. Double buffering with pinned memory and dual streams compresses the window to `109.26 ms`, achieves `38.38 ms` of copy/kernel overlap, and cuts `>50 µs` gaps to just `1.67 ms`.
2. **Pageable vs. Pinned Host Memory**:
   Pageable host allocations require the CUDA driver to stage transfers through an internal pinned bounce buffer on the CPU before DMA over PCIe. Pre-allocating pinned host memory (`pin_memory()`) allows direct DMA, cutting 10-batch `Memcpy HtoD` duration from `115.92 ms` to `49.77 ms` (**2.33× faster**).
3. **Compute-Bound vs. Memory-Bound Kernels**:
   Across 10 profiled batches (`130` kernel launches total), the matrix multiplication kernel (`cutlass_80_simt_sgemm_128x128_8x4_nn`, 30 calls) accounts for **`62.59 ms` / `61.86 ms`** (approx. 66% of kernel busy time) and is compute-intensive. The remaining 100 calls—element-wise `add_`, `mul_`, `relu` (`30.54 ms` / `31.09 ms` combined) and row-wise `reduce_kernel` (`1.35 ms` / `1.37 ms`)—have lower arithmetic intensity and are memory-bandwidth-bound. *(Note: `analyze_trace.py` classifies kernels via name heuristics rather than full FLOPs/byte roofline profiling.)*
4. **Profiler Utilization vs. `nvidia-smi` Sampling**:
   `analyze_trace.py` reports **kernel busy / profiled window** (`43.1%` vs. `86.3%`) over the exact active 10-batch trace span, whereas `nvidia-smi` polls board-level utilization every `100 ms` across the entire process lifecycle (including Python/CUDA startup and idle tails), making peak sampled utilization (`82%` vs. `99%`) and active-window plots far more informative than full-capture averages (`7.44%` vs. `10.41%`).

---

## 8. Conclusions

- Combining **pinned host memory**, **separate copy/compute CUDA streams**, **double buffering**, and **CUDA event synchronization** doubled end-to-end throughput on an NVIDIA GeForce RTX 5060 Ti from **`51.4 batches/s`** (`3.890 s`) to **`102.7 batches/s`** (`1.947 s`) for 200 batches.
- Within the 10-batch profiler trace, the profiled window dropped from **`219.46 ms`** to **`109.26 ms`**, GPU busy/span utilization doubled from **`43.1%`** to **`86.3%`**, copy/kernel overlap rose from **`0.00 ms`** to **`38.38 ms`**, and `>50 µs` idle gaps fell from **`109.13 ms`** to **`1.67 ms`**.
- Board-level `nvidia-smi` telemetry confirmed higher peak core saturation (**`99%`** vs. **`82%`**) at a modest double-buffering VRAM trade-off (`2087 MiB` vs. `1827 MiB`).
