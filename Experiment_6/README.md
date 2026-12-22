# Experiment 6: Memory Optimization in CUDA

---

## Executive Summary

This experiment investigates the impact of **global-memory access patterns**, **shared-memory tiling**, and **bank-conflict padding** on CUDA kernel performance on an **NVIDIA GeForce RTX 5060 Ti** (`sm_120`).

It evaluates two complementary workloads across **3 complete benchmark runs** (plus an initial transpose-only validation run):
1. **Part A — Matrix Transpose ($4096 \times 4096$, Float32)**: Compares a naive **uncoalesced** transpose (contiguous reads, strided global writes) against a **coalesced** shared-memory tiled transpose using `[32][33]` padding and swapped block coordinates (`32 × 32` threads/block, `128 × 128` grid).
2. **Part B — Naive Matrix Multiplication ($1024 \times 1024$, Float32)**: Benchmarks a baseline global-memory matrix multiplication kernel where each thread computes one output element $C[i][j]$ without shared-memory reuse.

```mermaid
flowchart LR
    subgraph Setup ["1. CUDA Environment"]
        GPU["NVIDIA GeForce RTX 5060 Ti<br/>nvcc -O2 -arch=sm_120"]
    end

    subgraph PartA ["2. Part A: Matrix Transpose (4096 x 4096)"]
        direction TB
        U["Uncoalesced Kernel<br/>Strided Global Writes<br/>0.809 ms | 165.93 GB/s"]
        C["Coalesced Kernel<br/>Shared Tile [32][33] + Swapped Blocks<br/>0.444 ms | 302.71 GB/s"]
        U -->|"1.83x Average Speedup"| C
    end

    subgraph PartB ["3. Part B: Naive MatMul (1024 x 1024)"]
        direction TB
        M["One Thread per C[i][j]<br/>Repeated Global Loads<br/>1.530 ms | 1403.87 GFLOPS"]
    end

    subgraph Verify ["4. Correctness"]
        V["All 3 Complete Runs:<br/>PASS (Transpose + MatMul)"]
    end

    Setup --> PartA --> PartB --> Verify
```

> ### Key Results
> - **1.83× Average Transpose Speedup**: Coalesced shared-memory transpose reduced average execution time from **`0.809 ms`** to **`0.444 ms`** across 3 complete runs (`1.74×`, `1.84×`, `1.90×`; supplementary initial transpose-only validation achieved `1.94×`).
> - **+82.4% Effective Bandwidth Gain**: Effective memory bandwidth increased from **`165.93 GB/s`** (uncoalesced) to **`302.71 GB/s`** (coalesced) on the $4096 \times 4096$ matrix.
> - **Naive Matrix Multiplication Baseline**: The $1024 \times 1024$ naive kernel completed in **`1.530 ms`** on average, delivering **`1403.87 GFLOPS`** (`1388.80`, `1406.63`, and `1416.18 GFLOPS` across the 3 runs).
> - **100% Verification Pass**: Every transpose and matrix multiplication correctness check reported **`PASS`** across all runs.

---

## Table of Contents

1. [Aim & Experimental Setup](#1-aim--experimental-setup)
2. [Concepts & Kernel Implementation](#2-concepts--kernel-implementation)
3. [Performance Formulas](#3-performance-formulas)
4. [Source Files & Structure](#4-source-files--structure)
5. [Execution Procedure & Evidence Screenshots](#5-execution-procedure--evidence-screenshots)
6. [Experimental Results & Benchmark Charts](#6-experimental-results--benchmark-charts)
7. [Result Analysis & Discussion](#7-result-analysis--discussion)
8. [Conclusion](#8-conclusion)

---

## 1. Aim & Experimental Setup

### Aim
To study the effect of global-memory access patterns on CUDA performance by comparing uncoalesced and coalesced matrix transpose implementations, and to execute and benchmark a naive CUDA matrix multiplication kernel.

### Experimental Parameters

| Particular | Details |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5060 Ti |
| **CUDA Architecture Target** | `sm_120` |
| **Build Environment** | CUDA-enabled Visual Studio Developer Command Prompt (Windows, `C:\CUDA_Labs`) |
| **Compilation Command** | `nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe` |
| **Part A — Transpose Matrix** | $4096 \times 4096$ (`float`) |
| **Part A — Block / Grid** | $32 \times 32$ threads ($1024$ threads/block) / $128 \times 128$ blocks ($16,384$ blocks) |
| **Part B — Matrix Multiplication** | $1024 \times 1024$ (`float`) |
| **Runs Used for Averages** | 3 complete runs (`Run 1`, `Run 2`, `Run 3`) |

---

## 2. Concepts & Kernel Implementation

### 2.1 Uncoalesced Matrix Transpose
In a naive transpose, adjacent threads within a warp read adjacent elements from the input row (`in[y * N + x]`), which is coalesced. However, their output writes (`out[x * N + y]`) are separated by a row stride of $N = 4096$ elements. These strided global-memory writes prevent hardware memory coalescing and degrade effective memory bandwidth.

### 2.2 Coalesced Matrix Transpose (Shared Memory + Bank-Conflict Padding)
The coalesced implementation reorganizes tile data in fast on-chip shared memory before writing to global memory:
1. Threads load a $32 \times 32$ tile contiguously from global memory into shared memory.
2. `__syncthreads()` ensures all tile loads complete before transposed reads begin.
3. Block coordinates are swapped (`blockIdx.y`, `blockIdx.x`) when writing the transposed tile back to global memory, making output writes contiguous across adjacent threads in a warp.
4. The shared-memory tile is padded from `tile[32][32]` to **`tile[32][33]`** so that column-wise accesses during the transpose land in distinct shared-memory banks, eliminating 32-way bank conflicts.

### 2.3 Naive Matrix Multiplication
Each CUDA thread computes one output element $C[i][j]$ by iterating over $k \in [0, N-1]$, multiplying $A[i][k] \times B[k][j]$, and accumulating the partial sum. Because input tiles are not cached in shared memory, each row of $A$ and column of $B$ is repeatedly fetched from global memory.

---

## 3. Performance Formulas

- **Average Execution Time**:
  $$\text{Average} = \frac{\text{Run 1} + \text{Run 2} + \text{Run 3}}{3}$$
- **Transpose Speedup**:
  $$\text{Speedup} = \frac{T_{\text{uncoalesced}}}{T_{\text{coalesced}}}$$
- **Transpose Effective Bandwidth** (1 read + 1 write of $N \times N$ `float`s):
  $$\text{Bandwidth} = \frac{2 \times N \times N \times 4\text{ bytes}}{\text{execution time}}$$
- **Matrix Multiplication Performance**:
  $$\text{Performance} = \frac{2 \times N^3}{\text{execution time}} \quad (\text{expressed in GFLOPS after unit conversion})$$

---

## 4. Source Files & Structure

```text
Experiment_6/
├── images/
│   ├── 01_compile_and_run1.png
│   ├── 02_complete_run2.png
│   ├── 03_complete_run3.png
│   ├── 04_initial_transpose_validation.png
│   ├── performance_comparison_dashboard.png
│   ├── transpose_execution_and_bandwidth.png
│   ├── transpose_speedup_analysis.png
│   └── naive_matmul_performance.png
├── scripts/
│   └── generate_charts.py
├── src/
│   ├── Makefile
│   └── exp6.cu
├── .gitignore
└── README.md
```

| File | Link | Description |
| :--- | :--- | :--- |
| **CUDA Reference Source** | [`src/exp6.cu`](src/exp6.cu) | Uncoalesced & coalesced (`[32][33]`) transpose kernels + naive MatMul kernel |
| **Build Automation** | [`src/Makefile`](src/Makefile) | Builds `exp6` with `nvcc -O2 -arch=sm_120` |
| **Chart Script** | [`scripts/generate_charts.py`](scripts/generate_charts.py) | Generates dashboard, transpose bandwidth, speedup, and MatMul charts |

---

## 5. Execution Procedure & Evidence Screenshots

### Execution Steps
1. Open the CUDA-enabled Visual Studio Developer Command Prompt.
2. Change the working directory to `C:\CUDA_Labs`.
3. Compile the source file: `nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe`.
4. Execute `exp6.exe` and record execution time, bandwidth, speedup, GFLOPS, and correctness status.
5. Repeat the complete experiment three times and compute the averages.

### 5.1 Complete Run 1 (Compilation + Execution)
Includes `nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe` compilation and complete results for both Part A (`1.74x` speedup) and Part B (`1388.80 GFLOPS`):

![Complete Run 1](images/01_compile_and_run1.png)

---

### 5.2 Complete Run 2
Complete execution of `exp6.exe` reporting `1.84x` transpose speedup (`300.29 GB/s` coalesced) and `1406.63 GFLOPS` for naive matrix multiplication:

![Complete Run 2](images/02_complete_run2.png)

---

### 5.3 Complete Run 3
Complete execution of `exp6.exe` reporting `1.90x` transpose speedup (`312.94 GB/s` coalesced) and `1416.18 GFLOPS` for naive matrix multiplication:

![Complete Run 3](images/03_complete_run3.png)

---

### 5.4 Supplementary: Initial Transpose-Only Validation
Earlier transpose-only execution recording `PASS` for both kernels (`0.823 ms` / `163.00 GB/s` uncoalesced vs. `0.423 ms` / `317.00 GB/s` coalesced, `1.94x` speedup). Included as supplementary validation evidence and **excluded** from the three-run averages:

![Initial Transpose-Only Validation](images/04_initial_transpose_validation.png)

---

## 6. Experimental Results & Benchmark Charts

### 6.1 Part A — Matrix Transpose ($4096 \times 4096$)

| Execution | Uncoalesced Time (ms) | Uncoalesced BW (GB/s) | Coalesced Time (ms) | Coalesced BW (GB/s) | Speedup | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1** | `0.791` | `169.65` | `0.455` | `294.91` | `1.74×` | PASS |
| **Run 2** | `0.822` | `163.28` | `0.447` | `300.29` | `1.84×` | PASS |
| **Run 3** | `0.814` | `164.85` | `0.429` | `312.94` | `1.90×` | PASS |
| **Average (3 Runs)** | **`0.809`** | **`165.93`** | **`0.444`** | **`302.71`** | **`1.83×`** | **PASS** |
| *Initial Validation (Transpose-Only, Excluded)* | *`0.823`* | *`163.00`* | *`0.423`* | *`317.00`* | *`1.94×`* | *PASS* |

### 6.2 Part B — Naive Matrix Multiplication ($1024 \times 1024$)

| Execution | Execution Time (ms) | Performance (GFLOPS) | Correctness |
| :--- | :---: | :---: | :---: |
| **Run 1** | `1.546` | `1388.80` | PASS |
| **Run 2** | `1.527` | `1406.63` | PASS |
| **Run 3** | `1.516` | `1416.18` | PASS |
| **Average (3 Runs)** | **`1.530`** | **`1403.87`** | **PASS** |

### 6.3 Performance Visualizations

![Performance Comparison Dashboard](images/performance_comparison_dashboard.png)

| Part A: Time & Bandwidth Comparison | Part A: Speedup Across Runs |
| :---: | :---: |
| ![Transpose Execution and Bandwidth](images/transpose_execution_and_bandwidth.png) | ![Transpose Speedup Analysis](images/transpose_speedup_analysis.png) |

![Naive Matrix Multiplication Performance](images/naive_matmul_performance.png)

---

## 7. Result Analysis & Discussion

1. **Coalesced Global Memory Writes Drive Speedup**:
   The coalesced transpose outperformed the uncoalesced version in every run, cutting mean execution time from **`0.809 ms`** down to **`0.444 ms`** (an average speedup of **`1.83×`**). By aligning warp writes to contiguous global-memory segments via block-coordinate swapping, the GPU serves each warp's writes in coalesced memory transactions.
2. **Effective Bandwidth Nearly Doubles**:
   Average measured bandwidth increased from **`165.93 GB/s`** to **`302.71 GB/s`** (`+82.4%`). Padding the shared-memory tile to `[32][33]` prevents shared-memory bank conflicts when threads read transposed columns out of the tile.
3. **Naive Matrix Multiplication Bottleneck**:
   The $1024 \times 1024$ naive matrix multiplication achieved an average of **`1403.87 GFLOPS`** (`1.530 ms`). While every check passed, each thread repeatedly loads rows of $A$ and columns of $B$ from global memory; introducing shared-memory tiling (as a next optimization step) would further reduce redundant global-memory traffic.
4. **Run-to-Run Variance**:
   Small variations across Runs 1–3 (`0.455` → `0.429 ms` for coalesced transpose; `1.546` → `1.516 ms` for MatMul) are normal due to GPU boost clock dynamics and OS scheduling jitter.

---

## 8. Conclusion

- The experiment demonstrated the decisive performance impact of global-memory access patterns on CUDA kernels.
- Using shared-memory tiling with `[32][33]` bank-conflict padding and swapped block coordinates reduced $4096 \times 4096$ matrix transpose time from **`0.809 ms`** (`165.93 GB/s`) to **`0.444 ms`** (`302.71 GB/s`), yielding an average **`1.83×`** speedup.
- Naive $1024 \times 1024$ matrix multiplication executed reliably in **`1.530 ms`** on average (**`1403.87 GFLOPS`**), with all transpose and matrix multiplication runs passing correctness verification.
