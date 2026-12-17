# Parallel & GPU Computing Laboratory (PGC Lab)

[![Course](https://img.shields.io/badge/Course-Parallel%20%26%20GPU%20Computing-blue.svg)](#)
[![Course Code](https://img.shields.io/badge/Code-26ECAC304-orange.svg)](#)
[![Curriculum](https://img.shields.io/badge/Curriculum-Lab%20Experiments%201%20to%205-green.svg)](#)
[![Paradigms](https://img.shields.io/badge/Paradigms-Sequential%20%7C%20OpenMP%20%7C%20MPI%20%7C%20CUDA%20%7C%20Pthreads%20%7C%20NUMA%20%7C%20Neural%20Nets-purple.svg)](#)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)](#)

A comprehensive laboratory repository featuring empirical benchmarks, microarchitectural analyses, mathematical formulations, and implementation source code for high-performance computing, distributed message passing, shared-memory synchronization, cache coherence protocols, and non-uniform memory architectures (NUMA).

---

## 📑 Master Laboratory Experiments Catalog

| Experiment | Title | Paradigms & Tools | Key Empirical Highlights | Documentation & Code |
| :--- | :--- | :--- | :--- | :--- |
| **Lab 1** | **Performance Analysis of Matrix Multiplication** | Sequential C, OpenMP (8T), MPI (4-VMs), CUDA (RTX 5060 Ti) | $4000 \times 4000$ matrix multiplication; **1,155.63× CUDA speedup** (0.211s vs. 244.12s sequential CPU) | [**Lab Experiment 1**](Lab_Experiment_1/README.md) • [`Lab_Experiment_1/`](Lab_Experiment_1/) |
| **Lab 2** | **Multithreaded Programming with Pthreads & OpenMP** | POSIX Threads (`pthreads`), OpenMP, Mutex, Critical, Barriers | $10^9$ numerical iterations; **10.4× speedup** on 16 threads (~98.4% parallel efficiency up to 6 threads) | [**Lab Experiment 2**](Lab_Experiment_2/README.md) • [`Lab_Experiment_2/`](Lab_Experiment_2/) |
| **Lab 3** | **Analyze Synchronization Mechanisms** | Race Conditions, Critical Section, Hardware Atomic, POSIX Semaphore, Lock, Barrier | 10M shared increments; **Hardware Atomics 2.0× faster than Critical & Locks** (0.181s vs. 0.362s/0.376s at 8T); 81.44% data loss in race updates | [**Lab Experiment 3**](Lab_Experiment_3/README.md) • [`Lab_Experiment_3/`](Lab_Experiment_3/) |
| **Lab 4** | **Cache Coherence (MSI/MESI/MOESI) & NUMA Performance** | Snooping Simulator, False Sharing (Adjacent vs Padded), NUMA Sweeps | **DRAM writebacks eliminated via MOESI Owned state**; **118× speedup via 64B cache line padding**; **23.75 GB/s NUMA sweep** | [**Lab Experiment 4**](Lab_Experiment_4/README.md) • [`Lab_Experiment_4/`](Lab_Experiment_4/) |
| **Lab 5** | **Neural Network Layers in CUDA** | Custom CUDA C++, Dense GEMM + Bias, ReLU & Sigmoid Kernels | 2-layer forward inference pass (256 batch); **41.94× Kernel Speedup** (0.0275ms vs. 1.155ms CPU), **10.12× End-to-End Speedup** (0.114ms); 0.000000 max difference | [**Lab Experiment 5**](Lab_Experiment_5/README.md) • [`Lab_Experiment_5/`](Lab_Experiment_5/) |

---

## 🏛️ Course Architecture & Paradigm Overview

```mermaid
flowchart TD
    subgraph PGC ["Parallel & GPU Computing (26ECAC304)"]
        direction TB
        
        subgraph E1 ["Lab Experiment 1: Multi-Model Parallelism"]
            direction LR
            E1_Seq["Sequential CPU<br/>(1 Thread)"]
            E1_OMP["OpenMP Shared Memory<br/>(8 Threads)"]
            E1_MPI["MPI Distributed Memory<br/>(4 VM Cluster)"]
            E1_CUDA["CUDA SIMT Acceleration<br/>(16M GPU Threads)"]
        end

        subgraph E2 ["Lab Experiment 2: Multithreading Scalability"]
            direction LR
            E2_PT["POSIX Threads (Pthreads)<br/>Explicit Management"]
            E2_OMP["OpenMP Primitives<br/>Directive-Driven"]
            E2_Work["10^9 Numerical Iterations<br/>10.4x Peak Speedup"]
        end

        subgraph E3 ["Lab Experiment 3: Concurrency Synchronization"]
            direction LR
            E3_Race["Data Race Hazards<br/>(Up to 84.7% Loss)"]
            E3_Crit["Critical Sections<br/>(Coarse Locking)"]
            E3_Atom["Hardware Atomics<br/>(LOCK XADD)"]
            E3_Lock["OpenMP Locks<br/>(omp_lock_t)"]
            E3_Barr["Phase Barriers<br/>(Rendezvous)"]
        end

        subgraph E4 ["Lab Experiment 4: Memory Systems & Coherence"]
            direction LR
            E4_Proto["MSI vs MESI vs MOESI<br/>Snooping Cache Simulator"]
            E4_False["False Sharing Analysis<br/>Adjacent vs 64B Padded"]
            E4_NUMA["NUMA Memory Access<br/>Local vs Remote Placement"]
        end

        subgraph E5 ["Lab Experiment 5: Deep Learning CUDA Kernels"]
            direction LR
            E5_MM["Dense GEMM + Bias<br/>(2D Grid Indexing)"]
            E5_ACT["ReLU & Sigmoid<br/>(1D SIMT Kernels)"]
            E5_Infer["2-Layer Forward Pass<br/>41.94x Kernel Speedup"]
        end
    end
```

---

## 🔬 Consolidated Benchmark Summary

| Experiment | Workload Specification | Baseline Metric | Optimized Metric | Measured Speedup / Gain |
| :--- | :--- | :---: | :---: | :---: |
| **Lab 1: Matrix Multiplication** | $4000 \times 4000$ Matrix Multiplication ($C = A \times B$) | Sequential CPU: `244.120 s` | CUDA GPU: **`0.211 s`** | **1,155.63× Acceleration** |
| **Lab 2: Multithreaded Sum** | $1,000,000,000$ ($10^9$) Numerical Iterations | Sequential CPU: `1.418 s` | 16-Thread OpenMP: **`0.136 s`** | **10.41× Speedup** |
| **Lab 3: Concurrency Control** | $10,000,000$ ($10^7$) Contended Shared Increments | OpenMP Lock: `0.376 s` (8T) | Hardware Atomic: **`0.181 s`** (8T) | **2.08× Higher Throughput** |
| **Lab 4: Cache Coherence & NUMA** | $100,000,000$ ($10^8$) Increments + 512 MB Sweep | Adjacent (False Sharing): `0.022 s` | 64B Padded Layout: **`0.012 s`** | **1.85× False Sharing Mitigation** (20.33 GB/s NUMA Sweep) |
| **Lab 5: Neural Network Layers** | 2-Layer Forward Inference ($256 \times 128 \to 256 \times 64 \to 256 \times 10$) | Single-Core CPU: `1.155 ms` | CUDA Kernel: **`0.028 ms`** (End-to-End: `0.114 ms`) | **41.94× Kernel Acceleration** (10.12× End-to-End) |

---

## 📁 Repository Directory Hierarchy

Every laboratory experiment is structured into an independent, self-contained sub-repository featuring source implementations, build automation (`Makefile`), empirical terminal screenshots, automated chart generation scripts, and detailed technical reports:

```
PGC_Lab/
├── README.md                                           # Master Laboratory Catalog & Benchmark Hub
├── .gitignore                                          # Global build and runtime artifact ignore rules
│
├── Lab_Experiment_1/                                   # Lab 1: Multi-Paradigm Matrix Multiplication
│   ├── README.md                                       # Empirical Report & Mathematical Verification
│   ├── .gitignore                                      # Build artifact exclusions
│   ├── images/                                         # CUDA environment, MPI cluster & execution screenshots
│   ├── scripts/
│   │   └── generate_charts.py                          # Chart generation (Execution time & Speedup)
│   └── src/
│       ├── sequential/matrix_sequential.c              # Baseline single-threaded triple-loop implementation
│       ├── openmp/matrix_openmp.c                      # Multi-threaded shared-memory implementation
│       ├── mpi/matrix_mpi.c                            # Distributed cluster implementation (Scatter/Gather)
│       ├── mpi/mpi_send_recv.c                         # Point-to-point MPI verification test
│       └── cuda/matrix_cuda.cu                         # Massively parallel SIMT CUDA kernel implementation
│
├── Lab_Experiment_2/                                   # Lab 2: Multithreaded Programming (Pthreads & OpenMP)
│   ├── README.md                                       # Comprehensive Scalability & Thread Report
│   ├── .gitignore                                      # Build artifact exclusions
│   ├── images/                                         # 20 empirical execution logs & benchmark charts
│   ├── scripts/
│   │   └── generate_charts.py                          # 3-panel performance & parallel efficiency charts
│   └── src/
│       ├── pthreads/                                   # Low-level POSIX threads implementations
│       │   ├── thread1.c, thread2.c, thread_sum.c      # Thread lifecycle & work distribution
│       │   ├── race.c, mutex.c, pthread_perf.c         # Concurrency hazards & mutex synchronization
│       │   └── sequential.c                            # Single-threaded numerical baseline
│       └── openmp/                                     # High-level OpenMP implementations
│           ├── omp1.c, omp_sum.c, omp_race.c           # Parallel regions & reduction clauses
│           ├── omp_critical.c, omp_barrier.c           # Critical section & barrier synchronization
│           └── omp_perf.c                              # Scalability micro-benchmark (1 to 16 threads)
│
├── Lab_Experiment_3/                                   # Lab 3: Synchronization Mechanisms in Parallel Programs
│   ├── README.md                                       # Synchronization & Contention Benchmark Report
│   ├── .gitignore                                      # Build artifact exclusions
│   ├── docs/
│   │   └── Exp_3_Synchronization_Mechanisms.pdf        # Official syllabus laboratory manual
│   ├── graphs/                                         # Dashboard & contention overhead plots
│   ├── images/                                         # 7 authentic laboratory execution screenshots
│   ├── scripts/
│   │   └── generate_charts.py                          # Performance dashboard generator
│   └── src/
│       ├── Makefile                                    # Automated build configuration
│       ├── race.c                                      # Program 1: Unsynchronized race condition
│       ├── critical.c                                  # Program 2: OpenMP critical section
│       ├── atomic.c                                    # Program 3: Hardware atomic operation
│       ├── barrier.c                                   # Program 4: Phased barrier synchronization
│       ├── semaphore.c                                 # Program 5: POSIX semaphore synchronization
│       └── compare_sync.c                              # Program 6: Multi-thread comparison benchmark suite
│
├── Lab_Experiment_4/                                   # Lab 4: Cache Coherence Protocols & NUMA
│   ├── README.md                                       # Microarchitectural Report & Protocol Analysis
│   ├── .gitignore                                      # Build artifact exclusions
│   ├── docs/
│   │   └── Exp_4_Cache_Coherence_NUMA.pdf              # Official syllabus laboratory manual
│   ├── images/                                         # Empirical terminal screenshots & dashboard charts
│   ├── scripts/
│   │   └── generate_charts.py                          # Coherence bus traffic & false sharing charts
│   └── src/
│       ├── Makefile                                    # Automated build configuration
│       ├── coherence_sim.py                            # Cycle-accurate MSI/MESI/MOESI protocol simulator
│       ├── false_sharing.c                             # Adjacent vs 64-byte padded layout benchmark
│       ├── numa_sweep.c                                # 512 MB memory sweep bandwidth benchmark
│       └── compare_numa.c                              # Unified False Sharing & NUMA evaluation program
│
└── Lab_Experiment_5/                                   # Lab 5: Neural Network Layers in CUDA
    ├── README.md                                       # Deep Learning Inference & Speedup Report
    ├── .gitignore                                      # Build artifact exclusions
    ├── docs/
    │   └── Exp_5_Neural_Network_Layers_in_CUDA.pdf     # Official syllabus laboratory manual
    │── images/                                         # Empirical screenshots & benchmark charts
    │   ├── 01_nvidia_smi_environment.png               # Host GPU environment verification
    │   ├── 02_vcvarsall_and_nvcc_compilation.png       # MSVC build tools & nvcc compilation
    │   ├── 03_neural_network_execution_output.png      # Execution logs & speedup measurements
    │   ├── performance_comparison_dashboard.png        # 3-panel consolidated performance dashboard
    │   ├── execution_time_comparison.png               # Execution latency comparison
    │   └── speedup_analysis.png                        # Speedup factor analysis
    ├── scripts/
    │   └── generate_charts.py                          # Multi-panel performance & speedup chart generator
    └── src/
        ├── Makefile                                    # Automated build configuration (nvcc -O2 -arch=sm_120)
        └── neural_network.cu                           # Custom GEMM+Bias, ReLU, Sigmoid 2-layer forward pass
```

---

## ⚙️ Hardware & Software Environment

| Category | Specification | Details |
| :--- | :--- | :--- |
| **Host Processor** | 13th Gen Intel(R) Core(TM) i5-13420H | 8 Cores (4 P-Cores + 4 E-Cores), 12 Threads, 12 MB Smart Cache |
| **Host GPU** | NVIDIA GeForce RTX 5060 Ti | 16 GB GDDR6 VRAM, CUDA Compute Capability 9.0+, Driver 617.14 |
| **Operating Systems** | Ubuntu 22.04 LTS (WSL2 / VMware) | Linux Kernel 5.15+ (x86_64 architecture) |
| **Compiler Toolchains** | GCC 15.2.0 / Clang 14.0 | C99 / C11 standards with `-O2 -Wall -fopenmp` |
| **GPU Framework** | NVIDIA CUDA Toolkit 13.4 | `nvcc` compiler with SIMT grid-stride loop execution |
| **Distributed Tools** | MPICH / OpenMPI 4.1 | Distributed execution across 4 virtualized cluster nodes |
| **Analysis Utilities** | `numactl`, `hwloc`, Python 3 | NUMA policy binding, hardware topology, and Matplotlib plotting |

---

## 👨‍💻 Author

- **Anusha Hebasur**
- GitHub: [@anushahebsur28](https://github.com/anushahebsur28)
- Department of Computer Science and Engineering (Artificial Intelligence)
- Course: Parallel and GPU Computing (26ECAC304)
