# CUDA Matrix Multiplication: Naive vs. Tiled (Shared Memory)

Parallel and Distributed Computing – Assignment 2, Question 1

**Manahil Ahmad** · F2023332060
Department of Artificial Intelligence, University of Management and Technology (UMT), Lahore

---

## Overview

This repository implements and profiles two CUDA kernels for single-precision matrix multiplication `C = A × B` (N × N, row-major):

| Kernel | Idea | Global loads per output |
|---|---|---|
| `naive_matmul` | One thread computes one element of C, reading a full row of A and a full column of B straight from global memory | 2N |
| `tiled_matmul` | Each 32×32 thread block loads 32×32 tiles of A and B into shared memory, then reuses every loaded value 32 times | 2N / 32 |

Both kernels are benchmarked at **N = 10,000, 20,000, 50,000 and 100,000**, and profiled with **Nsight Compute** (and Nsight Systems when available).

## Handling matrices larger than GPU memory

A single 100,000 × 100,000 float matrix is 40 GB, so A, B and C cannot all fit on a typical GPU. The program handles this automatically:

- **Full mode**: if A, B and C fit in GPU memory, the whole product is computed in one launch.
- **Blocked (out-of-core) mode**: otherwise, the matrices are **generated on the GPU** from a deterministic formula, and C is computed block by block:

  ```
  C[bi][bj] (b × b) = A[rows of block bi, all K] (b × N)  ×  B[all K, cols of block bj] (N × b)
  ```

  Each block is an ordinary matrix multiply with K = N, run by the same naive or tiled kernel.

To keep the run time practical, blocked mode times a **sample** of C blocks by default and extrapolates the total time by FLOP count. Use `--all-blocks` to compute every block.

Correctness is checked by comparing selected elements of C with a CPU double-precision reference (relative error tolerance 10⁻³).

## Repository contents

| File | Description |
|---|---|
| `matmul.cu` | CUDA source: both kernels plus the benchmark driver |
| `run_all.sh` | Compiles, runs all sizes, profiles with Nsight Compute / Systems, builds the report, and zips everything |
| `make_report.py` | Generates `Report.docx` (tables, charts, profiling analysis) from the files in `results/` |
| `results/` | CSV results, per-size logs and profiler exports (created when you run the code) |

## Requirements

- NVIDIA GPU with CUDA Toolkit (`nvcc`)
- Python 3 with `python-docx` and `matplotlib` (for the report)
- Optional: Nsight Compute (`ncu`) and Nsight Systems (`nsys`) for profiling

Tested on Google Colab with a GPU runtime.

## Build and run

```bash
nvcc -O3 -arch=native -o matmul matmul.cu

./matmul 10000
./matmul 20000
./matmul 50000
./matmul 100000                 # blocked mode, sampled blocks
./matmul 100000 --all-blocks    # blocked mode, every block
```

### Options

```
--mode auto|full|blocked    auto (default) picks full mode if the matrices fit in GPU memory
--all-blocks                in blocked mode, compute every block of C
--samples S                 number of C blocks to time in sampled mode (default 2)
--block B                   block size for blocked mode (default: auto)
--reps R                    timed repetitions in full mode (default 2)
--kernel both|naive|tiled   which kernel(s) to run (default both)
--csv FILE                  append one result row per kernel to FILE
--no-verify                 skip the CPU correctness check
--no-warmup                 skip the warm-up launch (useful when profiling)
```

### Full pipeline (benchmarks + profiling + report)

```bash
SIZES="10000 20000 50000 100000" PROFILE_N=10000 SAMPLES=2 ALL_BLOCKS=0 bash run_all.sh
```

This writes `results/`, `Report.docx` and a zip of everything.

## Profiling

Both kernels are profiled with Nsight Compute at N = 10,000:

```bash
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
    --section LaunchStats --section WarpStateStats --section ComputeWorkloadAnalysis \
    -k regex:"naive_matmul|tiled_matmul" ./matmul 10000 --mode full --reps 1 --no-warmup --no-verify
```

The report compares throughput, cache hit rates, memory traffic, occupancy and warp stall cycles for the two kernels.
