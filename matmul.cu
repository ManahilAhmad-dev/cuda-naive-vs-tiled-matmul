// ============================================================================
// Parallel and Distributed Computing - Assignment 2, Question 1
// Naive vs. Tiled (shared-memory) Matrix Multiplication in CUDA
//
// C = A x B, all matrices N x N, single precision (float), row-major.
//
// Build :  nvcc -O3 -arch=native -o matmul matmul.cu
// Run   :  ./matmul <N> [options]
//
// Options
//   --mode auto|full|blocked  auto (default): run the whole matrix on the GPU if
//                             A, B and C fit in GPU memory, otherwise use the
//                             blocked (out-of-core) scheme described below.
//   --all-blocks              in blocked mode, compute EVERY block of C
//                             (default: time a sample of blocks and extrapolate)
//   --samples S               number of C blocks to time in sampled mode (default 2)
//   --block B                 block size for blocked mode (default: auto)
//   --reps R                  timed repetitions in full mode (default 2)
//   --kernel both|naive|tiled which kernel(s) to run (default both)
//   --csv FILE                append one result row per kernel to FILE
//   --no-verify               skip the CPU correctness check
//   --no-warmup               skip the tiny warm-up launch (used when profiling)
//
// Why a blocked mode?  One 100000 x 100000 float matrix is 40 GB and one
// 50000 x 50000 matrix is 10 GB, so A, B and C (3 matrices) cannot be stored on
// a typical GPU (or in host RAM).  The matrices are therefore GENERATED on the
// GPU from a closed-form formula, and C is computed block by block:
//   C[bi][bj] (b x b) = A[bi rows, all K] (b x N)  x  B[all K, bj cols] (N x b)
// Each block is an ordinary matrix multiply with K = N, done by the same naive
// / tiled kernels, so per-FLOP behaviour is identical to the full problem.
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#ifndef TILE
#define TILE 32            // tile width = thread-block width (32 x 32 = 1024 threads)
#endif

#define CK(call)                                                              \
    do {                                                                      \
        cudaError_t e_ = (call);                                              \
        if (e_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n",                     \
                    cudaGetErrorString(e_), __FILE__, __LINE__);              \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Deterministic matrix contents (same formula on CPU and GPU, values in [-0.5,0.5))
// ---------------------------------------------------------------------------
__host__ __device__ inline float valA(long long i, long long j) {
    return (float)((i * 31 + j * 17) % 101) / 101.0f - 0.5f;
}
__host__ __device__ inline float valB(long long i, long long j) {
    return (float)((i * 13 + j * 29) % 97) / 97.0f - 0.5f;
}

// Fill a rows x cols row-major buffer with element (r0 + r, c0 + c) of A or B.
__global__ void generate(float* buf, long long rows, long long cols,
                         long long r0, long long c0, int which) {
    size_t total  = (size_t)rows * (size_t)cols;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        long long r = (long long)(idx / cols), c = (long long)(idx % cols);
        buf[idx] = which == 0 ? valA(r0 + r, c0 + c) : valB(r0 + r, c0 + c);
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: SIMPLE (naive) matrix multiplication
//   One thread computes one element of C and reads a full row of A and a full
//   column of B directly from global memory: 2*K global loads per output.
// ---------------------------------------------------------------------------
__global__ void naive_matmul(const float* __restrict__ A, const float* __restrict__ B,
                             float* __restrict__ C, int M, int Ncols, int K,
                             size_t lda, size_t ldb, size_t ldc) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < Ncols) {
        float sum = 0.0f;
        const float* a = A + (size_t)row * lda;
        for (int k = 0; k < K; ++k)
            sum += a[k] * B[(size_t)k * ldb + col];
        C[(size_t)row * ldc + col] = sum;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: TILED matrix multiplication (shared memory)
//   A TILE x TILE thread block loads one TILE x TILE tile of A and one of B into
//   shared memory (one element per thread, coalesced), synchronises, and every
//   thread then does TILE multiply-adds from fast shared memory.  Each value
//   fetched from global memory is reused TILE times, so global traffic drops
//   by a factor of TILE compared with the naive kernel.
// ---------------------------------------------------------------------------
__global__ void tiled_matmul(const float* __restrict__ A, const float* __restrict__ B,
                             float* __restrict__ C, int M, int Ncols, int K,
                             size_t lda, size_t ldb, size_t ldc) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int t = 0; t < K; t += TILE) {
        int ak = t + tx;               // column of A this thread loads
        int bk = t + ty;               // row of B this thread loads
        As[ty][tx] = (row < M && ak < K)     ? A[(size_t)row * lda + ak] : 0.0f;
        Bs[ty][tx] = (bk < K && col < Ncols) ? B[(size_t)bk * ldb + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k)
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < Ncols)
        C[(size_t)row * ldc + col] = sum;
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
enum KernelId { NAIVE = 0, TILED = 1 };
static const char* kname(int k) { return k == NAIVE ? "naive" : "tiled"; }

static void launch(int k, const float* A, const float* B, float* C, int M, int Nc, int K,
                   size_t lda, size_t ldb, size_t ldc) {
    dim3 block(TILE, TILE);
    dim3 grid((Nc + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    if (k == NAIVE) naive_matmul<<<grid, block>>>(A, B, C, M, Nc, K, lda, ldb, ldc);
    else            tiled_matmul<<<grid, block>>>(A, B, C, M, Nc, K, lda, ldb, ldc);
    CK(cudaGetLastError());
}

static void gen(float* buf, long long rows, long long cols, long long r0, long long c0, int which) {
    generate<<<4096, 256>>>(buf, rows, cols, r0, c0, which);
    CK(cudaGetLastError());
}

// CPU reference for one element C(i,j) of the full N x N product.
// Returns relative error |gpu - ref| / sum|a*b| (scale-aware, safe near zero).
static double check_element(float gpu, long long i, long long j, long long N) {
    double ref = 0.0, mag = 0.0;
    for (long long k = 0; k < N; ++k) {
        double p = (double)valA(i, k) * (double)valB(k, j);
        ref += p;
        mag += fabs(p);
    }
    return fabs((double)gpu - ref) / std::max(mag, 1e-12);
}

struct Result {
    std::string kernel, mode;
    int block_size = 0;
    long long blocks_total = 1, blocks_timed = 1;
    int reps = 1;
    double measured_ms = 0, total_ms = 0, gflops = 0;
    bool estimated = false, verified = false, verify_ran = false;
    double max_err = 0;
};

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s N [--mode auto|full|blocked] [--all-blocks] [--samples S] "
                        "[--block B] [--reps R] [--kernel both|naive|tiled] [--csv FILE] "
                        "[--no-verify] [--no-warmup]\n", argv[0]);
        return 1;
    }
    long long N = atoll(argv[1]);
    std::string mode = "auto", which = "both", csv;
    bool all_blocks = false, verify = true, warmup = true;
    int samples = 2, reps = 2;
    long long user_block = 0;
    for (int a = 2; a < argc; ++a) {
        std::string s = argv[a];
        auto next = [&]() { if (a + 1 >= argc) { fprintf(stderr, "missing value for %s\n", s.c_str()); exit(1);} return std::string(argv[++a]); };
        if      (s == "--mode")       mode = next();
        else if (s == "--all-blocks") all_blocks = true;
        else if (s == "--samples")    samples = atoi(next().c_str());
        else if (s == "--block")      user_block = atoll(next().c_str());
        else if (s == "--reps")       reps = atoi(next().c_str());
        else if (s == "--kernel")     which = next();
        else if (s == "--csv")        csv = next();
        else if (s == "--no-verify")  verify = false;
        else if (s == "--no-warmup")  warmup = false;
        else { fprintf(stderr, "unknown option %s\n", s.c_str()); return 1; }
    }
    if (N <= 0 || N > 2000000000LL) { fprintf(stderr, "bad N\n"); return 1; }
    samples = std::max(samples, 1); reps = std::max(reps, 1);

    std::vector<int> kernels;
    if (which == "both" || which == "naive") kernels.push_back(NAIVE);
    if (which == "both" || which == "tiled") kernels.push_back(TILED);

    // ---- device info ----
    int dev = 0; CK(cudaSetDevice(dev));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
    size_t freeB, totalB; CK(cudaMemGetInfo(&freeB, &totalB));
    printf("GPU: %s | CC %d.%d | %d SMs | %.1f GB total, %.1f GB free | smem/block %zu KB\n",
           p.name, p.major, p.minor, p.multiProcessorCount, totalB / 1e9, freeB / 1e9,
           p.sharedMemPerBlock / 1024);
    printf("N = %lld, TILE = %d, one matrix = %.2f GB, A+B+C = %.2f GB\n",
           N, TILE, N * N * 4.0 / 1e9, 3.0 * N * N * 4.0 / 1e9);

    double fullBytes = 3.0 * (double)N * (double)N * sizeof(float);
    double budget = 0.85 * (double)freeB;
    bool useFull = (mode == "full") || (mode == "auto" && fullBytes <= budget);
    if (mode == "full" && fullBytes > budget)
        printf("WARNING: --mode full requested but %.1f GB > %.1f GB budget; allocation may fail.\n",
               fullBytes / 1e9, budget / 1e9);

    // ---- warm-up: load the module / initialise the context outside timing ----
    if (warmup) {
        float *w; CK(cudaMalloc(&w, 3 * 64 * 64 * sizeof(float)));
        CK(cudaMemset(w, 0, 3 * 64 * 64 * sizeof(float)));
        for (int k : kernels) launch(k, w, w + 4096, w + 8192, 64, 64, 64, 64, 64, 64);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(w));
    }

    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<Result> results;
    const double totalFlops = 2.0 * (double)N * (double)N * (double)N;

    if (useFull) {
        // ===================== FULL MODE: whole matrices on the GPU =====================
        printf("Mode: full (entire A, B, C resident on GPU)\n");
        size_t bytes = (size_t)N * (size_t)N * sizeof(float);
        float *dA, *dB, *dC;
        CK(cudaMalloc(&dA, bytes)); CK(cudaMalloc(&dB, bytes)); CK(cudaMalloc(&dC, bytes));
        gen(dA, N, N, 0, 0, 0); gen(dB, N, N, 0, 0, 1); CK(cudaDeviceSynchronize());

        for (int k : kernels) {
            Result r; r.kernel = kname(k); r.mode = "full"; r.reps = reps;
            CK(cudaMemset(dC, 0, bytes));
            double sum = 0;
            for (int rep = 0; rep < reps; ++rep) {
                CK(cudaEventRecord(e0));
                launch(k, dA, dB, dC, (int)N, (int)N, (int)N, N, N, N);
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                printf("  %-5s rep %d: %.3f ms\n", r.kernel.c_str(), rep + 1, ms);
                sum += ms;
            }
            r.measured_ms = r.total_ms = sum / reps;
            r.gflops = totalFlops / (r.total_ms * 1e-3) / 1e9;
            if (verify) {
                r.verify_ran = true;
                long long pts[5][2] = {{0, 0}, {N - 1, N - 1}, {N / 2, N / 3}, {N / 7, N - 2}, {N - 3, N / 5}};
                for (auto& pt : pts) {
                    float g; CK(cudaMemcpy(&g, dC + (size_t)pt[0] * N + pt[1], sizeof(float), cudaMemcpyDeviceToHost));
                    r.max_err = std::max(r.max_err, check_element(g, pt[0], pt[1], N));
                }
                r.verified = r.max_err < 1e-3;
            }
            results.push_back(r);
        }
        CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC));
    } else {
        // ===================== BLOCKED MODE: out-of-core over C blocks =====================
        long long b = user_block;
        if (b <= 0) {
            // largest multiple of 1024 such that A-panel + B-panel + C-block fit in the budget
            b = 16384;
            while (b > 1024 && (2.0 * b * N + (double)b * b) * sizeof(float) > budget) b -= 1024;
        }
        b = std::min(b, N);
        long long nb = (N + b - 1) / b;           // blocks per dimension
        long long nFull = N / b;                  // blocks per dimension that are full-size
        printf("Mode: blocked | block %lld x %lld | %lld x %lld = %lld blocks of C | panels %.2f GB each\n",
               b, b, nb, nb, nb * nb, b * N * 4.0 / 1e9);

        std::vector<std::pair<long long, long long>> todo;
        if (all_blocks || nFull == 0) {
            for (long long i = 0; i < nb; ++i) for (long long j = 0; j < nb; ++j) todo.push_back({i, j});
        } else {
            long long nf2 = nFull * nFull;
            long long S = std::min<long long>(samples, nf2);
            for (long long s = 0; s < S; ++s) {            // spread samples over the matrix
                long long idx = std::min(s * nf2 / S + (nf2 / S) / 2, nf2 - 1);
                todo.push_back({idx / nFull, idx % nFull});
            }
            std::sort(todo.begin(), todo.end());
            todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
        }
        bool sampled = (long long)todo.size() < nb * nb;
        printf("Timing %zu of %lld blocks%s\n", todo.size(), nb * nb,
               sampled ? " (sampled: total time is extrapolated by FLOP count)" : "");

        float *dA, *dB, *dC;
        CK(cudaMalloc(&dA, (size_t)b * N * sizeof(float)));
        CK(cudaMalloc(&dB, (size_t)N * b * sizeof(float)));
        CK(cudaMalloc(&dC, (size_t)b * b * sizeof(float)));

        for (int k : kernels) {
            Result r; r.kernel = kname(k); r.mode = sampled ? "blocked-sampled" : "blocked-all";
            r.block_size = (int)b; r.blocks_total = nb * nb; r.blocks_timed = (long long)todo.size();
            double ms_sum = 0, flops_timed = 0;
            for (size_t t = 0; t < todo.size(); ++t) {
                long long bi = todo[t].first, bj = todo[t].second;
                long long r0 = bi * b, c0 = bj * b;
                long long m = std::min(b, N - r0), n = std::min(b, N - c0);
                gen(dA, m, N, r0, 0, 0);          // A rows r0..r0+m, all K columns  (ld = N)
                gen(dB, N, n, 0, c0, 1);          // B all K rows, cols c0..c0+n     (ld = n)
                CK(cudaMemset(dC, 0, (size_t)b * b * sizeof(float)));
                CK(cudaDeviceSynchronize());

                CK(cudaEventRecord(e0));
                launch(k, dA, dB, dC, (int)m, (int)n, (int)N, N, n, n);
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                ms_sum += ms; flops_timed += 2.0 * m * n * (double)N;
                printf("  %-5s block (%lld,%lld) %lldx%lld: %.3f ms\n", r.kernel.c_str(), bi, bj, m, n, ms);

                if (verify && (t == 0 || t + 1 == todo.size() || t % 16 == 0)) {
                    r.verify_ran = true;
                    long long pts[2][2] = {{0, 0}, {m - 1, n / 2}};
                    for (auto& pt : pts) {
                        float g; CK(cudaMemcpy(&g, dC + (size_t)pt[0] * n + pt[1], sizeof(float), cudaMemcpyDeviceToHost));
                        r.max_err = std::max(r.max_err, check_element(g, r0 + pt[0], c0 + pt[1], N));
                    }
                }
            }
            r.measured_ms = ms_sum;
            r.total_ms = ms_sum * (totalFlops / flops_timed);
            r.estimated = sampled;
            r.gflops = flops_timed / (ms_sum * 1e-3) / 1e9;
            r.verified = r.verify_ran && r.max_err < 1e-3;
            results.push_back(r);
        }
        CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC));
    }

    // ---- summary ----
    printf("\n%-6s %-16s %14s %14s %10s %10s\n", "kernel", "mode", "measured_ms", "total_ms", "GFLOP/s", "check");
    for (auto& r : results)
        printf("%-6s %-16s %14.2f %14.2f%s %10.1f %10s\n", r.kernel.c_str(), r.mode.c_str(), r.measured_ms,
               r.total_ms, r.estimated ? "*" : " ", r.gflops,
               !r.verify_ran ? "skipped" : (r.verified ? "PASS" : "FAIL"));
    if (results.size() == 2)
        printf("Speed-up tiled vs naive: %.2fx\n", results[0].total_ms / results[1].total_ms);
    if (!results.empty() && results[0].estimated) printf("* estimated from timed blocks\n");

    if (!csv.empty()) {
        FILE* f = fopen(csv.c_str(), "a");
        if (!f) { perror("csv"); return 1; }
        fseek(f, 0, SEEK_END);
        if (ftell(f) == 0)
            fprintf(f, "gpu,cc,sms,mem_gb,N,tile,kernel,mode,block_size,blocks_total,blocks_timed,reps,"
                       "measured_ms,total_ms,gflops,estimated,verified,max_rel_err\n");
        for (auto& r : results)
            fprintf(f, "\"%s\",%d.%d,%d,%.1f,%lld,%d,%s,%s,%d,%lld,%lld,%d,%.4f,%.4f,%.2f,%d,%s,%.3e\n",
                    p.name, p.major, p.minor, p.multiProcessorCount, totalB / 1e9, N, TILE,
                    r.kernel.c_str(), r.mode.c_str(), r.block_size, r.blocks_total, r.blocks_timed, r.reps,
                    r.measured_ms, r.total_ms, r.gflops, r.estimated ? 1 : 0,
                    !r.verify_ran ? "skipped" : (r.verified ? "PASS" : "FAIL"), r.max_err);
        fclose(f);
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    for (auto& r : results) if (r.verify_ran && !r.verified) return 2;
    return 0;
}
