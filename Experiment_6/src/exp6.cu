// Experiment 6: Memory Optimization in CUDA
// Part A: Matrix Transpose (Uncoalesced vs. Coalesced with Shared-Memory Padding)
// Part B: Naive Matrix Multiplication (1024 x 1024)
// Reference implementation aligned with the Experiment 6 specification and metrics.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define TILE_DIM 32
#define TRANSPOSE_N 4096
#define MATMUL_N 1024

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__,      \
                         __LINE__, cudaGetErrorString(err));                  \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// Part A.1: Uncoalesced Matrix Transpose
// Adjacent threads read contiguous elements along rows of `in`,
// but write with a stride of N along columns of `out`.
__global__ void transposeUncoalescedKernel(const float* __restrict__ in,
                                           float* __restrict__ out, int N) {
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    if (x < N && y < N) {
        out[x * N + y] = in[y * N + x];
    }
}

// Part A.2: Coalesced Matrix Transpose using Shared Memory + Padding
// Shared memory tile is padded [TILE_DIM][TILE_DIM + 1] to avoid 32-way
// shared-memory bank conflicts when reading transposed columns.
// Block coordinates are swapped on write so global writes are contiguous.
__global__ void transposeCoalescedKernel(const float* __restrict__ in,
                                         float* __restrict__ out, int N) {
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    if (x < N && y < N) {
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    }

    __syncthreads();

    int outX = blockIdx.y * TILE_DIM + threadIdx.x;
    int outY = blockIdx.x * TILE_DIM + threadIdx.y;

    if (outX < N && outY < N) {
        out[outY * N + outX] = tile[threadIdx.x][threadIdx.y];
    }
}

// Part B: Naive Matrix Multiplication (C = A * B)
// Each thread computes one element C[row][col] via repeated global-memory loads.
__global__ void naiveMatMulKernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

static bool verifyTranspose(const std::vector<float>& in,
                            const std::vector<float>& out, int N) {
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            if (std::fabs(out[c * N + r] - in[r * N + c]) > 1e-5f) {
                return false;
            }
        }
    }
    return true;
}

static bool verifyMatMulSample(const std::vector<float>& A,
                               const std::vector<float>& B,
                               const std::vector<float>& C, int N) {
    // Verify a deterministic subset of rows/columns against CPU reference
    const int step = 64;
    for (int r = 0; r < N; r += step) {
        for (int c = 0; c < N; c += step) {
            float ref = 0.0f;
            for (int k = 0; k < N; ++k) {
                ref += A[r * N + k] * B[k * N + c];
            }
            if (std::fabs(C[r * N + c] - ref) > 1e-2f) {
                return false;
            }
        }
    }
    return true;
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::printf("==============================================\n");
    std::printf(" CUDA EXPERIMENT 6: MEMORY OPTIMIZATION\n");
    std::printf("==============================================\n");
    std::printf("GPU: %s\n\n", prop.name);

    // ------------------------------------------------------------------------
    // PART A: MATRIX TRANSPOSE (4096 x 4096)
    // ------------------------------------------------------------------------
    const int N_T = TRANSPOSE_N;
    const size_t bytesT = static_cast<size_t>(N_T) * N_T * sizeof(float);
    dim3 blockT(TILE_DIM, TILE_DIM);
    dim3 gridT((N_T + TILE_DIM - 1) / TILE_DIM, (N_T + TILE_DIM - 1) / TILE_DIM);

    std::printf("PART A: MATRIX TRANSPOSE\n");
    std::printf("Matrix size: %d x %d\n", N_T, N_T);
    std::printf("Block: %d x %d\n", blockT.x, blockT.y);
    std::printf("Grid: %d x %d\n\n", gridT.x, gridT.y);

    std::vector<float> h_inT(N_T * N_T);
    std::vector<float> h_outUncoal(N_T * N_T);
    std::vector<float> h_outCoal(N_T * N_T);
    for (int i = 0; i < N_T * N_T; ++i) {
        h_inT[i] = static_cast<float>(i % 1024) * 0.25f;
    }

    float *d_inT = nullptr, *d_outT = nullptr;
    CUDA_CHECK(cudaMalloc(&d_inT, bytesT));
    CUDA_CHECK(cudaMalloc(&d_outT, bytesT));
    CUDA_CHECK(cudaMemcpy(d_inT, h_inT.data(), bytesT, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up
    transposeUncoalescedKernel<<<gridT, blockT>>>(d_inT, d_outT, N_T);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("Running uncoalesced transpose...\n");
    CUDA_CHECK(cudaEventRecord(start));
    transposeUncoalescedKernel<<<gridT, blockT>>>(d_inT, d_outT, N_T);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float uncoalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&uncoalMs, start, stop));
    CUDA_CHECK(cudaMemcpy(h_outUncoal.data(), d_outT, bytesT, cudaMemcpyDeviceToHost));
    bool passUncoal = verifyTranspose(h_inT, h_outUncoal, N_T);

    std::printf("Running coalesced transpose...\n\n");
    CUDA_CHECK(cudaMemset(d_outT, 0, bytesT));
    CUDA_CHECK(cudaEventRecord(start));
    transposeCoalescedKernel<<<gridT, blockT>>>(d_inT, d_outT, N_T);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float coalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&coalMs, start, stop));
    CUDA_CHECK(cudaMemcpy(h_outCoal.data(), d_outT, bytesT, cudaMemcpyDeviceToHost));
    bool passCoal = verifyTranspose(h_inT, h_outCoal, N_T);

    // Effective bandwidth = (2 * N * N * 4 bytes) / time
    double totalBytesT = 2.0 * static_cast<double>(N_T) * N_T * sizeof(float);
    double uncoalBW = totalBytesT / (uncoalMs * 1e6);  // GB/s (1e9 B/s * 1e-3 s/ms)
    double coalBW = totalBytesT / (coalMs * 1e6);
    double speedupT = uncoalMs / coalMs;

    std::printf("==============================================\n");
    std::printf("       PART A: RESULTS\n");
    std::printf("==============================================\n");
    std::printf("Uncoalesced : %.3f ms | %.2f GB/s | %s\n",
                uncoalMs, uncoalBW, passUncoal ? "PASS" : "FAIL");
    std::printf("Coalesced   : %.3f ms | %.2f GB/s | %s\n\n",
                coalMs, coalBW, passCoal ? "PASS" : "FAIL");
    std::printf("Transpose Speedup: %.2fx\n\n", speedupT);

    CUDA_CHECK(cudaFree(d_inT));
    CUDA_CHECK(cudaFree(d_outT));

    // ------------------------------------------------------------------------
    // PART B: NAIVE MATRIX MULTIPLICATION (1024 x 1024)
    // ------------------------------------------------------------------------
    const int N_M = MATMUL_N;
    const size_t bytesM = static_cast<size_t>(N_M) * N_M * sizeof(float);
    dim3 blockM(TILE_DIM, TILE_DIM);
    dim3 gridM((N_M + TILE_DIM - 1) / TILE_DIM, (N_M + TILE_DIM - 1) / TILE_DIM);

    std::printf("==============================================\n");
    std::printf(" PART B: NAIVE MATRIX MULTIPLICATION\n");
    std::printf("==============================================\n");
    std::printf("Matrix size: %d x %d\n\n", N_M, N_M);

    std::vector<float> h_A(N_M * N_M);
    std::vector<float> h_B(N_M * N_M);
    std::vector<float> h_C(N_M * N_M);
    for (int i = 0; i < N_M * N_M; ++i) {
        h_A[i] = static_cast<float>((i % 13) + 1) * 0.1f;
        h_B[i] = static_cast<float>((i % 7) + 1) * 0.1f;
    }

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytesM));
    CUDA_CHECK(cudaMalloc(&d_B, bytesM));
    CUDA_CHECK(cudaMalloc(&d_C, bytesM));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytesM, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytesM, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(start));
    naiveMatMulKernel<<<gridM, blockM>>>(d_A, d_B, d_C, N_M);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float matmulMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&matmulMs, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytesM, cudaMemcpyDeviceToHost));

    bool passMatMul = verifyMatMulSample(h_A, h_B, h_C, N_M);
    double flops = 2.0 * static_cast<double>(N_M) * N_M * N_M;
    double gflops = flops / (matmulMs * 1e6);

    std::printf("Matrix multiplication results:\n");
    std::printf("Naive MatMul : %.3f ms | %.2f GFLOPS | %s\n\n",
                matmulMs, gflops, passMatMul ? "PASS" : "FAIL");
    std::printf("==============================================\n");
    std::printf(" EXPERIMENT COMPLETED\n");
    std::printf("==============================================\n");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return 0;
}
