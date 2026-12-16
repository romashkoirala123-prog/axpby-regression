#include "axpby.hpp"

// Core GPU Kernel: C[idx] = alpha * A[idx] + beta * B[idx]
__global__ void axpby_kernel(float alpha, const float* __restrict__ A,
                             float beta,  const float* __restrict__ B,
                             float* __restrict__ C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = alpha * A[idx] + beta * B[idx];
    }
}

// Helper GPU Kernel: Fill vector with a constant (used for bias vector)
__global__ void fill_kernel(float* vec, float value, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        vec[idx] = value;
    }
}

void launch_axpby(float alpha, const float* d_A,
                  float beta,  const float* d_B,
                  float* d_C,  int N) {
    const int threadsPerBlock = 256;
    const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    hipLaunchKernelGGL(axpby_kernel,
                       dim3(blocksPerGrid),
                       dim3(threadsPerBlock),
                       0, 0,
                       alpha, d_A, beta, d_B, d_C, N);
    HIP_CHECK(hipGetLastError());
}

void launch_fill(float* d_vec, float value, int N) {
    const int threadsPerBlock = 256;
    const int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    hipLaunchKernelGGL(fill_kernel,
                       dim3(blocksPerGrid),
                       dim3(threadsPerBlock),
                       0, 0,
                       d_vec, value, N);
    HIP_CHECK(hipGetLastError());
}