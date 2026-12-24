#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

// K3a: full runtime geometry. `bs` replaces BLOCKSIZE everywhere, so the
// index math becomes integer div/mod and the inner loop cannot be unrolled.
__global__ void k3a_shared_mem_runtime(int M, int N, int K, float alpha,
                                       const float *A, const float *B,
                                       float beta, float *C, int bs) {

  __shared__ float As[32 * 32];
  __shared__ float Bs[32 * 32];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % bs; // runtime modulo
  const uint tRow = threadIdx.x / bs; // runtime division

  A += bkRow * bs * K;
  B += bkCol * bs;
  C += bs * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += bs) {
    As[tRow * bs + tCol] = A[tRow * K + tCol];
    Bs[tRow * bs + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += bs;
    B += bs * N;

    for (int iDot = 0; iDot < bs; iDot++) {
      acc += As[tRow * bs + iDot] * Bs[iDot * bs + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}

void run_k3a(int M, int N, int K, float alpha, float *A, float *B, float beta,
             float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32 * 32);
  cudaFuncSetAttribute(k3a_shared_mem_runtime,
                       cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  k3a_shared_mem_runtime<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C,
                                                32);
}
