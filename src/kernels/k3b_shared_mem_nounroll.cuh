#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

// K3b: identical to k3 EXCEPT the inner loop trip count comes from `bs`.
// All index arithmetic stays compile-time. This isolates the unrolling effect
// alone, with no integer div/mod and no runtime strides.
template <const uint BLOCKSIZE>
__global__ void k3b_shared_mem_nounroll(int M, int N, int K, float alpha,
                                        const float *A, const float *B,
                                        float beta, float *C, int bs) {

  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE;
  const uint tRow = threadIdx.x / BLOCKSIZE;

  A += bkRow * BLOCKSIZE * K;
  B += bkCol * BLOCKSIZE;
  C += BLOCKSIZE * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[tRow * BLOCKSIZE + tCol] = A[tRow * K + tCol];
    Bs[tRow * BLOCKSIZE + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int iDot = 0; iDot < bs; iDot++) { // runtime trip count, everything else static
      acc += As[tRow * BLOCKSIZE + iDot] * Bs[iDot * BLOCKSIZE + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}

void run_k3b(int M, int N, int K, float alpha, float *A, float *B, float beta,
             float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32 * 32);
  cudaFuncSetAttribute(k3b_shared_mem_nounroll<32>,
                       cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  k3b_shared_mem_nounroll<32>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C, 32);
}
