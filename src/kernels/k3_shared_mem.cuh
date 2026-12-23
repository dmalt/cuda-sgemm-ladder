#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

template <const uint BLOCKSIZE>
__global__ void k3_shared_mem(int M, int N, int K, float alpha, const float *A,
                              const float *B, float beta, float *C) {
  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE; // thread column
  const uint tRow = threadIdx.x / BLOCKSIZE; // thread row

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

    for (int i = 0; i < BLOCKSIZE; i++) {
      acc += As[tRow * BLOCKSIZE + i] * Bs[i * BLOCKSIZE + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}

void run_k3(int M, int N, int K, float alpha, float *A, float *B, float beta,
            float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32 * 32);
  // L1 cache becomes useless, since we access GMEM only via SMEM, so we carve
  // out all of L1 to SMEM. This doesn't currently make a difference, since
  // occupancy is limited by reg and thread count, but it's good to do anyway.
  cudaFuncSetAttribute(k3_shared_mem<32>,
                       cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  k3_shared_mem<32><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
