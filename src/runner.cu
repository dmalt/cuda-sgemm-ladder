#include "common.cuh"
#include "kernels.cuh"
#include "runner.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void cuda_check(cudaError_t error, const char *file, int line) {
  if (error != cudaSuccess) {
    printf("[CUDA ERROR] at file %s:%d:\n%s\n", file, line,
           cudaGetErrorString(error));
    exit(EXIT_FAILURE);
  }
};

#define cuda_check(err) (cuda_check(err, __FILE__, __LINE__))

void cuda_device_info() {
  int deviceId;

  cudaGetDevice(&deviceId);

  cudaDeviceProp props{};
  cudaGetDeviceProperties(&props, deviceId);

  printf("Device ID: %d\n\
    Name: %s\n\
    Compute Capability: %d.%d\n\
    memoryBusWidth: %d\n\
    maxThreadsPerBlock: %d\n\
    maxThreadsPerMultiProcessor: %d\n\
    maxRegsPerBlock: %d\n\
    maxRegsPerMultiProcessor: %d\n\
    totalGlobalMem: %zuMB\n\
    sharedMemPerBlock: %zuKB\n\
    sharedMemPerMultiprocessor: %zuKB\n\
    totalConstMem: %zuKB\n\
    multiProcessorCount: %d\n\
    Warp Size: %d\n",
         deviceId, props.name, props.major, props.minor, props.memoryBusWidth,
         props.maxThreadsPerBlock, props.maxThreadsPerMultiProcessor,
         props.regsPerBlock, props.regsPerMultiprocessor,
         props.totalGlobalMem / 1024 / 1024, props.sharedMemPerBlock / 1024,
         props.sharedMemPerMultiprocessor / 1024, props.totalConstMem / 1024,
         props.multiProcessorCount, props.warpSize);
};

void randomize_matrix(float *mat, int N) {
  // NOTICE: Use gettimeofday instead of srand((unsigned)time(NULL)); the time
  // precision is too low and the same random number is generated.
  struct timeval time{};
  gettimeofday(&time, nullptr);
  srand(time.tv_usec);
  for (int i = 0; i < N; i++) {
    float tmp = (float)(rand() % 5) + 0.01 * (rand() % 5);
    tmp = (rand() % 2 == 0) ? tmp : tmp * (-1.);
    mat[i] = tmp;
  }
}

void print_matrix(const float *A, int M, int N, std::ofstream &fs) {
  int i;
  fs << std::setprecision(2)
     << std::fixed; // Set floating-point precision and fixed notation
  fs << "[";
  for (i = 0; i < M * N; i++) {
    if ((i + 1) % N == 0)
      fs << std::setw(5) << A[i]; // Set field width and write the value
    else
      fs << std::setw(5) << A[i] << ", ";
    if ((i + 1) % N == 0) {
      if (i + 1 < M * N)
        fs << ";\n";
    }
  }
  fs << "]\n";
}

bool verify_matrix(float *matRef, float *matOut, int N) {
  double diff = 0.0;
  int i;
  for (i = 0; i < N; i++) {
    diff = std::fabs(matRef[i] - matOut[i]);
    if (isnan(diff) || diff > 0.01) {
      printf("Divergence! Should %5.2f, Is %5.2f (Diff %5.2f) at %d\n",
             matRef[i], matOut[i], diff, i);
      return false;
    }
  }
  return true;
}

SgemmArgsHost make_rand_matrices(int max_size, float alpha, float beta) {
  SgemmArgsHost m;
  const size_t s = sizeof(float) * max_size * max_size;
  m.M = max_size;
  m.N = max_size;
  m.K = max_size;
  m.A = (float *)malloc(s);
  m.B = (float *)malloc(s);
  m.C = (float *)malloc(s);
  m.alpha = alpha;
  m.beta = beta;

  randomize_matrix(m.A, max_size * max_size);
  randomize_matrix(m.B, max_size * max_size);
  randomize_matrix(m.C, max_size * max_size);
  return m;
}

void free_matrices(SgemmArgsHost &mh) {
  free(mh.A);
  free(mh.B);
  free(mh.C);
  mh.A = nullptr;
  mh.B = nullptr;
  mh.C = nullptr;
}

SgemmArgsDevice to_device(const SgemmArgsHost &mh) {
  SgemmArgsDevice md;
  const size_t sA = sizeof(float) * mh.M * mh.K;
  const size_t sB = sizeof(float) * mh.K * mh.N;
  const size_t sC = sizeof(float) * mh.M * mh.N;

  cuda_check(cudaMalloc((void **)&md.dA, sA));
  cuda_check(cudaMalloc((void **)&md.dB, sB));
  cuda_check(cudaMalloc((void **)&md.dC, sC));

  cuda_check(cudaMemcpy(md.dA, mh.A, sA, cudaMemcpyHostToDevice));
  cuda_check(cudaMemcpy(md.dB, mh.B, sB, cudaMemcpyHostToDevice));
  cuda_check(cudaMemcpy(md.dC, mh.C, sC, cudaMemcpyHostToDevice));

  md.M = mh.M;
  md.N = mh.N;
  md.K = mh.K;
  md.alpha = mh.alpha;
  md.beta = mh.beta;
  return md;
}

void free_matrices(SgemmArgsDevice &md) {
  cudaFree(md.dA);
  cudaFree(md.dB);
  cudaFree(md.dC);
}

void run_cublas_fp32(cublasHandle_t handle, SgemmArgsDevice &md) {
  // cuBLAS uses column-major order. So we change the order of our row-major A &
  // B, since (B^T*A^T)^T = (A*B)
  // This runs cuBLAS in full fp32 mode
  cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, md.N, md.M, md.K, &md.alpha,
               md.dB, CUDA_R_32F, md.N, md.dA, CUDA_R_32F, md.K, &md.beta,
               md.dC, CUDA_R_32F, md.N, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

using Launcher = void (*)(int M, int N, int K, float alpha, float *A, float *B,
                          float beta, float *C);

struct Kernel {
  std::string id;
  std::string description;
  Launcher run;
};

const std::vector<Kernel> KERNELS = {
    {"1", "naive", run_k1},
    {"2", "coalesced", run_k2},
    {"2a", "coalesced, indices swapped", run_k2a},
    {"2b", "coalesced, grid swapped", run_k2b},
    {"3", "shared memory", run_k3},
    {"3a", "shared memory, runtime block size", run_k3a},
    {"3b", "shared memory, inner loop not unrolled", run_k3b},
    {"3c-43", "shared memory, As row stride 43", run_k3c<43>},
    {"3c-46", "shared memory, As row stride 46", run_k3c<46>},
    {"3c-48", "shared memory, As row stride 48", run_k3c<48>},
    {"4", "1D block tiling", run_k4},
    {"5", "2D block tiling", run_k5},
    {"6", "vectorized loads", run_k6},
    {"7", "reduced bank conflicts", run_k7},
    {"8", "warp tiling, BK=8, WN=32", run_k8},
    {"8a", "warp tiling, BK=16, WN=32", run_k8a},
    {"8b", "warp tiling, BK=16, WN=64", run_k8b},
    {"10-boehm", "Boehm's warp tiling, for comparison", run_k10_boehm},
};

const Kernel *find_kernel(const std::string &id) {
  for (const Kernel &k : KERNELS) {
    if (k.id == id)
      return &k;
  }
  return nullptr;
}

bool kernel_exists(const std::string &id) { return find_kernel(id) != nullptr; }

void run_kernel(const std::string &id, SgemmArgsDevice &md) {
  const Kernel *k = find_kernel(id);
  if (!k)
    throw std::invalid_argument("Unknown kernel " + id);
  k->run(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
}

void list_kernels() {
  std::cerr << " 0\tcuBLAS\n";
  for (const Kernel &k : KERNELS) {
    std::cerr << " " << k.id << "\t" << k.description << "\n";
  }
}
