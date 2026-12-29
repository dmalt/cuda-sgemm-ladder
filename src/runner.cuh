#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <fstream>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

void cuda_check(cudaError_t error, const char *file, int line);
void cuda_device_info();

void randomize_matrix(float *mat, int N);
void print_matrix(const float *A, int M, int N, std::ofstream &fs);
bool verify_matrix(float *mat1, float *mat2, int N);

struct SgemmArgsHost {
  int M;
  int N;
  int K;
  float alpha;
  float beta;
  float *A = nullptr;
  float *B = nullptr;
  float *C = nullptr;
};
void free_matrices(SgemmArgsHost &mh);
SgemmArgsHost make_rand_matrices(int max_size, float alpha, float beta);

struct SgemmArgsDevice {
  int M;
  int N;
  int K;
  float alpha;
  float beta;
  float *dA = nullptr;
  float *dB = nullptr;
  float *dC = nullptr;
};
void free_matrices(SgemmArgsDevice &md);
SgemmArgsDevice to_device(const SgemmArgsHost &mh);

void run_cublas_fp32(cublasHandle_t handle, SgemmArgsDevice &md);
void run_kernel(const std::string &id, SgemmArgsDevice &md);
bool kernel_exists(const std::string &id);
void list_kernels();
