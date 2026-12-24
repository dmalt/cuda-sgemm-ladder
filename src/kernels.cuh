#pragma once

#include "kernels/k1_naive.cuh"
#include "kernels/k2_coalesce.cuh"
#include "kernels/k2a_coalesce_indswap.cuh"
#include "kernels/k2b_coalesce_gridswap.cuh"
#include "kernels/k3_shared_mem.cuh"
#include "kernels/k3a_shared_mem_runtime.cuh"
#include "kernels/k3b_shared_mem_nounroll.cuh"
#include "kernels/k3c_shared_mem_stride.cuh"
#include "kernels/k4_1d_blocktiling.cuh"
#include "kernels/k5_2d_blocktiling.cuh"
#include "kernels/k6_vectorize.cuh"
#include "kernels/k7_bank_conflicts.cuh"
