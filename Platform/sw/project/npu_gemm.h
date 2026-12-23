#ifndef PLATFORM_SW_PROJECT_NPU_GEMM_H_
#define PLATFORM_SW_PROJECT_NPU_GEMM_H_

#include <stdint.h>

// Hardware-accelerated INT8 GEMM with bit-exact TFLM double-rounding requantization:
//   C[m, n] = Clamp(Requant(sum_k (A[m, k] + zpA) * (B[n, k] + zpB) + bias[n]) + zpOut,
//                   act_min, act_max)
// Both A[M, K] and B[N, K] are row-major with arbitrary byte strides and alignment.
// C[M, N] is row-major with arbitrary byte stride and alignment.
void npu_gemm_int8(
    int M, int N, int K,
    const int8_t* a_data, int a_stride,
    const int8_t* b_data, int b_stride, bool b_is_const,
    const int32_t* bias_data,
    int8_t* c_data, int c_stride,
    int32_t zpA, int32_t zpB, int32_t zpOut,
    int32_t output_multiplier, int output_shift,
    int32_t act_min, int32_t act_max);

#endif  // PLATFORM_SW_PROJECT_NPU_GEMM_H_
