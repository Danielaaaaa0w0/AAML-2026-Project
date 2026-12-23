/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_TRANSPOSE_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_TRANSPOSE_H_

#include <array>
#include <cstdint>
#include <cstring>

#include "fast_quant.h"
#include "npu_ew.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {

namespace reference_ops {

namespace transpose_internal {

// Recursively explores all the dimensions of the output tensor and writes the
// corresponding input tensor data.
//
// - depth: the current depth of the recursion.
// - dims: tensor dimension count, also `perm` size.
// - perm: permutation array.
// - input_data: Running input data pointer. If depth == num_dims-1, this points
//               to the first element of the last dimension to traverse.
// - input_stride: Reverse partial product of input shapes.
// - output_data: Running output data pointer. If depth == num_dims-1, this
//                points to the first element of the last dimension to traverse.
// - output_stride: Reverse partial product of output shapes.
// - output_shape: Shape of the output tensor.
//
// ## Algorithm explanation
//
// Assume a 3D tensor T with a shape of [I, J, K] stored in row major order.
// T[i, j, k] is at position `i*J*K + j*K + k` in the tensor buffer.
//
// If we want to go through the whole tensor iteratively, we can use loops.
//
// ```
// for(i = 0; i < I; ++i) {
//   for(j = 0; j < J; ++j) {
//     for(k = 0; k < K; ++k) {
//        T.data[i*J*K + j*K + k] = ...
//     }
//   }
// }
// ```
//
// We can also compute the offset as we go through the loops.
//
// ```
// stride_i = K * J;
// stride_j = K;
// stride_k = 1;
// for(i = 0; i < I; ++i) {
//   offset_i = i * stride_i;
//   offset_j = 0;
//   for(j = 0; j < J; ++j) {
//     offset_j += stride_j;
//     offset_k = 0;
//     for(k = 0; k < K; ++k) {
//        offset_k += stride_k;
//        T.data[offset_i + offset_j + offset_k] = ...
//     }
//   }
// }
// ```
//
// This nicely extends to a recursive version which is the base of this
// algorithm and supports any number of dimensions.
//
// ```
// shape = [I, J, K]
// strides = [K*J, K, 1]
// void recurse(T* data, shape, strides, depth = 0) {
//   if(depth == shape.size) {
//     *data = ...
//   } else {
//     for(a = 0; a < shape[depth]; ++a) {
//       recurse(data, shape, strides, depth+1);
//       data += strides[depth];
//     }
//   }
// }
// ```
template <typename T>
void TransposeImpl(const int depth, const int dims, const int32_t* perm,
                   const T* input_data, const int* input_stride, T* output_data,
                   const int* output_stride, const int32_t* output_shape) {
  const int dimension_size = output_shape[depth];
  if (depth == dims - 1) {
    const int loop_stride = input_stride[perm[depth]];
    for (int i = 0; i < dimension_size; ++i) {
      output_data[i] = *input_data;
      input_data += loop_stride;
    }
  } else {
    for (int i = 0; i < dimension_size; ++i) {
      TransposeImpl(depth + 1, dims, perm, input_data, input_stride,
                    output_data, output_stride, output_shape);

      input_data += input_stride[perm[depth]];
      output_data += output_stride[depth];
    }
  }
}

// Compile-time switch to get the storage type of the transposition.
template <int Size>
struct TransposeStorageType;

template <>
struct TransposeStorageType<1> {
  using type = int8_t;
};

template <>
struct TransposeStorageType<2> {
  using type = int16_t;
};

template <>
struct TransposeStorageType<4> {
  using type = int32_t;
};

template <>
struct TransposeStorageType<8> {
  using type = int64_t;
};

// Sets up the stride arrays for the recursive transpose algorithm.
//
// Implementation notes:
//
// This is a reverse partial product. We could use standard algorithms to
// implement this but the result is not a readable and is tricky to get right
// because the first element must be set to 1, which leads to offset
// shenanigans:
//
// ```
//   stride[dims - 1] = 1;
//   std::partial_sum(std::make_reverse_iterator(shape + dims),
//                    std::make_reverse_iterator(shape + 1),
//                    stride.rend() - input_rank + 1, std::multiplies());
// ```
//
// Note that Abseil isn't used in kernels implementation. That would make the
// above solution more readable.
inline void SetupTransposeStrides(
    std::array<int, kTransposeMaxDimensions>& stride, const int32_t* shape,
    const int dims) {
  stride[dims - 1] = 1;
  for (int i = dims - 2; i >= 0; --i) {
    stride[i] = stride[i + 1] * shape[i + 1];
  }
}

}  // namespace transpose_internal

// Copies a tensor to an other buffer and permutes its dimensions.
//
// Note: template parameter N is not used anymore. It is kept for API
// compatibility with TFLite micro.
template <typename T, int N = kTransposeMaxDimensions>
void Transpose(const TransposeParams& params, const RuntimeShape& input_shape,
               const T* input_data, const RuntimeShape& output_shape,
               T* output_data) {
  using transpose_internal::SetupTransposeStrides;
  using transpose_internal::TransposeImpl;
  using transpose_internal::TransposeStorageType;
  // Transpose kernel only does rearranging values not numeric evaluations on
  // each cell. It's safe to implement per size of scalar type and this trick
  // keeps the total code size in a reasonable range.
  using StorageType = typename TransposeStorageType<sizeof(T)>::type;
  const StorageType* const input_data_storage =
      reinterpret_cast<const StorageType*>(input_data);
  StorageType* const output_data_storage =
      reinterpret_cast<StorageType*>(output_data);

  const int dims = input_shape.DimensionsCount();

  // Fast paths for 1-byte tensors (INT8 BERT-Medium transposes)
  if (sizeof(T) == 1) {
    const uint8_t* in_u8 = reinterpret_cast<const uint8_t*>(input_data);
    uint8_t* out_u8 = reinterpret_cast<uint8_t*>(output_data);
    const int32_t* in_dims = input_shape.DimsData();

    // Case 1: 4D perm (0, 2, 1, 3): [B, D1, D2, D3] -> [B, D2, D1, D3]
    if (dims == 4 && params.perm[0] == 0 && params.perm[1] == 2 &&
        params.perm[2] == 1 && params.perm[3] == 3) {
      const int B = in_dims[0];
      const int D1 = in_dims[1];
      const int D2 = in_dims[2];
      const int D3 = in_dims[3];
      int D1_lim = D1;
      int D2_lim = D2;
      if (g_npu_active_rows > 0 && g_npu_seq_len > 0 && B == 1) {
        if (D1 == g_npu_seq_len && D2 != g_npu_seq_len) {
          D1_lim = npu_eff_rows(D1);
        } else if (D2 == g_npu_seq_len && D1 != g_npu_seq_len) {
          D2_lim = npu_eff_rows(D2);
        }
      }
      const bool aligned32 =
          ((D3 & 3) == 0) &&
          ((reinterpret_cast<uintptr_t>(in_u8) & 3u) == 0) &&
          ((reinterpret_cast<uintptr_t>(out_u8) & 3u) == 0);
      if (aligned32) {
        const int w3 = D3 >> 2;
        const uint32_t* in_w = reinterpret_cast<const uint32_t*>(in_u8);
        uint32_t* out_w = reinterpret_cast<uint32_t*>(out_u8);
        for (int b = 0; b < B; ++b) {
          const uint32_t* in_b = in_w + b * D1 * D2 * w3;
          uint32_t* out_b = out_w + b * D2 * D1 * w3;
          for (int d2 = 0; d2 < D2_lim; ++d2) {
            uint32_t* dst_row = out_b + d2 * D1 * w3;
            const uint32_t* src_col = in_b + d2 * w3;
            const int src_step = D2 * w3;
            for (int d1 = 0; d1 < D1_lim; ++d1) {
              const uint32_t* s = src_col;
              uint32_t* d = dst_row;
              int k = 0;
              for (; k + 4 <= w3; k += 4) {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = s[3];
                d += 4;
                s += 4;
              }
              for (; k < w3; ++k) {
                *d++ = *s++;
              }
              dst_row += w3;
              src_col += src_step;
            }
          }
        }
      } else {
        for (int b = 0; b < B; ++b) {
          const uint8_t* in_b = in_u8 + b * D1 * D2 * D3;
          uint8_t* out_b = out_u8 + b * D2 * D1 * D3;
          for (int d2 = 0; d2 < D2_lim; ++d2) {
            uint8_t* dst = out_b + d2 * D1 * D3;
            const uint8_t* src = in_b + d2 * D3;
            const int src_step = D2 * D3;
            for (int d1 = 0; d1 < D1_lim; ++d1) {
              fast_memcpy(dst, src, D3);
              dst += D3;
              src += src_step;
            }
          }
        }
      }
      return;
    }

    // Case 2: Swap last two dims (e.g. BatchMatMul TransposeRowsColumns)
    if (dims >= 2 && params.perm[dims - 2] == dims - 1 &&
        params.perm[dims - 1] == dims - 2) {
      bool leading_id = true;
      int outer = 1;
      for (int i = 0; i < dims - 2; ++i) {
        if (params.perm[i] != i) {
          leading_id = false;
          break;
        }
        outer *= in_dims[i];
      }
      if (leading_id) {
        const int R = in_dims[dims - 2];
        const int C = in_dims[dims - 1];
        const int mat_sz = R * C;
        for (int o = 0; o < outer; ++o) {
          const uint8_t* src = in_u8 + o * mat_sz;
          uint8_t* dst = out_u8 + o * mat_sz;
          for (int r0 = 0; r0 < R; r0 += 8) {
            const int r_end = (r0 + 8 < R) ? (r0 + 8) : R;
            for (int c0 = 0; c0 < C; c0 += 8) {
              const int c_end = (c0 + 8 < C) ? (c0 + 8) : C;
              for (int r = r0; r < r_end; ++r) {
                const uint8_t* srow = src + r * C;
                for (int c = c0; c < c_end; ++c) {
                  dst[c * R + r] = srow[c];
                }
              }
            }
          }
        }
        return;
      }
    }
  }

  std::array<int, kTransposeMaxDimensions> input_stride, output_stride;
  SetupTransposeStrides(input_stride, input_shape.DimsData(), dims);
  SetupTransposeStrides(output_stride, output_shape.DimsData(), dims);
  TransposeImpl(0, dims, &params.perm[0], input_data_storage,
                input_stride.data(), output_data_storage, output_stride.data(),
                output_shape.DimsData());
}

}  // namespace reference_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_TRANSPOSE_H_
