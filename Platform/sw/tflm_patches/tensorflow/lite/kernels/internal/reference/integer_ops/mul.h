/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_MUL_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_MUL_H_

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "fast_quant.h"
#include "fixedpoint/fixedpoint.h"
#include "npu_ew.h"
#include "ruy/profiler/instrumentation.h"  // from @ruy
#include "tensorflow/lite/kernels/internal/common.h"

namespace tflite {
namespace reference_integer_ops {

namespace mul_fast {

inline void BuildRowLut(int32_t fixed_val, int32_t other_off,
                        const ArithmeticParams& params, int8_t out_lut[256]) {
  const int32_t out_mult = params.output_multiplier;
  const int shift = params.output_shift;
  const int32_t out_off = params.output_offset;
  const int32_t act_min = params.quantized_activation_min;
  const int32_t act_max = params.quantized_activation_max;
  if (shift > 0) {
    for (int u = 0; u < 256; ++u) {
      const int32_t prod = fixed_val * (other_off + static_cast<int8_t>(u));
      const int32_t q =
          fast_srdhm_pos_b(static_cast<int32_t>(static_cast<uint32_t>(prod)
                                                << shift),
                           out_mult) +
          out_off;
      out_lut[u] = fast_clamp_i8(q, act_min, act_max);
    }
  } else {
    const int rshift = -shift;
    const int32_t rmask =
        (rshift == 0) ? 0 : static_cast<int32_t>((1u << rshift) - 1u);
    const int32_t rhalf = rmask >> 1;
    for (int u = 0; u < 256; ++u) {
      const int32_t prod = fixed_val * (other_off + static_cast<int8_t>(u));
      const int32_t h = fast_srdhm_pos_b(prod, out_mult);
      const int32_t q =
          ((rshift == 0)
               ? h
               : ((h >> rshift) +
                  (((h & rmask) > (rhalf + (h < 0 ? 1 : 0))) ? 1 : 0))) +
          out_off;
      out_lut[u] = fast_clamp_i8(q, act_min, act_max);
    }
  }
}

inline void ApplyLut(int size, const int8_t* in_data, int8_t* out_data,
                     const int8_t out_lut[256]) {
  int i = 0;
  for (; i + 4 <= size; i += 4) {
    out_data[i] = out_lut[static_cast<uint8_t>(in_data[i])];
    out_data[i + 1] = out_lut[static_cast<uint8_t>(in_data[i + 1])];
    out_data[i + 2] = out_lut[static_cast<uint8_t>(in_data[i + 2])];
    out_data[i + 3] = out_lut[static_cast<uint8_t>(in_data[i + 3])];
  }
  for (; i < size; ++i) {
    out_data[i] = out_lut[static_cast<uint8_t>(in_data[i])];
  }
}

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
inline void ConfigHwMul(const ArithmeticParams& params) {
  npu_ew_cfg_off(params.input1_offset, params.input2_offset,
                 params.output_offset, params.quantized_activation_min,
                 params.quantized_activation_max);
  npu_ew_cfg_out(params.output_multiplier, params.output_shift);
}

inline void RunHwMulRow(int size, const int8_t* in1, const int8_t* in2,
                        int8_t* out) {
  int i = 0;
  const bool aligned =
      (((reinterpret_cast<uintptr_t>(in1) | reinterpret_cast<uintptr_t>(in2) |
         reinterpret_cast<uintptr_t>(out)) &
        3u) == 0);
  if (aligned) {
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(in1);
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(in2);
    uint32_t* po = reinterpret_cast<uint32_t*>(out);
    const int n4 = size >> 2;
    int j = 0;
    for (; j + 4 <= n4; j += 4) {
      po[j] = npu_ew_mul4(p1[j], p2[j]);
      po[j + 1] = npu_ew_mul4(p1[j + 1], p2[j + 1]);
      po[j + 2] = npu_ew_mul4(p1[j + 2], p2[j + 2]);
      po[j + 3] = npu_ew_mul4(p1[j + 3], p2[j + 3]);
    }
    for (; j < n4; ++j) {
      po[j] = npu_ew_mul4(p1[j], p2[j]);
    }
    i = n4 << 2;
  } else {
    for (; i + 4 <= size; i += 4) {
      uint32_t a4, b4;
      std::memcpy(&a4, in1 + i, 4);
      std::memcpy(&b4, in2 + i, 4);
      uint32_t o4 = npu_ew_mul4(a4, b4);
      std::memcpy(out + i, &o4, 4);
    }
  }
  for (; i < size; ++i) {
    uint32_t o4 = npu_ew_mul4(static_cast<uint8_t>(in1[i]),
                              static_cast<uint8_t>(in2[i]));
    out[i] = static_cast<int8_t>(o4 & 0xFFu);
  }
}

inline void RunHwMulScalarRow(int size, int8_t scalar1, const int8_t* in2,
                              int8_t* out) {
  const uint32_t a4 = static_cast<uint32_t>(static_cast<uint8_t>(scalar1)) *
                      0x01010101u;
  int i = 0;
  const bool aligned =
      (((reinterpret_cast<uintptr_t>(in2) | reinterpret_cast<uintptr_t>(out)) &
        3u) == 0);
  if (aligned) {
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(in2);
    uint32_t* po = reinterpret_cast<uint32_t*>(out);
    const int n4 = size >> 2;
    int j = 0;
    for (; j + 4 <= n4; j += 4) {
      po[j] = npu_ew_mul4(a4, p2[j]);
      po[j + 1] = npu_ew_mul4(a4, p2[j + 1]);
      po[j + 2] = npu_ew_mul4(a4, p2[j + 2]);
      po[j + 3] = npu_ew_mul4(a4, p2[j + 3]);
    }
    for (; j < n4; ++j) {
      po[j] = npu_ew_mul4(a4, p2[j]);
    }
    i = n4 << 2;
  } else {
    for (; i + 4 <= size; i += 4) {
      uint32_t b4;
      std::memcpy(&b4, in2 + i, 4);
      uint32_t o4 = npu_ew_mul4(a4, b4);
      std::memcpy(out + i, &o4, 4);
    }
  }
  for (; i < size; ++i) {
    uint32_t o4 = npu_ew_mul4(a4, static_cast<uint8_t>(in2[i]));
    out[i] = static_cast<int8_t>(o4 & 0xFFu);
  }
}
#endif

}  // namespace mul_fast

template <typename T>
inline void MulElementwise(int size, const ArithmeticParams& params,
                           const T* input1_data, const T* input2_data,
                           T* output_data) {
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
  if (sizeof(T) == 1 && size >= 4) {
    mul_fast::ConfigHwMul(params);
    mul_fast::RunHwMulRow(size, reinterpret_cast<const int8_t*>(input1_data),
                          reinterpret_cast<const int8_t*>(input2_data),
                          reinterpret_cast<int8_t*>(output_data));
    return;
  }
#endif
  const int32_t off1 = params.input1_offset;
  const int32_t off2 = params.input2_offset;
  const int32_t out_mult = params.output_multiplier;
  const int shift = params.output_shift;
  const int32_t out_off = params.output_offset;
  const int32_t act_min = params.quantized_activation_min;
  const int32_t act_max = params.quantized_activation_max;

  if (shift > 0) {
    for (int i = 0; i < size; ++i) {
      const int32_t prod = (off1 + input1_data[i]) * (off2 + input2_data[i]);
      const int32_t q =
          out_off +
          fast_srdhm_pos_b(
              static_cast<int32_t>(static_cast<uint32_t>(prod) << shift),
              out_mult);
      output_data[i] = static_cast<T>(std::min(act_max, std::max(act_min, q)));
    }
  } else {
    const int rshift = -shift;
    const int32_t rmask =
        (rshift == 0) ? 0 : static_cast<int32_t>((1u << rshift) - 1u);
    const int32_t rhalf = rmask >> 1;
    for (int i = 0; i < size; ++i) {
      const int32_t prod = (off1 + input1_data[i]) * (off2 + input2_data[i]);
      const int32_t h = fast_srdhm_pos_b(prod, out_mult);
      const int32_t q =
          out_off +
          ((rshift == 0)
               ? h
               : ((h >> rshift) +
                  (((h & rmask) > (rhalf + (h < 0 ? 1 : 0))) ? 1 : 0)));
      output_data[i] = static_cast<T>(std::min(act_max, std::max(act_min, q)));
    }
  }
}

template <typename T>
inline void Mul(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const T* input1_data,
                const RuntimeShape& input2_shape, const T* input2_data,
                const RuntimeShape& output_shape, T* output_data) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  ruy::profiler::ScopeLabel label("Mul/8bit");
  int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);
  if (g_npu_active_rows > 0 && output_shape.DimensionsCount() >= 2) {
    const int last = output_shape.Dims(output_shape.DimensionsCount() - 1);
    const int outer = flat_size / last;
    flat_size = npu_eff_rows(outer) * last;
  }
  MulElementwise(flat_size, params, input1_data, input2_data, output_data);
}

// Mul with 16 bit inputs and int8_t outputs.
inline void Mul(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const int16_t* input1_data,
                const RuntimeShape& input2_shape, const int16_t* input2_data,
                const RuntimeShape& output_shape, int8_t* output_data) {
  ruy::profiler::ScopeLabel label("Mul/Int16Int8");
  int32_t output_offset = params.output_offset;
  int32_t output_activation_min = params.quantized_activation_min;
  int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);

  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  for (int i = 0; i < flat_size; i++) {
    using F0 = gemmlowp::FixedPoint<std::int16_t, 0>;

    F0 unclamped_result =
        F0::FromRaw(input1_data[i]) * F0::FromRaw(input2_data[i]);
    int16_t rescaled_result =
        gemmlowp::RoundingDivideByPOT(unclamped_result.raw(), 8);
    int16_t clamped_result = std::min<int16_t>(
        output_activation_max - output_offset, rescaled_result);
    clamped_result = std::max<int16_t>(output_activation_min - output_offset,
                                       clamped_result);
    output_data[i] = output_offset + clamped_result;
  }
}

template <typename T>
inline void BroadcastMul4DSlow(
    const ArithmeticParams& params, const RuntimeShape& input1_shape,
    const T* input1_data, const RuntimeShape& input2_shape,
    const T* input2_data, const RuntimeShape& output_shape, T* output_data) {
  ruy::profiler::ScopeLabel label("BroadcastMul4DSlow");

  const RuntimeShape ext_out = RuntimeShape::ExtendedShape(4, output_shape);
  const RuntimeShape ext_in1 = RuntimeShape::ExtendedShape(4, input1_shape);
  const RuntimeShape ext_in2 = RuntimeShape::ExtendedShape(4, input2_shape);

  if (sizeof(T) == 1) {
    const int8_t* in1 = reinterpret_cast<const int8_t*>(input1_data);
    const int8_t* in2 = reinterpret_cast<const int8_t*>(input2_data);
    int8_t* out = reinterpret_cast<int8_t*>(output_data);
    const int out_size = output_shape.FlatSize();
    const int in1_size = input1_shape.FlatSize();
    const int in2_size = input2_shape.FlatSize();

    // Case 1: Scalar broadcast on input2 (e.g. (1,8,125,125) * ())
    if (in2_size == 1 && in1_size == out_size) {
      int8_t out_lut[256];
      mul_fast::BuildRowLut(params.input2_offset + in2[0], params.input1_offset,
                            params, out_lut);
      bool all_same = true;
      const int8_t v0 = out_lut[0];
      for (int u = 1; u < 256; ++u) {
        if (out_lut[u] != v0) {
          all_same = false;
          break;
        }
      }
      if (g_npu_active_rows > 0 && output_shape.DimensionsCount() == 4 &&
          ext_out.Dims(2) == ext_out.Dims(3) &&
          ext_out.Dims(2) == g_npu_seq_len) {
        const int H = ext_out.Dims(0) * ext_out.Dims(1);
        const int S = ext_out.Dims(2);
        const int L = npu_eff_rows(S);
        for (int h = 0; h < H; ++h) {
          const int h_off = h * S * S;
          for (int r = 0; r < L; ++r) {
            const int off = h_off + r * S;
            if (all_same) {
              fast_memset(out + off, static_cast<uint8_t>(v0), L);
            } else {
              mul_fast::ApplyLut(L, in1 + off, out + off, out_lut);
            }
          }
        }
        return;
      }
      if (all_same) {
        fast_memset(out, static_cast<uint8_t>(v0), out_size);
      } else {
        mul_fast::ApplyLut(out_size, in1, out, out_lut);
      }
      return;
    }

    // Case 2: Scalar broadcast on input1
    if (in1_size == 1 && in2_size == out_size) {
      int8_t out_lut[256];
      mul_fast::BuildRowLut(params.input1_offset + in1[0], params.input2_offset,
                            params, out_lut);
      bool all_same = true;
      const int8_t v0 = out_lut[0];
      for (int u = 1; u < 256; ++u) {
        if (out_lut[u] != v0) {
          all_same = false;
          break;
        }
      }
      if (all_same) {
        fast_memset(out, static_cast<uint8_t>(v0), out_size);
      } else {
        mul_fast::ApplyLut(out_size, in2, out, out_lut);
      }
      return;
    }

    // Case 3: Outer-product broadcast (1,1,R,1) * (1,1,1,C) -> (1,1,R,C)
    if (ext_out.Dims(0) == 1 && ext_out.Dims(1) == 1 &&
        ext_in1.Dims(0) == 1 && ext_in1.Dims(1) == 1 &&
        ext_in1.Dims(2) == ext_out.Dims(2) && ext_in1.Dims(3) == 1 &&
        ext_in2.Dims(0) == 1 && ext_in2.Dims(1) == 1 &&
        ext_in2.Dims(2) == 1 && ext_in2.Dims(3) == ext_out.Dims(3)) {
      const int R = npu_eff_rows(ext_out.Dims(2));
      const int C = ext_out.Dims(3);
      int16_t seen_row[256];
      for (int u = 0; u < 256; ++u) seen_row[u] = -1;
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
      mul_fast::ConfigHwMul(params);
      for (int r = 0; r < R; ++r) {
        const uint8_t key = static_cast<uint8_t>(in1[r]);
        int8_t* dst = out + r * C;
        if (seen_row[key] >= 0) {
          fast_memcpy(dst, out + static_cast<int>(seen_row[key]) * C, C);
        } else {
          mul_fast::RunHwMulScalarRow(C, in1[r], in2, dst);
          seen_row[key] = static_cast<int16_t>(r);
        }
      }
#else
      int8_t row_lut[256];
      for (int r = 0; r < R; ++r) {
        const uint8_t key = static_cast<uint8_t>(in1[r]);
        int8_t* dst = out + r * C;
        if (seen_row[key] >= 0) {
          fast_memcpy(dst, out + static_cast<int>(seen_row[key]) * C, C);
        } else {
          mul_fast::BuildRowLut(params.input1_offset + in1[r],
                                params.input2_offset, params, row_lut);
          mul_fast::ApplyLut(C, in2, dst, row_lut);
          seen_row[key] = static_cast<int16_t>(r);
        }
      }
#endif
      return;
    }

    // Case 4: Row-scalar broadcast (B,Y,X,1) * (B,Y,X,C) -> (B,Y,X,C)
    if (ext_in2.Dims(0) == ext_out.Dims(0) &&
        ext_in2.Dims(1) == ext_out.Dims(1) &&
        ext_in2.Dims(2) == ext_out.Dims(2) &&
        ext_in2.Dims(3) == ext_out.Dims(3) &&
        ext_in1.Dims(0) == ext_out.Dims(0) &&
        ext_in1.Dims(1) == ext_out.Dims(1) &&
        ext_in1.Dims(2) == ext_out.Dims(2) && ext_in1.Dims(3) == 1) {
      const int C = ext_out.Dims(3);
      const int R = npu_eff_rows(out_size / C);
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
      mul_fast::ConfigHwMul(params);
      for (int r = 0; r < R; ++r) {
        mul_fast::RunHwMulScalarRow(C, in1[r], in2 + r * C, out + r * C);
      }
#else
      int last_key = -1;
      int8_t row_lut[256];
      for (int r = 0; r < R; ++r) {
        const int key = static_cast<uint8_t>(in1[r]);
        if (key != last_key) {
          mul_fast::BuildRowLut(params.input1_offset + in1[r],
                                params.input2_offset, params, row_lut);
          last_key = key;
        }
        mul_fast::ApplyLut(C, in2 + r * C, out + r * C, row_lut);
      }
#endif
      return;
    }
  }

  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  NdArrayDescsForElementwiseBroadcast(input1_shape, input2_shape, &desc1,
                                      &desc2);

  for (int b = 0; b < ext_out.Dims(0); ++b) {
    for (int y = 0; y < ext_out.Dims(1); ++y) {
      for (int x = 0; x < ext_out.Dims(2); ++x) {
        for (int c = 0; c < ext_out.Dims(3); ++c) {
          const int32_t input1_val =
              params.input1_offset +
              input1_data[SubscriptToIndex(desc1, b, y, x, c)];
          const int32_t input2_val =
              params.input2_offset +
              input2_data[SubscriptToIndex(desc2, b, y, x, c)];
          const int32_t unclamped_result =
              params.output_offset +
              fast_mul_quant(input1_val * input2_val, params.output_multiplier,
                             params.output_shift);
          const int32_t clamped_output = std::min(
              params.quantized_activation_max,
              std::max(params.quantized_activation_min, unclamped_result));
          output_data[Offset(ext_out, b, y, x, c)] =
              static_cast<T>(clamped_output);
        }
      }
    }
  }
}

}  // namespace reference_integer_ops
}  // namespace tflite
#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_MUL_H_
