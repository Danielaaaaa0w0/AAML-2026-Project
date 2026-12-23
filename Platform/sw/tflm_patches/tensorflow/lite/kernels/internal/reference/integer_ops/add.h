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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#include "fast_quant.h"
#include "npu_ew.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {
namespace reference_integer_ops {

inline void CheckArithmeticParams(const ArithmeticParams& params) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  TFLITE_DCHECK_GE(-params.input1_offset, std::numeric_limits<int8_t>::min());
  TFLITE_DCHECK_GE(-params.input2_offset, std::numeric_limits<int8_t>::min());
  TFLITE_DCHECK_LE(-params.input1_offset, std::numeric_limits<int8_t>::max());
  TFLITE_DCHECK_LE(-params.input2_offset, std::numeric_limits<int8_t>::max());
}

inline void ElementWise(
    int size, const ArithmeticParams& params, const int8_t* input1_data,
    const int8_t* input2_data, int8_t* output_data,
    void (*check_arithmetic_params)(const ArithmeticParams&),
    int8_t (*binary_func)(int8_t, int8_t, const ArithmeticParams&)) {
  CheckArithmeticParams(params);
  for (int i = 0; i < size; ++i) {
    output_data[i] = binary_func(input1_data[i], input2_data[i], params);
  }
}

inline void BroadcastBinaryFunction4DSlow(
    const ArithmeticParams& params, const RuntimeShape& input1_shape,
    const int8_t* input1_data, const RuntimeShape& input2_shape,
    const int8_t* input2_data, const RuntimeShape& output_shape,
    int8_t* output_data,
    void (*check_arithmetic_params)(const ArithmeticParams&),
    int8_t (*binary_func)(int8_t, int8_t, const ArithmeticParams&)) {
  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  NdArrayDescsForElementwiseBroadcast(input1_shape, input2_shape, &desc1,
                                      &desc2);
  const RuntimeShape extended_output_shape =
      RuntimeShape::ExtendedShape(4, output_shape);

  for (int b = 0; b < extended_output_shape.Dims(0); ++b) {
    for (int y = 0; y < extended_output_shape.Dims(1); ++y) {
      for (int x = 0; x < extended_output_shape.Dims(2); ++x) {
        for (int c = 0; c < extended_output_shape.Dims(3); ++c) {
          output_data[Offset(extended_output_shape, b, y, x, c)] = binary_func(
              input1_data[SubscriptToIndex(desc1, b, y, x, c)],
              input2_data[SubscriptToIndex(desc2, b, y, x, c)], params);
        }
      }
    }
  }
}

inline int8_t AddFunc(int8_t x, int8_t y, const ArithmeticParams& params) {
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_sum = scaled_input1_val + scaled_input2_val;
  const int32_t raw_output =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          raw_sum, params.output_multiplier, params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

namespace add_fast {

inline void BuildInputLuts(const ArithmeticParams& params, int32_t lut1[256],
                           int32_t lut2[256]) {
  const int lshift = params.left_shift;
  for (int u = 0; u < 256; ++u) {
    const int8_t v = static_cast<int8_t>(u);
    lut1[u] = fast_mul_quant_le1(fast_lshift_i32(params.input1_offset + v, lshift),
                                 params.input1_multiplier, params.input1_shift);
    lut2[u] = fast_mul_quant_le1(fast_lshift_i32(params.input2_offset + v, lshift),
                                 params.input2_multiplier, params.input2_shift);
  }
}

inline void ApplyScalarLut(int size, const int8_t* in_data, int8_t* out_data,
                           const int8_t out_lut[256]) {
  bool all_same = true;
  bool is_identity = true;
  const int8_t v0 = out_lut[0];
  for (int u = 0; u < 256; ++u) {
    if (out_lut[u] != v0) all_same = false;
    if (out_lut[u] != static_cast<int8_t>(u)) is_identity = false;
  }
  if (all_same) {
    fast_memset(out_data, static_cast<uint8_t>(v0), size);
    return;
  }
  if (is_identity) {
    if (out_data != in_data) fast_memcpy(out_data, in_data, size);
    return;
  }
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
inline void ConfigHwAdd(const ArithmeticParams& params) {
  npu_ew_cfg_off(params.input1_offset, params.input2_offset,
                 params.output_offset, params.quantized_activation_min,
                 params.quantized_activation_max);
  npu_ew_cfg_in1(params.input1_multiplier, params.input1_shift,
                 params.left_shift);
  npu_ew_cfg_in2(params.input2_multiplier, params.input2_shift);
  npu_ew_cfg_out(params.output_multiplier, params.output_shift);
}

inline void RunHwAddRow(int size, const int8_t* in1, const int8_t* in2,
                        int8_t* out, const ArithmeticParams& params) {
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
      po[j] = npu_ew_add4(p1[j], p2[j]);
      po[j + 1] = npu_ew_add4(p1[j + 1], p2[j + 1]);
      po[j + 2] = npu_ew_add4(p1[j + 2], p2[j + 2]);
      po[j + 3] = npu_ew_add4(p1[j + 3], p2[j + 3]);
    }
    for (; j < n4; ++j) {
      po[j] = npu_ew_add4(p1[j], p2[j]);
    }
    i = n4 << 2;
  } else {
    for (; i + 4 <= size; i += 4) {
      uint32_t a4, b4;
      std::memcpy(&a4, in1 + i, 4);
      std::memcpy(&b4, in2 + i, 4);
      uint32_t o4 = npu_ew_add4(a4, b4);
      std::memcpy(out + i, &o4, 4);
    }
  }
  for (; i < size; ++i) {
    uint32_t o4 = npu_ew_add4(static_cast<uint8_t>(in1[i]),
                              static_cast<uint8_t>(in2[i]));
    out[i] = static_cast<int8_t>(o4 & 0xFFu);
  }
  (void)params;
}
#endif

}  // namespace add_fast

inline void AddElementwise(int size, const ArithmeticParams& params,
                           const int8_t* input1_data, const int8_t* input2_data,
                           int8_t* output_data) {
  CheckArithmeticParams(params);
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
  if (size >= 4) {
    add_fast::ConfigHwAdd(params);
    add_fast::RunHwAddRow(size, input1_data, input2_data, output_data, params);
    return;
  }
#endif
  int32_t lut1[256];
  int32_t lut2[256];
  add_fast::BuildInputLuts(params, lut1, lut2);

  const int32_t out_mult = params.output_multiplier;
  const int rshift = -params.output_shift;
  const int32_t rmask =
      (rshift == 0) ? 0 : static_cast<int32_t>((1u << rshift) - 1u);
  const int32_t rhalf = rmask >> 1;
  const int32_t out_off = params.output_offset;
  const int32_t act_min = params.quantized_activation_min;
  const int32_t act_max = params.quantized_activation_max;

  for (int i = 0; i < size; ++i) {
    const int32_t raw_sum = lut1[static_cast<uint8_t>(input1_data[i])] +
                            lut2[static_cast<uint8_t>(input2_data[i])];
    const int32_t h = fast_srdhm_pos_b(raw_sum, out_mult);
    const int32_t q =
        (rshift == 0)
            ? h
            : ((h >> rshift) +
               (((h & rmask) > (rhalf + (h < 0 ? 1 : 0))) ? 1 : 0));
    output_data[i] = fast_clamp_i8(q + out_off, act_min, act_max);
  }
}

inline void Add(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const int8_t* input1_data,
                const RuntimeShape& input2_shape, const int8_t* input2_data,
                const RuntimeShape& output_shape, int8_t* output_data) {
  CheckArithmeticParams(params);
  int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);
  if (g_npu_active_rows > 0 && output_shape.DimensionsCount() >= 2) {
    const int last = output_shape.Dims(output_shape.DimensionsCount() - 1);
    const int outer = flat_size / last;
    flat_size = npu_eff_rows(outer) * last;
  }
  AddElementwise(flat_size, params, input1_data, input2_data, output_data);
}

inline void BroadcastAdd4DSlow(const ArithmeticParams& params,
                               const RuntimeShape& input1_shape,
                               const int8_t* input1_data,
                               const RuntimeShape& input2_shape,
                               const int8_t* input2_data,
                               const RuntimeShape& output_shape,
                               int8_t* output_data) {
  CheckArithmeticParams(params);
  int out_size = output_shape.FlatSize();
  const int in1_size = input1_shape.FlatSize();
  const int in2_size = input2_shape.FlatSize();

  // Case 0: Same total size (e.g. (125,512) + (1,125,512))
  if (in1_size == out_size && in2_size == out_size) {
    if (g_npu_active_rows > 0 && output_shape.DimensionsCount() >= 2) {
      const int last = output_shape.Dims(output_shape.DimensionsCount() - 1);
      const int outer = out_size / last;
      out_size = npu_eff_rows(outer) * last;
    }
    AddElementwise(out_size, params, input1_data, input2_data, output_data);
    return;
  }

  // Case 1: Scalar broadcast on input2 (e.g. (1,8,125,125) + (), (1,125,1) + ())
  if (in2_size == 1 && in1_size == out_size) {
    const int lshift = params.left_shift;
    const int32_t s2 = fast_mul_quant_le1(
        fast_lshift_i32(params.input2_offset + input2_data[0], lshift),
        params.input2_multiplier, params.input2_shift);
    int8_t out_lut[256];
    for (int u = 0; u < 256; ++u) {
      const int32_t s1 = fast_mul_quant_le1(
          fast_lshift_i32(params.input1_offset + static_cast<int8_t>(u), lshift),
          params.input1_multiplier, params.input1_shift);
      const int32_t q =
          fast_mul_quant_le1(s1 + s2, params.output_multiplier,
                             params.output_shift) +
          params.output_offset;
      out_lut[u] = fast_clamp_i8(q, params.quantized_activation_min,
                                 params.quantized_activation_max);
    }
    if (g_npu_const_attn_row0 && output_shape.DimensionsCount() == 4) {
      const int S = output_shape.Dims(3);
      const int L = npu_eff_rows(S);
      add_fast::ApplyScalarLut(L, input1_data, output_data, out_lut);
      return;
    }
    if (g_npu_active_rows > 0 && output_shape.DimensionsCount() == 4 &&
        output_shape.Dims(2) == output_shape.Dims(3) &&
        output_shape.Dims(2) == g_npu_seq_len) {
      const int H = output_shape.Dims(0) * output_shape.Dims(1);
      const int S = output_shape.Dims(2);
      const int L = npu_eff_rows(S);
      for (int h = 0; h < H; ++h) {
        const int h_off = h * S * S;
        for (int r = 0; r < L; ++r) {
          const int off = h_off + r * S;
          add_fast::ApplyScalarLut(L, input1_data + off, output_data + off,
                                   out_lut);
        }
      }
      return;
    }
    if (g_npu_active_rows > 0 && output_shape.DimensionsCount() >= 2) {
      const int last = output_shape.Dims(output_shape.DimensionsCount() - 1);
      const int outer = out_size / last;
      out_size = npu_eff_rows(outer) * last;
    }
    add_fast::ApplyScalarLut(out_size, input1_data, output_data, out_lut);
    return;
  }

  // Case 2: Scalar broadcast on input1
  if (in1_size == 1 && in2_size == out_size) {
    if (g_npu_active_rows > 0 && output_shape.DimensionsCount() >= 2) {
      const int last = output_shape.Dims(output_shape.DimensionsCount() - 1);
      const int outer = out_size / last;
      out_size = npu_eff_rows(outer) * last;
    }
    const int lshift = params.left_shift;
    const int32_t s1 = fast_mul_quant_le1(
        fast_lshift_i32(params.input1_offset + input1_data[0], lshift),
        params.input1_multiplier, params.input1_shift);
    int8_t out_lut[256];
    for (int u = 0; u < 256; ++u) {
      const int32_t s2 = fast_mul_quant_le1(
          fast_lshift_i32(params.input2_offset + static_cast<int8_t>(u), lshift),
          params.input2_multiplier, params.input2_shift);
      const int32_t q =
          fast_mul_quant_le1(s1 + s2, params.output_multiplier,
                             params.output_shift) +
          params.output_offset;
      out_lut[u] = fast_clamp_i8(q, params.quantized_activation_min,
                                 params.quantized_activation_max);
    }
    add_fast::ApplyScalarLut(out_size, input2_data, output_data, out_lut);
    return;
  }

  const RuntimeShape ext_out = RuntimeShape::ExtendedShape(4, output_shape);
  const RuntimeShape ext_in2 = RuntimeShape::ExtendedShape(4, input2_shape);

  // Case 3: Trailing-dim broadcast (e.g. (1,8,125,125) + (1,1,1,125))
  if (in1_size == out_size && in2_size == ext_out.Dims(3) &&
      ext_in2.Dims(0) == 1 && ext_in2.Dims(1) == 1 && ext_in2.Dims(2) == 1 &&
      ext_in2.Dims(3) == ext_out.Dims(3)) {
    const int inner = ext_out.Dims(3);
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
    add_fast::ConfigHwAdd(params);
    if (g_npu_const_attn_row0) {
      const int L = npu_eff_rows(inner);
      add_fast::RunHwAddRow(L, input1_data, input2_data, output_data, params);
      return;
    }
    if (g_npu_active_rows > 0 && ext_out.Dims(2) == inner &&
        inner == g_npu_seq_len) {
      const int H = ext_out.Dims(0) * ext_out.Dims(1);
      const int L = npu_eff_rows(inner);
      for (int h = 0; h < H; ++h) {
        const int h_off = h * inner * inner;
        for (int r = 0; r < L; ++r) {
          const int off = h_off + r * inner;
          add_fast::RunHwAddRow(L, input1_data + off, input2_data,
                                output_data + off, params);
        }
      }
      return;
    }
    const int outer = npu_eff_rows(out_size / inner);
    for (int o = 0; o < outer; ++o) {
      const int8_t* row1 = input1_data + o * inner;
      int8_t* out_row = output_data + o * inner;
      add_fast::RunHwAddRow(inner, row1, input2_data, out_row, params);
    }
    return;
#else
    const int outer = npu_eff_rows(out_size / inner);
    int32_t lut1[256];
    int32_t lut2[256];
    add_fast::BuildInputLuts(params, lut1, lut2);
    const int32_t out_mult = params.output_multiplier;
    const int rshift = -params.output_shift;
    const int32_t rmask =
        (rshift == 0) ? 0 : static_cast<int32_t>((1u << rshift) - 1u);
    const int32_t rhalf = rmask >> 1;
    const int32_t out_off = params.output_offset;
    const int32_t act_min = params.quantized_activation_min;
    const int32_t act_max = params.quantized_activation_max;
    for (int o = 0; o < outer; ++o) {
      const int8_t* row1 = input1_data + o * inner;
      int8_t* out_row = output_data + o * inner;
      if (o > 0 && std::memcmp(row1, row1 - inner, inner) == 0) {
        std::memcpy(out_row, out_row - inner, inner);
        continue;
      }
      for (int c = 0; c < inner; ++c) {
        const int32_t raw_sum = lut1[static_cast<uint8_t>(row1[c])] +
                                lut2[static_cast<uint8_t>(input2_data[c])];
        const int32_t h = fast_srdhm_pos_b(raw_sum, out_mult);
        const int32_t q =
            (rshift == 0)
                ? h
                : ((h >> rshift) +
                   (((h & rmask) > (rhalf + (h < 0 ? 1 : 0))) ? 1 : 0));
        out_row[c] = fast_clamp_i8(q + out_off, act_min, act_max);
      }
    }
    return;
#endif
  }

  // Generic 4D fallback
  int32_t lut1[256];
  int32_t lut2[256];
  add_fast::BuildInputLuts(params, lut1, lut2);
  const int32_t out_mult = params.output_multiplier;
  const int rshift = -params.output_shift;
  const int32_t rmask =
      (rshift == 0) ? 0 : static_cast<int32_t>((1u << rshift) - 1u);
  const int32_t rhalf = rmask >> 1;
  const int32_t out_off = params.output_offset;
  const int32_t act_min = params.quantized_activation_min;
  const int32_t act_max = params.quantized_activation_max;

  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  NdArrayDescsForElementwiseBroadcast(input1_shape, input2_shape, &desc1,
                                      &desc2);
  for (int b = 0; b < ext_out.Dims(0); ++b) {
    for (int y = 0; y < ext_out.Dims(1); ++y) {
      for (int x = 0; x < ext_out.Dims(2); ++x) {
        for (int c = 0; c < ext_out.Dims(3); ++c) {
          const int32_t raw_sum =
              lut1[static_cast<uint8_t>(
                  input1_data[SubscriptToIndex(desc1, b, y, x, c)])] +
              lut2[static_cast<uint8_t>(
                  input2_data[SubscriptToIndex(desc2, b, y, x, c)])];
          const int32_t h = fast_srdhm_pos_b(raw_sum, out_mult);
          const int32_t q =
              (rshift == 0)
                  ? h
                  : ((h >> rshift) +
                     (((h & rmask) > (rhalf + (h < 0 ? 1 : 0))) ? 1 : 0));
          output_data[Offset(ext_out, b, y, x, c)] =
              fast_clamp_i8(q + out_off, act_min, act_max);
        }
      }
    }
  }
}

}  // namespace reference_integer_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_
