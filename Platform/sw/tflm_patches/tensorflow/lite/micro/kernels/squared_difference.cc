/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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
#include <cstring>

#include "fast_quant.h"
#include "npu_ew.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/binary_function.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {
constexpr int kInputTensor1 = 0;
constexpr int kInputTensor2 = 1;
constexpr int kOutputTensor = 0;

struct OpData {
  bool requires_broadcast;
  ArithmeticParams arithmetic_params;
};

template <typename T>
T SquaredDifference(T input1, T input2) {
  const T difference = input1 - input2;
  return difference * difference;
}

void* SquaredDifferenceInit(TfLiteContext* context, const char* buffer,
                            size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

TfLiteStatus SquaredDifferencePrepare(TfLiteContext* context,
                                      TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  OpData* data = reinterpret_cast<OpData*>(node->user_data);
  data->requires_broadcast = false;

  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  TfLiteTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kInputTensor1);
  TF_LITE_ENSURE(context, input1 != nullptr);
  TfLiteTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kInputTensor2);
  TF_LITE_ENSURE(context, input2 != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  TF_LITE_ENSURE_TYPES_EQ(context, input1->type, input2->type);
  output->type = input2->type;

  // Ensure the quantization parameters are equivalent.
  if (input1->type == kTfLiteInt8) {
    const auto& input1_quantization_params = input1->params;
    const auto& input2_quantization_params = input2->params;
    const auto& output_quantization_params = output->params;
    const int32_t integer_type_min = std::numeric_limits<int8_t>::min();
    const int32_t integer_type_max = std::numeric_limits<int8_t>::max();
    TF_LITE_ENSURE(context,
                   input1_quantization_params.zero_point >= integer_type_min);
    TF_LITE_ENSURE(context,
                   input1_quantization_params.zero_point <= integer_type_max);
    TF_LITE_ENSURE(context,
                   input2_quantization_params.zero_point >= integer_type_min);
    TF_LITE_ENSURE(context,
                   input2_quantization_params.zero_point <= integer_type_max);
    TF_LITE_ENSURE(context,
                   output_quantization_params.zero_point >= integer_type_min);
    TF_LITE_ENSURE(context,
                   output_quantization_params.zero_point <= integer_type_max);
    data->arithmetic_params.input1_offset =
        -input1_quantization_params.zero_point;
    data->arithmetic_params.input2_offset =
        -input2_quantization_params.zero_point;
    data->arithmetic_params.output_offset =
        output_quantization_params.zero_point;

    // shift to make integer for scales.
    // 7 is selected so that maximum shifted result 255^2 * (1 << (7 * 2 ))
    // does not overflow signed 32-bit integer
    data->arithmetic_params.left_shift = 7;
    const double twice_max_input_scale =
        2.0 * static_cast<double>(std::max(input1_quantization_params.scale,
                                           input2_quantization_params.scale));
    const double real_input1_multiplier =
        static_cast<double>(input1_quantization_params.scale) /
        twice_max_input_scale;
    double real_input2_multiplier =
        static_cast<double>(input2_quantization_params.scale) /
        twice_max_input_scale;
    const double real_output_multiplier =
        (twice_max_input_scale * twice_max_input_scale) /
        static_cast<double>((1 << data->arithmetic_params.left_shift * 2) *
                            output_quantization_params.scale);
    QuantizeMultiplierSmallerThanOneExp(
        real_input1_multiplier, &data->arithmetic_params.input1_multiplier,
        &data->arithmetic_params.input1_shift);
    QuantizeMultiplierSmallerThanOneExp(
        real_input2_multiplier, &data->arithmetic_params.input2_multiplier,
        &data->arithmetic_params.input2_shift);
    QuantizeMultiplierSmallerThanOneExp(
        real_output_multiplier, &data->arithmetic_params.output_multiplier,
        &data->arithmetic_params.output_shift);
    data->arithmetic_params.quantized_activation_min =
        std::numeric_limits<int8_t>::min();
    data->arithmetic_params.quantized_activation_max =
        std::numeric_limits<int8_t>::max();
  }

  data->requires_broadcast = !HaveSameShapes(input1, input2);

  micro_context->DeallocateTempTfLiteTensor(input1);
  micro_context->DeallocateTempTfLiteTensor(input2);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

inline int8_t SquaredDifference(int8_t x, int8_t y,
                                const ArithmeticParams& params) {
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
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;

  // Max of this is 255^2 * (1 << 14), so won't overflow 32 bits.
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          squared_raw_diff, params.output_multiplier, params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

template <typename T>
void EvalQuantizedSquaredDifference(TfLiteContext* context, TfLiteNode* node,
                                    const OpData* data,
                                    const TfLiteEvalTensor* input1,
                                    const TfLiteEvalTensor* input2,
                                    TfLiteEvalTensor* output) {
  const auto* op_data = static_cast<const OpData*>(node->user_data);
  const ArithmeticParams& params = op_data->arithmetic_params;
  if (sizeof(T) == 1 && data->requires_broadcast) {
    const RuntimeShape ext_out =
        RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(output));
    const RuntimeShape ext_in1 =
        RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(input1));
    const RuntimeShape ext_in2 =
        RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(input2));
    // Fast path for (1,125,512) vs (1,125,1) -> (1,125,512)
    if (ext_in1.Dims(0) == ext_out.Dims(0) &&
        ext_in1.Dims(1) == ext_out.Dims(1) &&
        ext_in1.Dims(2) == ext_out.Dims(2) &&
        ext_in1.Dims(3) == ext_out.Dims(3) &&
        ext_in2.Dims(0) == ext_out.Dims(0) &&
        ext_in2.Dims(1) == ext_out.Dims(1) &&
        ext_in2.Dims(2) == ext_out.Dims(2) && ext_in2.Dims(3) == 1) {
      const int8_t* in1 = tflite::micro::GetTensorData<int8_t>(input1);
      const int8_t* in2 = tflite::micro::GetTensorData<int8_t>(input2);
      int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
      const int C = ext_out.Dims(3);
      const int R = npu_eff_rows(ext_out.FlatSize() / C);
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
      npu_ew_cfg_off(params.input1_offset, params.input2_offset,
                     params.output_offset, params.quantized_activation_min,
                     params.quantized_activation_max);
      npu_ew_cfg_in1(params.input1_multiplier, params.input1_shift,
                     params.left_shift);
      npu_ew_cfg_in2(params.input2_multiplier, params.input2_shift);
      npu_ew_cfg_out(params.output_multiplier, params.output_shift);
      const int n4 = C >> 2;
      for (int r = 0; r < R; ++r) {
        const uint32_t b4 =
            static_cast<uint32_t>(static_cast<uint8_t>(in2[r])) * 0x01010101u;
        const int8_t* src = in1 + r * C;
        int8_t* dst = out + r * C;
        int c = 0;
        if (((reinterpret_cast<uintptr_t>(src) |
              reinterpret_cast<uintptr_t>(dst)) &
             3u) == 0) {
          const uint32_t* p1 = reinterpret_cast<const uint32_t*>(src);
          uint32_t* po = reinterpret_cast<uint32_t*>(dst);
          int j = 0;
          for (; j + 4 <= n4; j += 4) {
            po[j] = npu_ew_sqdiff4(p1[j], b4);
            po[j + 1] = npu_ew_sqdiff4(p1[j + 1], b4);
            po[j + 2] = npu_ew_sqdiff4(p1[j + 2], b4);
            po[j + 3] = npu_ew_sqdiff4(p1[j + 3], b4);
          }
          for (; j < n4; ++j) {
            po[j] = npu_ew_sqdiff4(p1[j], b4);
          }
          c = n4 << 2;
        } else {
          for (; c + 4 <= C; c += 4) {
            uint32_t a4;
            std::memcpy(&a4, src + c, 4);
            uint32_t o4 = npu_ew_sqdiff4(a4, b4);
            std::memcpy(dst + c, &o4, 4);
          }
        }
        for (; c < C; ++c) {
          uint32_t o4 = npu_ew_sqdiff4(static_cast<uint8_t>(src[c]), b4);
          dst[c] = static_cast<int8_t>(o4 & 0xFFu);
        }
      }
      return;
#else
      const int lshift = params.left_shift;
      int32_t s1[256];
      int32_t s2[256];
      for (int u = 0; u < 256; ++u) {
        const int8_t v = static_cast<int8_t>(u);
        s1[u] = fast_mul_quant_le1((params.input1_offset + v) << lshift,
                                   params.input1_multiplier,
                                   params.input1_shift);
        s2[u] = fast_mul_quant_le1((params.input2_offset + v) << lshift,
                                   params.input2_multiplier,
                                   params.input2_shift);
      }
      const int32_t out_mult = params.output_multiplier;
      const int rshift = -params.output_shift;
      const int32_t rmask =
          (rshift == 0) ? 0 : static_cast<int32_t>((1u << rshift) - 1u);
      const int32_t rhalf = rmask >> 1;
      const int32_t out_off = params.output_offset;
      const int32_t act_min = params.quantized_activation_min;
      const int32_t act_max = params.quantized_activation_max;

      int last_y = -1;
      int8_t row_lut[256];
      for (int r = 0; r < R; ++r) {
        const int y_key = static_cast<uint8_t>(in2[r]);
        if (y_key != last_y) {
          const int32_t y_scaled = s2[y_key];
          for (int u = 0; u < 256; ++u) {
            const int32_t d = s1[u] - y_scaled;
            const int32_t sq = d * d;
            const int32_t h = fast_srdhm_pos_b(sq, out_mult);
            const int32_t q =
                (rshift == 0)
                    ? h
                    : ((h >> rshift) +
                       (((h & rmask) > (rhalf + (h < 0 ? 1 : 0))) ? 1 : 0));
            row_lut[u] = fast_clamp_i8(q + out_off, act_min, act_max);
          }
          last_y = y_key;
        }
        const int8_t* src = in1 + r * C;
        int8_t* dst = out + r * C;
        int c = 0;
        for (; c + 4 <= C; c += 4) {
          dst[c] = row_lut[static_cast<uint8_t>(src[c])];
          dst[c + 1] = row_lut[static_cast<uint8_t>(src[c + 1])];
          dst[c + 2] = row_lut[static_cast<uint8_t>(src[c + 2])];
          dst[c + 3] = row_lut[static_cast<uint8_t>(src[c + 3])];
        }
        for (; c < C; ++c) {
          dst[c] = row_lut[static_cast<uint8_t>(src[c])];
        }
      }
      return;
#endif
    }
  }
  if (data->requires_broadcast) {
    reference_integer_ops::BroadcastBinaryFunction4DSlow(
        op_data->arithmetic_params, tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<T>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<T>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<T>(output),
        reference_integer_ops::CheckArithmeticParams, SquaredDifference);
  } else {
    const int flat_size = tflite::micro::GetTensorShape(input1).FlatSize();
    reference_integer_ops::ElementWise(
        flat_size, op_data->arithmetic_params,
        tflite::micro::GetTensorData<int8_t>(input1),
        tflite::micro::GetTensorData<int8_t>(input2),
        tflite::micro::GetTensorData<int8_t>(output),
        reference_integer_ops::CheckArithmeticParams, SquaredDifference);
  }
}

template <typename T>
void EvalSquaredDifference(TfLiteContext* context, TfLiteNode* node,
                           const OpData* data, const TfLiteEvalTensor* input1,
                           const TfLiteEvalTensor* input2,
                           TfLiteEvalTensor* output) {
  if (data->requires_broadcast) {
    reference_ops::BroadcastBinaryFunction4DSlow<T, T, T>(
        tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<T>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<T>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<T>(output), SquaredDifference<T>);
  } else {
    reference_ops::BinaryFunction<T, T, T>(
        tflite::micro::GetTensorShape(input1),
        tflite::micro::GetTensorData<T>(input1),
        tflite::micro::GetTensorShape(input2),
        tflite::micro::GetTensorData<T>(input2),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<T>(output), SquaredDifference<T>);
  }
}

TfLiteStatus SquaredDifferenceEval(TfLiteContext* context, TfLiteNode* node) {
  OpData* data = reinterpret_cast<OpData*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kInputTensor1);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kInputTensor2);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);

  if (output->type == kTfLiteFloat32) {
    EvalSquaredDifference<float>(context, node, data, input1, input2, output);
  } else if (output->type == kTfLiteInt32) {
    EvalSquaredDifference<int32_t>(context, node, data, input1, input2, output);
  } else if (output->type == kTfLiteInt8) {
    EvalQuantizedSquaredDifference<int8_t>(context, node, data, input1, input2,
                                           output);
  } else {
    MicroPrintf(
        "SquaredDifference only supports FLOAT32, INT32 and INT8 now, got %d.",
        output->type);
    return kTfLiteError;
  }

  return kTfLiteOk;
}
}  // namespace

TfLiteRegistration Register_SQUARED_DIFFERENCE() {
  return tflite::micro::RegisterOp(
      SquaredDifferenceInit, SquaredDifferencePrepare, SquaredDifferenceEval);
}

const ArithmeticParams* GetSqDiffArithmeticParams(const TfLiteNode* node) {
  if (node == nullptr || node->user_data == nullptr) return nullptr;
  const auto* op_data = static_cast<const OpData*>(node->user_data);
  return &op_data->arithmetic_params;
}

}  // namespace tflite
