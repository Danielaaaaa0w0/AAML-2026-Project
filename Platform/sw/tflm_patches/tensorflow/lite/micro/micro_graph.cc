/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/micro/micro_graph.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#include "fast_quant.h"
#include "fixedpoint/fixedpoint.h"
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "npu_ew.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/flatbuffer_utils.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {

const ArithmeticParams* GetSqDiffArithmeticParams(const TfLiteNode* node);
int8_t EvalRsqrtInt8Fast(const TfLiteNode* node, int8_t v);
int32_t GetRsqrtInputOffset(const TfLiteNode* node);
bool GetBatchMatMulQuantParams(const TfLiteNode* node, int32_t* lhs_zp,
                               int32_t* rhs_zp, int32_t* out_zp,
                               int32_t* out_mult, int* out_shift,
                               int32_t* act_min, int32_t* act_max);

namespace {

const char* OpNameFromRegistration(const TfLiteRegistration* registration) {
  if (registration->builtin_code == BuiltinOperator_CUSTOM) {
    return registration->custom_name;
  } else {
    return EnumNameBuiltinOperator(BuiltinOperator(registration->builtin_code));
  }
}

// Runtime mathematically-equivalent graph optimization table for subgraph 0.
// Built once in PrepareSubgraphs() by inspecting quantization parameters,
// Softmax diff_min, and tensor liveness; guarantees bit-identical outputs for
// ANY arbitrary input.
constexpr size_t kMaxOptOps = 512;
constexpr size_t kMaxOptTensors = 640;

enum OptOpMode : uint8_t {
  kOptNormal = 0,
  kOptSkip = 1,
  kOptConstFill = 2,
  kOptRow0Only = 3,
  kOptConstAttnFill = 4,
  kOptConstAttnRow0 = 5,
  kOptConstAttnBmm = 6,
  kOptBroadcastRow0 = 7,
  kOptFusedAttnSm = 8,
  kOptFusedLN = 9,
  kOptFusedLNRow0 = 10,
  kOptDmaAdd = 11,
  kOptDmaAddRow0 = 12,
  kOptDmaAddBcast0 = 13,
  kOptDmaAddBcast1 = 14,
  kOptDirectConstAttnV = 15,
  kOptDmaTrans4D = 16,
  kOptDmaGather = 17,
};

bool g_opt_ready = false;
bool g_arena_verified = false;
size_t g_opt_num_ops = 0;
int g_opt_seq_len = 0;
uint8_t g_opt_mode[kMaxOptOps];
int8_t g_opt_const_val[kMaxOptOps];
int16_t g_opt_aux_op[kMaxOptOps];
int16_t g_opt_aux_t0[kMaxOptOps];
int16_t g_opt_aux_t1[kMaxOptOps];
int16_t g_opt_aux_t2[kMaxOptOps];
int16_t g_opt_tr_d1[kMaxOptOps];
int16_t g_opt_tr_d2[kMaxOptOps];
int16_t g_opt_tr_d3[kMaxOptOps];
int16_t g_opt_skip_op0[kMaxOptOps];
int16_t g_opt_skip_op1[kMaxOptOps];
int16_t g_opt_skip_op2[kMaxOptOps];
int16_t g_opt_skip_op3[kMaxOptOps];
int16_t g_opt_bmm_v_tr_op[kMaxOptOps];
int16_t g_opt_bmm_v_rs_op[kMaxOptOps];
int8_t g_opt_aux_c[kMaxOptOps];
bool g_tensor_is_const_val[kMaxOptTensors];
int8_t g_tensor_const_val[kMaxOptTensors];
bool g_tensor_is_ro[kMaxOptTensors];

// Precomputed exact lookup tables built once in PrepareSubgraphs() so fused
// LayerNorm / Softmax ops avoid soft-float MEAN, RSQRT, and reciprocal calls.
constexpr int kMaxPrecompLN = 24;
struct LnPrecomp {
  int32_t m0_thr[256];      // m0_thr[1+k] = min sum_x for mean_v >= -127 + k
  int32_t m2_thr[256];      // m2_thr[1+k] = min sum_sq for var_v >= -127 + k
  int8_t var_to_inv_std[256];
  bool var_valid[256];      // matches RsqrtEval domain check (ve >= input_offset)
};
LnPrecomp g_ln_precomp[kMaxPrecompLN];
int g_ln_precomp_cnt = 0;

constexpr int kMaxPrecompSm = 12;
struct SmPrecomp {
  int8_t mul_lut[256];
  int8_t lo_for_val[256];
  int8_t val_for_cnt[256];
  int max_cnt;
  bool mono_inc;
};
SmPrecomp g_sm_precomp[kMaxPrecompSm];
int g_sm_precomp_cnt = 0;

inline int8_t EvalMeanFloatExact(int32_t sum, int C, bool simple, float inv_C,
                                 float scale, float bias, int32_t out_zp) {
  if (simple) {
    return static_cast<int8_t>(sum / C);
  }
  float fm = static_cast<float>(sum) * inv_C;
  float res = TfLiteRound(fm * scale + bias) + out_zp;
  if (res > 127.0f) res = 127.0f;
  if (res < -128.0f) res = -128.0f;
  return static_cast<int8_t>(res);
}

void BuildMeanExactThr(int32_t thr[256], const OpDataReduce* md, int C) {
  const bool simple =
      (md->input_zp == md->output_zp && md->input_scale == md->output_scale);
  const float scale = simple ? 1.0f : (md->input_scale / md->output_scale);
  const float bias = simple ? 0.0f : (-md->input_zp * scale);
  const float inv_C = 1.0f / static_cast<float>(C);
  const int32_t s_min = -128 * C;
  const int32_t s_max_plus1 = 127 * C + 1;
  thr[0] = -2147483647 - 1;
  int32_t prev = s_min;
  for (int k = 0; k < 255; ++k) {
    const int target = -127 + k;
    int32_t lo = prev;
    int32_t hi = s_max_plus1;
    while (lo < hi) {
      const int32_t mid = lo + ((hi - lo) >> 1);
      if (static_cast<int>(EvalMeanFloatExact(mid, C, simple, inv_C, scale,
                                              bias, md->output_zp)) >= target) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    thr[1 + k] = lo;
    prev = lo;
  }
}

static inline int8_t EvalMeanFromThr(const int32_t thr[256], int32_t s) {
  int idx = 0;
  if (s >= thr[idx + 128]) idx += 128;
  if (s >= thr[idx + 64]) idx += 64;
  if (s >= thr[idx + 32]) idx += 32;
  if (s >= thr[idx + 16]) idx += 16;
  if (s >= thr[idx + 8]) idx += 8;
  if (s >= thr[idx + 4]) idx += 4;
  if (s >= thr[idx + 2]) idx += 2;
  if (s >= thr[idx + 1]) idx += 1;
  return static_cast<int8_t>(idx - 128);
}

// Conservative interior-aware address-range coherence tracker for NPU DMA <->
// NPU DMA tensors. Handles 16-byte aligned TFLM buffers cleanly by tracking
// the 32B-aligned interior [nodc_start, nodc_end) absent from D-cache, so
// reused buffers flush at most 2 boundary lines instead of 8,000 lines.
struct DmaCleanRange {
  uintptr_t start;
  uintptr_t end;        // exclusive (clean in DDR)
  uintptr_t nodc_start; // 32B-aligned interior guaranteed absent from D-cache
  uintptr_t nodc_end;   // 32B-aligned exclusive
};
constexpr int kMaxDmaRanges = 32;
DmaCleanRange g_dma_ranges[kMaxDmaRanges];
int g_dma_range_cnt = 0;

void DmaTrackReset() { g_dma_range_cnt = 0; }

bool DmaTrackIsCleanInDdr(const void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return true;
  const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t e = s + bytes;
  for (int i = 0; i < g_dma_range_cnt; ++i) {
    if (s >= g_dma_ranges[i].start && e <= g_dma_ranges[i].end) {
      return true;
    }
  }
  return false;
}

bool DmaTrackIsInteriorAbsentFromDcache(const void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return true;
  const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t e = s + bytes;
  const uintptr_t ns = (s + 31u) & ~uintptr_t(31u);
  const uintptr_t ne = e & ~uintptr_t(31u);
  if (ns >= ne) return false;
  for (int i = 0; i < g_dma_range_cnt; ++i) {
    if (g_dma_ranges[i].nodc_start < g_dma_ranges[i].nodc_end &&
        ns >= g_dma_ranges[i].nodc_start && ne <= g_dma_ranges[i].nodc_end) {
      return true;
    }
  }
  return false;
}

// Prepare an output buffer for NPU DMA write: if its 32B-aligned interior is
// already absent from D-cache, flush only the <=2 unaligned boundary lines.
// Returns true if the buffer is now ready (caller can skip full flush).
bool DmaTrackPrepareDmaOut(void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return true;
  const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t e = s + bytes;
  if (DmaTrackIsInteriorAbsentFromDcache(ptr, bytes)) {
    if ((s & 31u) != 0u) {
      npu_dcache_flush_line(ptr);
    }
    if ((e & 31u) != 0u) {
      npu_dcache_flush_line(reinterpret_cast<void*>(e - 1u));
    }
    return true;
  }
  return false;
}

// Align outward to 32-byte cache lines when checking overlap with CPU accesses.
void DmaTrackOnCpuRead(const void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return;
  const uintptr_t s = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(31u);
  const uintptr_t e =
      (reinterpret_cast<uintptr_t>(ptr) + bytes + 31u) & ~uintptr_t(31u);
  for (int i = 0; i < g_dma_range_cnt; ++i) {
    if (s < g_dma_ranges[i].end && e > g_dma_ranges[i].start) {
      g_dma_ranges[i].nodc_start = 0;
      g_dma_ranges[i].nodc_end = 0;
    }
  }
}

void DmaTrackOnCpuWrite(const void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return;
  const uintptr_t s = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(31u);
  const uintptr_t e =
      (reinterpret_cast<uintptr_t>(ptr) + bytes + 31u) & ~uintptr_t(31u);
  int dst = 0;
  for (int i = 0; i < g_dma_range_cnt; ++i) {
    if (!(s < g_dma_ranges[i].end && e > g_dma_ranges[i].start)) {
      g_dma_ranges[dst++] = g_dma_ranges[i];
    }
  }
  g_dma_range_cnt = dst;
}

void DmaTrackOnDmaWrite(const void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return;
  const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t e = s + bytes;
  int dst = 0;
  for (int i = 0; i < g_dma_range_cnt; ++i) {
    if (!(s < g_dma_ranges[i].end && e > g_dma_ranges[i].start)) {
      g_dma_ranges[dst++] = g_dma_ranges[i];
    }
  }
  g_dma_range_cnt = dst;
  uintptr_t ns = (s + 31u) & ~uintptr_t(31u);
  uintptr_t ne = e & ~uintptr_t(31u);
  if (ns > ne) {
    ns = 0;
    ne = 0;
  }
  if (g_dma_range_cnt < kMaxDmaRanges) {
    g_dma_ranges[g_dma_range_cnt++] = {s, e, ns, ne};
  } else {
    g_dma_ranges[0] = {s, e, ns, ne};
  }
}

void DmaTrackRecordClean(const void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return;
  if (DmaTrackIsCleanInDdr(ptr, bytes)) return;
  const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t e = s + bytes;
  if (g_dma_range_cnt < kMaxDmaRanges) {
    g_dma_ranges[g_dma_range_cnt++] = {s, e, 0, 0};
  }
}

bool TensorIsConstant(const Model* model, const Tensor* tensor) {
  if (model == nullptr || tensor == nullptr) return false;
  const auto* buffers = model->buffers();
  if (buffers == nullptr) return false;
  const uint32_t buf_idx = tensor->buffer();
  if (buf_idx >= buffers->size()) return false;
  const auto* buf = buffers->Get(buf_idx);
  return buf != nullptr && buf->data() != nullptr && buf->data()->size() > 0;
}

bool GetConstInt8Scalar(const Model* model, const Tensor* tensor, int8_t* out) {
  if (!TensorIsConstant(model, tensor) || tensor->type() != TensorType_INT8) {
    return false;
  }
  const auto* d = model->buffers()->Get(tensor->buffer())->data();
  if (d->size() != 1) return false;
  *out = static_cast<int8_t>(d->data()[0]);
  return true;
}

bool GetTensorQuant(const Tensor* t, float* scale, int32_t* zp) {
  if (t == nullptr || t->quantization() == nullptr ||
      t->quantization()->scale() == nullptr ||
      t->quantization()->zero_point() == nullptr ||
      t->quantization()->scale()->size() < 1 ||
      t->quantization()->zero_point()->size() < 1) {
    return false;
  }
  *scale = t->quantization()->scale()->Get(0);
  *zp = static_cast<int32_t>(t->quantization()->zero_point()->Get(0));
  return true;
}

bool TensorMatchesRowM(const Tensor* tensor, int target_M) {
  if (tensor == nullptr || tensor->shape() == nullptr) return false;
  const auto* sh = tensor->shape();
  const int rank = static_cast<int>(sh->size());
  if (rank == 2 && sh->Get(0) == target_M) return true;
  if (rank == 3 && sh->Get(0) == 1 && sh->Get(1) == target_M) return true;
  return false;
}

int8_t EvalAddInt8(const OpDataAdd* ad, int8_t x, int8_t y) {
  const int32_t s1 = fast_mul_quant_le1(
      fast_lshift_i32(ad->input1_offset + static_cast<int32_t>(x),
                      ad->left_shift),
      ad->input1_multiplier, ad->input1_shift);
  const int32_t s2 = fast_mul_quant_le1(
      fast_lshift_i32(ad->input2_offset + static_cast<int32_t>(y),
                      ad->left_shift),
      ad->input2_multiplier, ad->input2_shift);
  const int32_t q =
      fast_mul_quant_le1(s1 + s2, ad->output_multiplier, ad->output_shift) +
      ad->output_offset;
  return fast_clamp_i8(q, ad->output_activation_min, ad->output_activation_max);
}

int8_t EvalSubInt8(const OpDataSub* sd, int8_t x, int8_t y) {
  const int32_t s1 = fast_mul_quant_le1(
      fast_lshift_i32(sd->input1_offset + static_cast<int32_t>(x),
                      sd->left_shift),
      sd->input1_multiplier, sd->input1_shift);
  const int32_t s2 = fast_mul_quant_le1(
      fast_lshift_i32(sd->input2_offset + static_cast<int32_t>(y),
                      sd->left_shift),
      sd->input2_multiplier, sd->input2_shift);
  const int32_t q =
      fast_mul_quant_le1(s1 - s2, sd->output_multiplier, sd->output_shift) +
      sd->output_offset;
  return fast_clamp_i8(q, sd->output_activation_min, sd->output_activation_max);
}

int8_t EvalMulInt8(const OpDataMul* md, int8_t x, int8_t y) {
  const int32_t prod = (-md->input1_zero_point + static_cast<int32_t>(x)) *
                       (-md->input2_zero_point + static_cast<int32_t>(y));
  const int32_t q =
      md->output_zero_point +
      fast_mul_quant(prod, md->output_multiplier, md->output_shift);
  return fast_clamp_i8(q, md->output_activation_min, md->output_activation_max);
}

bool IsAddWithConstIdentity(const OpDataAdd* ad, int8_t const_in2) {
  for (int u = 0; u < 256; ++u) {
    const int8_t x = static_cast<int8_t>(u);
    if (EvalAddInt8(ad, x, const_in2) != x) return false;
  }
  return true;
}

bool IsRow0CompatibleOp(int32_t code, const SubGraph* subgraph,
                        const Model* model, const TfLiteNode* node,
                        int target_M) {
  if (node->outputs == nullptr || node->outputs->size != 1) return false;
  const int out_t = node->outputs->data[0];
  if (out_t < 0) return false;
  const Tensor* out_tensor = subgraph->tensors()->Get(out_t);
  if (out_tensor->type() != TensorType_INT8) return false;
  if (!TensorMatchesRowM(out_tensor, target_M)) return false;

  switch (code) {
    case BuiltinOperator_FULLY_CONNECTED:
    case BuiltinOperator_ADD:
    case BuiltinOperator_SUB:
    case BuiltinOperator_MUL:
    case BuiltinOperator_SQUARED_DIFFERENCE:
    case BuiltinOperator_RSQRT:
      break;
    case BuiltinOperator_MEAN: {
      if (node->inputs == nullptr || node->inputs->size < 2) return false;
      const int in0 = node->inputs->data[0];
      const int ax_t = node->inputs->data[1];
      if (in0 < 0 || ax_t < 0) return false;
      const Tensor* in0_tensor = subgraph->tensors()->Get(in0);
      const Tensor* ax_tensor = subgraph->tensors()->Get(ax_t);
      if (!TensorIsConstant(model, ax_tensor)) return false;
      const auto* ax_buf = model->buffers()->Get(ax_tensor->buffer())->data();
      if (ax_buf->size() != sizeof(int32_t)) return false;
      int32_t ax_val = 0;
      std::memcpy(&ax_val, ax_buf->data(), sizeof(int32_t));
      const int in0_rank = static_cast<int>(in0_tensor->shape()->size());
      if (ax_val < 0) ax_val += in0_rank;
      if (ax_val != in0_rank - 1) return false;
      break;
    }
    default:
      return false;
  }

  if (node->inputs == nullptr) return false;
  for (int k = 0; k < node->inputs->size; ++k) {
    const int in_t = node->inputs->data[k];
    if (in_t < 0) continue;
    const Tensor* t = subgraph->tensors()->Get(in_t);
    if (TensorIsConstant(model, t)) continue;
    if (!TensorMatchesRowM(t, target_M)) return false;
  }
  return true;
}

bool IsMeanLastAxis(const Model* model, const SubGraph* subgraph,
                    const TfLiteNode& node) {
  if (node.inputs == nullptr || node.inputs->size < 2) return false;
  const int in0 = node.inputs->data[0];
  const int ax_t = node.inputs->data[1];
  if (in0 < 0 || ax_t < 0) return false;
  const Tensor* in0_tensor = subgraph->tensors()->Get(in0);
  const Tensor* ax_tensor = subgraph->tensors()->Get(ax_t);
  if (in0_tensor->shape() == nullptr || !TensorIsConstant(model, ax_tensor)) {
    return false;
  }
  const auto* ax_buf = model->buffers()->Get(ax_tensor->buffer())->data();
  if (ax_buf->size() != sizeof(int32_t)) return false;
  int32_t ax_val = 0;
  std::memcpy(&ax_val, ax_buf->data(), sizeof(int32_t));
  const int in0_rank = static_cast<int>(in0_tensor->shape()->size());
  if (ax_val < 0) ax_val += in0_rank;
  return ax_val == in0_rank - 1;
}

// Verify tensor is constant or broadcasts identically across heads & query rows
// for a 4D [1, H, S, S] attention score tensor.
bool IsConstOrRowBroadcastTensor(const SubGraph* subgraph, int tid) {
  if (tid < 0) return false;
  if (g_tensor_is_const_val[tid]) return true;
  const Tensor* t = subgraph->tensors()->Get(tid);
  if (t == nullptr || t->shape() == nullptr) return true;
  const auto* sh = t->shape();
  const int rank = static_cast<int>(sh->size());
  if (rank <= 1) return true;
  if (rank == 2) return sh->Get(0) == 1;
  if (rank == 3) return sh->Get(0) == 1 && sh->Get(1) == 1;
  if (rank == 4) return sh->Get(0) == 1 && sh->Get(1) == 1 && sh->Get(2) == 1;
  return false;
}

bool IsConst1DInt8OfSize(const Model* model, const SubGraph* subgraph, int tid,
                         int expected_len) {
  if (tid < 0) return false;
  const Tensor* t = subgraph->tensors()->Get(tid);
  if (!TensorIsConstant(model, t) || t->type() != TensorType_INT8 ||
      t->shape() == nullptr || t->shape()->size() < 1) {
    return false;
  }
  int flat = 1;
  for (size_t d = 0; d < t->shape()->size(); ++d) flat *= t->shape()->Get(d);
  const int last = t->shape()->Get(t->shape()->size() - 1);
  return flat == expected_len && last == expected_len;
}

bool IsTransposePerm0213(const Model* model, const SubGraph* subgraph,
                         const TfLiteNode& node) {
  if (node.inputs == nullptr || node.inputs->size != 2) return false;
  const int perm_t = node.inputs->data[1];
  if (perm_t < 0) return false;
  const Tensor* pt = subgraph->tensors()->Get(perm_t);
  if (!TensorIsConstant(model, pt)) return false;
  const auto* pbuf = model->buffers()->Get(pt->buffer())->data();
  if (pbuf->size() != 16) return false;
  int32_t pv[4];
  std::memcpy(pv, pbuf->data(), 16);
  return pv[0] == 0 && pv[1] == 2 && pv[2] == 1 && pv[3] == 3;
}

// Single-pass bit-exact fused MUL(scalar) + Identity ADDs + Softmax(diff_min==0)
// Uses precomputed LUTs + 4B word-loaded single-branch fast filter (raw_sec).
void RunFusedAttnMulSoftmax(const SubgraphAllocations& alloc, size_t sm_op,
                            size_t mul_op, int sm_id) {
  const TfLiteNode& nm = alloc.node_and_registrations[mul_op].node;
  const TfLiteNode& nsm = alloc.node_and_registrations[sm_op].node;
  const SmPrecomp& sp = g_sm_precomp[sm_id];

  const TfLiteEvalTensor* in_t = &alloc.tensors[nm.inputs->data[0]];
  TfLiteEvalTensor* out_t = &alloc.tensors[nsm.outputs->data[0]];
  const int8_t* in_data = in_t->data.int8;
  int8_t* out_data = out_t->data.int8;

  const int dims = in_t->dims->size;
  const int depth = in_t->dims->data[dims - 1];
  int outer = 1;
  for (int d = 0; d < dims - 1; ++d) outer *= in_t->dims->data[d];
  const size_t total_bytes =
      static_cast<size_t>(outer) * static_cast<size_t>(depth);
  DmaTrackOnCpuRead(in_data, total_bytes);
  DmaTrackOnCpuWrite(out_data, total_bytes);

  const int max_cnt = sp.max_cnt;
  const int8_t* mul_lut = sp.mul_lut;
  const int8_t* val_for_cnt = sp.val_for_cnt;
  const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_data);
  const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_data);
  const bool rev_rows =
      (out_addr > in_addr) && (out_addr < in_addr + total_bytes);

  if (sp.mono_inc) {
    const int8_t* lo_for_val = sp.lo_for_val;
    const int8_t v_hi1 = val_for_cnt[1];
    for (int ri = 0; ri < outer; ++ri) {
      const int r = rev_rows ? (outer - 1 - ri) : ri;
      const int8_t* srow = in_data + r * depth;
      int8_t* drow = out_data + r * depth;
      int raw_max = srow[0];
      int raw_sec = -129;
      int max_idx = 0;
      int c = 1;
      // Align pointer to 4-byte boundary before word-scanning
      while (c < depth &&
             (reinterpret_cast<uintptr_t>(srow + c) & 3u) != 0u) {
        const int v = srow[c];
        if (__builtin_expect(v > raw_sec, 0)) {
          if (v > raw_max) {
            raw_sec = raw_max;
            raw_max = v;
            max_idx = c;
          } else {
            raw_sec = v;
          }
        }
        ++c;
      }
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(srow + c);
      const int c_w_end = depth - 3;
      while (c < c_w_end) {
        const uint32_t w = *wp++;
        const int b0 = static_cast<int8_t>(w);
        const int b1 = static_cast<int8_t>(w >> 8);
        const int b2 = static_cast<int8_t>(w >> 16);
        const int b3 = static_cast<int8_t>(w >> 24);
        if (__builtin_expect(b0 > raw_sec, 0)) {
          if (b0 > raw_max) { raw_sec = raw_max; raw_max = b0; max_idx = c; }
          else { raw_sec = b0; }
        }
        if (__builtin_expect(b1 > raw_sec, 0)) {
          if (b1 > raw_max) { raw_sec = raw_max; raw_max = b1; max_idx = c + 1; }
          else { raw_sec = b1; }
        }
        if (__builtin_expect(b2 > raw_sec, 0)) {
          if (b2 > raw_max) { raw_sec = raw_max; raw_max = b2; max_idx = c + 2; }
          else { raw_sec = b2; }
        }
        if (__builtin_expect(b3 > raw_sec, 0)) {
          if (b3 > raw_max) { raw_sec = raw_max; raw_max = b3; max_idx = c + 3; }
          else { raw_sec = b3; }
        }
        c += 4;
      }
      for (; c < depth; ++c) {
        const int v = srow[c];
        if (__builtin_expect(v > raw_sec, 0)) {
          if (v > raw_max) {
            raw_sec = raw_max;
            raw_max = v;
            max_idx = c;
          } else {
            raw_sec = v;
          }
        }
      }
      const int8_t max_v =
          mul_lut[static_cast<uint8_t>(static_cast<int8_t>(raw_max))];
      const int raw_lo = lo_for_val[static_cast<uint8_t>(max_v)];
      if (__builtin_expect(raw_sec < raw_lo, 1)) {
        fast_memset(drow, static_cast<uint8_t>(-128),
                    static_cast<size_t>(depth));
        drow[max_idx] = v_hi1;
      } else {
        int cnt = 0;
        for (int j = 0; j < depth; ++j) {
          if (srow[j] >= raw_lo) ++cnt;
        }
        const int8_t v_hi = (cnt <= max_cnt) ? val_for_cnt[cnt] : -128;
        // Overlap-safe for all pointer offsets: iterate backward when out > in.
        if (rev_rows) {
          for (int j = depth - 1; j >= 0; --j) {
            drow[j] = (srow[j] >= raw_lo) ? v_hi : -128;
          }
        } else {
          for (int j = 0; j < depth; ++j) {
            drow[j] = (srow[j] >= raw_lo) ? v_hi : -128;
          }
        }
      }
    }
    return;
  }

  for (int ri = 0; ri < outer; ++ri) {
    const int r = rev_rows ? (outer - 1 - ri) : ri;
    const int8_t* srow = in_data + r * depth;
    int8_t* drow = out_data + r * depth;
    int8_t max_v = mul_lut[static_cast<uint8_t>(srow[0])];
    int cnt = 1;
    for (int c = 1; c < depth; ++c) {
      const int8_t v = mul_lut[static_cast<uint8_t>(srow[c])];
      if (v > max_v) {
        max_v = v;
        cnt = 1;
      } else if (v == max_v) {
        ++cnt;
      }
    }
    const int8_t v_hi = (cnt <= max_cnt) ? val_for_cnt[cnt] : -128;
    if (rev_rows) {
      for (int c = depth - 1; c >= 0; --c) {
        drow[c] = (mul_lut[static_cast<uint8_t>(srow[c])] == max_v) ? v_hi : -128;
      }
    } else {
      for (int c = 0; c < depth; ++c) {
        drow[c] = (mul_lut[static_cast<uint8_t>(srow[c])] == max_v) ? v_hi : -128;
      }
    }
  }
}

// Direct contiguous V[S, 512] -> W_O_in[512] collapse for constant-attention
// layers (bypasses RESHAPE, 64KB TRANSPOSE, byte-wise BMM, TRANSPOSE, RESHAPE).
// Uses v5 wire-speed EW_COL_SUM hardware engine to keep V strictly in DDR.
void RunDirectConstAttnV(const SubgraphAllocations& alloc, size_t bmm_op,
                         int v_in_t, int v_out_t, int seq_S) {
  const TfLiteNode& nbmm = alloc.node_and_registrations[bmm_op].node;
  const TfLiteEvalTensor* lhs_t = &alloc.tensors[nbmm.inputs->data[0]];
  const TfLiteEvalTensor* vin_t = &alloc.tensors[v_in_t];
  TfLiteEvalTensor* vout_t = &alloc.tensors[v_out_t];

  const int8_t* lhs_data = lhs_t->data.int8;
  const int8_t* v_data = vin_t->data.int8;
  int8_t* dst = vout_t->data.int8;
  const int C = 512;
  const int S = seq_S;

  DmaTrackOnCpuRead(lhs_data, static_cast<size_t>(S));
  DmaTrackOnCpuWrite(dst, static_cast<size_t>(C));

  int32_t lhs_zp = 0, rhs_zp = 0, out_zp = 0, out_mult = 0;
  int out_shift = 0;
  int32_t act_min = -128, act_max = 127;
  GetBatchMatMulQuantParams(&nbmm, &lhs_zp, &rhs_zp, &out_zp, &out_mult,
                            &out_shift, &act_min, &act_max);
  const int32_t lhs_off = -lhs_zp;
  const int32_t rhs_off = -rhs_zp;

  const int8_t w0_raw = lhs_data[0];
  bool uniform_w = true;
  for (int r = 1; r < S; ++r) {
    if (lhs_data[r] != w0_raw) {
      uniform_w = false;
      break;
    }
  }

  if (uniform_w) {
    const int32_t aw = static_cast<int32_t>(w0_raw) + lhs_off;
    const int32_t k_rhs_off = S * rhs_off;
    if (aw == 0) {
      const int8_t z = fast_clamp_i8(
          fast_mul_quant(0, out_mult, out_shift) + out_zp, act_min, act_max);
      fast_memset(dst, static_cast<uint8_t>(z), static_cast<size_t>(C));
      return;
    }
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
    if (S >= 1 && S <= 255 && (reinterpret_cast<uintptr_t>(v_data) & 3u) == 0u) {
      const size_t v_bytes =
          static_cast<size_t>(S) * static_cast<size_t>(C);
      if (!g_tensor_is_ro[v_in_t] && !DmaTrackIsCleanInDdr(v_data, v_bytes)) {
        npu_dcache_clean_range(v_data, v_bytes);
        DmaTrackRecordClean(v_data, v_bytes);
      }
      npu_ew_col_sum(v_data, S, C >> 2);
      for (int p = 0; p < (C >> 1); ++p) {
        const uint32_t pair = npu_ew_csum_rd(p);
        const int32_t s0 = static_cast<int16_t>(pair & 0xFFFFu);
        const int32_t s1 = static_cast<int16_t>(pair >> 16);
        const int32_t q0 =
            fast_mul_quant(aw * (s0 + k_rhs_off), out_mult, out_shift) + out_zp;
        const int32_t q1 =
            fast_mul_quant(aw * (s1 + k_rhs_off), out_mult, out_shift) + out_zp;
        dst[2 * p] = fast_clamp_i8(q0, act_min, act_max);
        dst[2 * p + 1] = fast_clamp_i8(q1, act_min, act_max);
      }
      return;
    }
#endif
    DmaTrackOnCpuRead(v_data, static_cast<size_t>(S) * static_cast<size_t>(C));
    int32_t acc[512];
    std::memset(acc, 0, sizeof(acc));
    if ((reinterpret_cast<uintptr_t>(v_data) & 3u) == 0u) {
      const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_data);
      const int cw = C >> 2;
      for (int r = 0; r < S; ++r) {
        const uint32_t* vr = vp + r * cw;
        int32_t* ap = acc;
        for (int j = 0; j < cw; j += 4) {
          const uint32_t w0 = vr[j];
          const uint32_t w1 = vr[j + 1];
          const uint32_t w2 = vr[j + 2];
          const uint32_t w3 = vr[j + 3];
          ap[0] += static_cast<int8_t>(w0);
          ap[1] += static_cast<int8_t>(w0 >> 8);
          ap[2] += static_cast<int8_t>(w0 >> 16);
          ap[3] += static_cast<int8_t>(w0 >> 24);
          ap[4] += static_cast<int8_t>(w1);
          ap[5] += static_cast<int8_t>(w1 >> 8);
          ap[6] += static_cast<int8_t>(w1 >> 16);
          ap[7] += static_cast<int8_t>(w1 >> 24);
          ap[8] += static_cast<int8_t>(w2);
          ap[9] += static_cast<int8_t>(w2 >> 8);
          ap[10] += static_cast<int8_t>(w2 >> 16);
          ap[11] += static_cast<int8_t>(w2 >> 24);
          ap[12] += static_cast<int8_t>(w3);
          ap[13] += static_cast<int8_t>(w3 >> 8);
          ap[14] += static_cast<int8_t>(w3 >> 16);
          ap[15] += static_cast<int8_t>(w3 >> 24);
          ap += 16;
        }
      }
    } else {
      for (int r = 0; r < S; ++r) {
        const int8_t* vr = v_data + r * C;
        for (int c = 0; c < C; ++c) acc[c] += vr[c];
      }
    }
    for (int c = 0; c < C; ++c) {
      const int32_t tot = aw * (acc[c] + k_rhs_off);
      const int32_t q = fast_mul_quant(tot, out_mult, out_shift) + out_zp;
      dst[c] = fast_clamp_i8(q, act_min, act_max);
    }
  } else {
    DmaTrackOnCpuRead(v_data, static_cast<size_t>(S) * static_cast<size_t>(C));
    int32_t acc[512];
    std::memset(acc, 0, sizeof(acc));
    for (int r = 0; r < S; ++r) {
      const int32_t aw = static_cast<int32_t>(lhs_data[r]) + lhs_off;
      if (aw == 0) continue;
      const int8_t* vr = v_data + r * C;
      for (int c = 0; c < C; ++c) {
        acc[c] += aw * (static_cast<int32_t>(vr[c]) + rhs_off);
      }
    }
    for (int c = 0; c < C; ++c) {
      const int32_t q = fast_mul_quant(acc[c], out_mult, out_shift) + out_zp;
      dst[c] = fast_clamp_i8(q, act_min, act_max);
    }
  }
}

// Hardware DMA 4D Transpose perm(0,2,1,3): [1, D1, D2, D3] -> [1, D2, D1, D3]
// Keeps Q/K/V and AttnOut strictly in DDR without CPU D-cache pollution.
// Uses 4-bank VBUF ping-pong with EW_DMA_ST_ASYNC to overlap reads & writes.
// If TFLM's greedy arena planner aliased src and dst after skipping RESHAPE,
// transparently uses the skipped RESHAPE's disjoint intermediate buffer `mid_t`.
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
void RunDmaTrans4DCore(const int8_t* src, int8_t* dst, int D1, int D2, int D3) {
  const int w3 = D3 >> 2;
  const size_t src_row_stride =
      static_cast<size_t>(D2) * static_cast<size_t>(D3);
  const size_t dst_blk_stride =
      static_cast<size_t>(D1) * static_cast<size_t>(D3);
  int bi = 0;
  for (int d2 = 0; d2 < D2; ++d2) {
    const int8_t* sp =
        src + static_cast<size_t>(d2) * static_cast<size_t>(D3);
    int8_t* dp = dst + static_cast<size_t>(d2) * dst_blk_stride;
    for (int d1 = 0; d1 < D1; ++d1) {
      const int bid = bi & 3;
      npu_ew_dma_ld(bid, sp, w3);
      npu_ew_dma_st_async(bid, dp, w3);
      sp += src_row_stride;
      dp += D3;
      ++bi;
    }
  }
  npu_ew_wait_wb();
}

void RunDmaCopyDdr(const int8_t* src, int8_t* dst, size_t total_bytes) {
  size_t off = 0;
  int bi = 0;
  while (off < total_bytes) {
    size_t chunk = total_bytes - off;
    if (chunk > 512) chunk = 512;
    const int w = static_cast<int>(chunk >> 2);
    const int bid = bi & 3;
    npu_ew_dma_ld(bid, src + off, w);
    npu_ew_dma_st_async(bid, dst + off, w);
    off += chunk;
    ++bi;
  }
  npu_ew_wait_wb();
}
#endif

// Hardware DMA GATHER (axis=0, batch_dims=0) for INT8 embedding table lookup.
// Streams rows directly from DDR -> DDR via 2-bank VBUF ping-pong without
// polluting CPU D-cache and leaves output clean in DDR for downstream ADD.
bool RunDmaGather(const SubgraphAllocations& alloc, size_t op_idx) {
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
  const TfLiteNode& node = alloc.node_and_registrations[op_idx].node;
  const int params_idx = node.inputs->data[0];
  const int indices_idx = node.inputs->data[1];
  const int out_idx = node.outputs->data[0];
  const TfLiteEvalTensor* pt = &alloc.tensors[params_idx];
  const TfLiteEvalTensor* it = &alloc.tensors[indices_idx];
  TfLiteEvalTensor* ot = &alloc.tensors[out_idx];

  const int V = pt->dims->data[0];
  const int C = pt->dims->data[1];
  int R = 1;
  for (int d = 0; d < it->dims->size; ++d) R *= it->dims->data[d];
  const int32_t* indices = it->data.i32;
  const int8_t* params = pt->data.int8;
  int8_t* out = ot->data.int8;

  if ((C & 3) != 0 || C <= 0 || C > 512 ||
      (reinterpret_cast<uintptr_t>(out) & 3u) != 0u) {
    return false;
  }
  for (int r = 0; r < R; ++r) {
    if (indices[r] < 0 || indices[r] >= V) return false;
  }

  const size_t total_bytes = static_cast<size_t>(R) * static_cast<size_t>(C);
  const size_t params_bytes = static_cast<size_t>(V) * static_cast<size_t>(C);
  if (!g_tensor_is_ro[params_idx] &&
      !DmaTrackIsCleanInDdr(params, params_bytes)) {
    npu_dcache_clean_range(params, params_bytes);
    DmaTrackRecordClean(params, params_bytes);
  }
  if (!DmaTrackPrepareDmaOut(out, total_bytes)) {
    npu_dcache_flush_range(out, total_bytes);
  }
  DmaTrackOnCpuRead(indices, static_cast<size_t>(R) * sizeof(int32_t));

  const int words = C >> 2;
  for (int r = 0; r < R; ++r) {
    const int bid = r & 1;
    const size_t src_off =
        static_cast<size_t>(indices[r]) * static_cast<size_t>(C);
    const size_t dst_off = static_cast<size_t>(r) * static_cast<size_t>(C);
    npu_ew_dma_ld(bid, params + src_off, words);
    npu_ew_dma_st_async(bid, out + dst_off, words);
  }
  npu_ew_wait_wb();
  DmaTrackOnDmaWrite(out, total_bytes);
  return true;
#else
  (void)alloc;
  (void)op_idx;
  return false;
#endif
}

void RunDmaTrans4D(const SubgraphAllocations& alloc, int src_t, int dst_t,
                   int mid_t, int D1, int D2, int D3) {
  const TfLiteEvalTensor* st = &alloc.tensors[src_t];
  TfLiteEvalTensor* dt = &alloc.tensors[dst_t];
  const int8_t* src = st->data.int8;
  int8_t* dst = dt->data.int8;
  const size_t total_bytes =
      static_cast<size_t>(D1) * static_cast<size_t>(D2) * static_cast<size_t>(D3);

  const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
  const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
  const bool overlaps =
      (s_addr < d_addr + total_bytes) && (d_addr < s_addr + total_bytes);
  int8_t* mid = (mid_t >= 0) ? alloc.tensors[mid_t].data.int8 : nullptr;

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
  if ((D3 & 3) == 0 && D3 <= 512 && (d_addr & 3u) == 0u &&
      (!overlaps || (mid != nullptr &&
                     (reinterpret_cast<uintptr_t>(mid) & 3u) == 0u))) {
    if (!g_tensor_is_ro[src_t] && !DmaTrackIsCleanInDdr(src, total_bytes)) {
      npu_dcache_clean_range(src, total_bytes);
      DmaTrackRecordClean(src, total_bytes);
    }
    if (!overlaps) {
      if (!DmaTrackPrepareDmaOut(dst, total_bytes)) {
        npu_dcache_flush_range(dst, total_bytes);
      }
      RunDmaTrans4DCore(src, dst, D1, D2, D3);
      DmaTrackOnDmaWrite(dst, total_bytes);
    } else {
      if (!DmaTrackPrepareDmaOut(mid, total_bytes)) {
        npu_dcache_flush_range(mid, total_bytes);
      }
      RunDmaTrans4DCore(src, mid, D1, D2, D3);
      DmaTrackOnDmaWrite(mid, total_bytes);
      if (!DmaTrackPrepareDmaOut(dst, total_bytes)) {
        npu_dcache_flush_range(dst, total_bytes);
      }
      RunDmaCopyDdr(mid, dst, total_bytes);
      DmaTrackOnDmaWrite(dst, total_bytes);
    }
    return;
  }
#endif
  DmaTrackOnCpuRead(src, total_bytes);
  if (overlaps && mid != nullptr) {
    DmaTrackOnCpuWrite(mid, total_bytes);
    for (int d2 = 0; d2 < D2; ++d2) {
      for (int d1 = 0; d1 < D1; ++d1) {
        fast_memcpy(mid + (d2 * D1 + d1) * D3, src + (d1 * D2 + d2) * D3,
                    static_cast<size_t>(D3));
      }
    }
    DmaTrackOnCpuWrite(dst, total_bytes);
    fast_memcpy(dst, mid, total_bytes);
  } else {
    DmaTrackOnCpuWrite(dst, total_bytes);
    for (int d2 = 0; d2 < D2; ++d2) {
      for (int d1 = 0; d1 < D1; ++d1) {
        fast_memcpy(dst + (d2 * D1 + d1) * D3, src + (d1 * D2 + d2) * D3,
                    static_cast<size_t>(D3));
      }
    }
  }
}

// Hardware DMA + 1-word/cycle Streaming Residual / Elementwise ADD
// bcast_in: -1 = full/row0, 0 = in0 is row-0 broadcast, 1 = in1 is row-0 broadcast
// Returns false only on conflicting dual opposite-direction partial overlaps.
bool RunDmaAdd(const SubgraphAllocations& alloc, size_t op_idx,
               bool row0_only, int bcast_in) {
  const TfLiteNode& node = alloc.node_and_registrations[op_idx].node;
  const OpDataAdd* ad = static_cast<const OpDataAdd*>(node.user_data);
  const int in0_idx = node.inputs->data[0];
  const int in1_idx = node.inputs->data[1];
  const int out_idx = node.outputs->data[0];
  const TfLiteEvalTensor* t0 = &alloc.tensors[in0_idx];
  const TfLiteEvalTensor* t1 = &alloc.tensors[in1_idx];
  TfLiteEvalTensor* to = &alloc.tensors[out_idx];

  const int dims = to->dims->size;
  const int C = to->dims->data[dims - 1];
  int R = 1;
  for (int d = 0; d < dims - 1; ++d) R *= to->dims->data[d];
  if (row0_only && R > 1) R = 1;

  const size_t total_bytes = static_cast<size_t>(R) * static_cast<size_t>(C);
  const size_t in0_bytes = (bcast_in == 0) ? static_cast<size_t>(C) : total_bytes;
  const size_t in1_bytes = (bcast_in == 1) ? static_cast<size_t>(C) : total_bytes;
  const int8_t* in0 = t0->data.int8;
  const int8_t* in1 = t1->data.int8;
  int8_t* out = to->data.int8;

  const uintptr_t o_addr = reinterpret_cast<uintptr_t>(out);
  const uintptr_t a0_addr = reinterpret_cast<uintptr_t>(in0);
  const uintptr_t a1_addr = reinterpret_cast<uintptr_t>(in1);
  const bool ov0 = (bcast_in != 0) && (o_addr != a0_addr) &&
                   (o_addr < a0_addr + total_bytes) &&
                   (a0_addr < o_addr + total_bytes);
  const bool ov1 = (bcast_in != 1) && (o_addr != a1_addr) &&
                   (o_addr < a1_addr + total_bytes) &&
                   (a1_addr < o_addr + total_bytes);
  const bool up0 = ov0 && (o_addr > a0_addr);
  const bool dn0 = ov0 && (o_addr < a0_addr);
  const bool up1 = ov1 && (o_addr > a1_addr);
  const bool dn1 = ov1 && (o_addr < a1_addr);
  if ((up0 || up1) && (dn0 || dn1)) {
    return false;
  }
  const bool rev_rows = (up0 || up1);

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
  if ((C & 3) == 0 && C <= 512 &&
      (reinterpret_cast<uintptr_t>(out) & 3u) == 0u) {
    if (!g_tensor_is_ro[in0_idx] && !DmaTrackIsCleanInDdr(in0, in0_bytes)) {
      npu_dcache_clean_range(in0, in0_bytes);
      DmaTrackRecordClean(in0, in0_bytes);
    }
    if (!g_tensor_is_ro[in1_idx] && !DmaTrackIsCleanInDdr(in1, in1_bytes)) {
      npu_dcache_clean_range(in1, in1_bytes);
      DmaTrackRecordClean(in1, in1_bytes);
    }
    if (!DmaTrackPrepareDmaOut(out, total_bytes)) {
      npu_dcache_flush_range(out, total_bytes);
    }
    npu_ew_cfg_off(ad->input1_offset, ad->input2_offset, ad->output_offset,
                   ad->output_activation_min, ad->output_activation_max);
    npu_ew_cfg_in1(ad->input1_multiplier, ad->input1_shift, ad->left_shift);
    npu_ew_cfg_in2(ad->input2_multiplier, ad->input2_shift);
    npu_ew_cfg_out(ad->output_multiplier, ad->output_shift);

    const int words = C >> 2;
    const bool can_async = !ov0 && !ov1;

    if (bcast_in == 0) {
      npu_ew_dma_ld(2, in0, words);
      for (int ri = 0; ri < R; ++ri) {
        const int r = rev_rows ? (R - 1 - ri) : ri;
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(C);
        const int obuf = (can_async && (ri & 1)) ? 0 : 4;
        npu_ew_dma_ld(3, in1 + off, words);
        npu_ew_vec_op(0, obuf, 2, 3, 0, 0, false, words);
        if (can_async) {
          npu_ew_dma_st_async(obuf, out + off, words);
        } else {
          npu_ew_dma_st(obuf, out + off, words);
        }
      }
      if (can_async) npu_ew_wait_wb();
    } else if (bcast_in == 1) {
      npu_ew_dma_ld(3, in1, words);
      for (int ri = 0; ri < R; ++ri) {
        const int r = rev_rows ? (R - 1 - ri) : ri;
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(C);
        const int obuf = (can_async && (ri & 1)) ? 0 : 4;
        npu_ew_dma_ld(2, in0 + off, words);
        npu_ew_vec_op(0, obuf, 2, 3, 0, 0, false, words);
        if (can_async) {
          npu_ew_dma_st_async(obuf, out + off, words);
        } else {
          npu_ew_dma_st(obuf, out + off, words);
        }
      }
      if (can_async) npu_ew_wait_wb();
    } else {
      for (int ri = 0; ri < R; ++ri) {
        const int r = rev_rows ? (R - 1 - ri) : ri;
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(C);
        const int obuf = (can_async && (ri & 1)) ? 0 : 4;
        npu_ew_dma_ld(2, in0 + off, words);
        npu_ew_dma_ld(3, in1 + off, words);
        npu_ew_vec_op(0, obuf, 2, 3, 0, 0, false, words);
        if (can_async) {
          npu_ew_dma_st_async(obuf, out + off, words);
        } else {
          npu_ew_dma_st(obuf, out + off, words);
        }
      }
      if (can_async) npu_ew_wait_wb();
    }
    DmaTrackOnDmaWrite(out, total_bytes);
    return true;
  }
#endif
  DmaTrackOnCpuRead(in0, in0_bytes);
  DmaTrackOnCpuRead(in1, in1_bytes);
  DmaTrackOnCpuWrite(out, total_bytes);
  int8_t bcast_buf[512];
  if (bcast_in == 0 && C <= 512) fast_memcpy(bcast_buf, in0, C);
  if (bcast_in == 1 && C <= 512) fast_memcpy(bcast_buf, in1, C);
  const bool need_row_copy = (ov0 || ov1) && C <= 512;
  int8_t row_buf0[512];
  int8_t row_buf1[512];
  for (int ri = 0; ri < R; ++ri) {
    const int r = rev_rows ? (R - 1 - ri) : ri;
    const int8_t* p0 = (bcast_in == 0) ? bcast_buf : (in0 + r * C);
    const int8_t* p1 = (bcast_in == 1) ? bcast_buf : (in1 + r * C);
    if (need_row_copy) {
      if (bcast_in != 0) { fast_memcpy(row_buf0, p0, C); p0 = row_buf0; }
      if (bcast_in != 1) { fast_memcpy(row_buf1, p1, C); p1 = row_buf1; }
    }
    int8_t* po = out + r * C;
    for (int c = 0; c < C; ++c) po[c] = EvalAddInt8(ad, p0[c], p1[c]);
  }
  return true;
}

// Hardware DMA + 1-word/cycle Streaming Row-by-Row Bit-Exact LayerNorm.
// Uses precomputed exact MEAN threshold LUTs + fused var->inv_std LUT (with
// exact Rsqrt domain check) and on-chip vbuf[0..4] with async writeback.
TfLiteStatus RunFusedLayerNorm(const SubgraphAllocations& alloc, size_t base_op,
                               bool row0_only, int ln_id) {
  const TfLiteNode& n_mean0 = alloc.node_and_registrations[base_op + 0].node;
  const TfLiteNode& n_sqd = alloc.node_and_registrations[base_op + 1].node;
  const TfLiteNode& n_mul5 = alloc.node_and_registrations[base_op + 5].node;
  const TfLiteNode& n_mul6 = alloc.node_and_registrations[base_op + 6].node;
  const TfLiteNode& n_mul7 = alloc.node_and_registrations[base_op + 7].node;
  const TfLiteNode& n_sub8 = alloc.node_and_registrations[base_op + 8].node;
  const TfLiteNode& n_add9 = alloc.node_and_registrations[base_op + 9].node;

  const ArithmeticParams* sqp = GetSqDiffArithmeticParams(&n_sqd);
  const OpDataMul* mul5 = static_cast<const OpDataMul*>(n_mul5.user_data);
  const OpDataMul* mul6 = static_cast<const OpDataMul*>(n_mul6.user_data);
  const OpDataMul* mul7 = static_cast<const OpDataMul*>(n_mul7.user_data);
  const OpDataSub* sub8 = static_cast<const OpDataSub*>(n_sub8.user_data);
  const OpDataAdd* ad9 = static_cast<const OpDataAdd*>(n_add9.user_data);
  const LnPrecomp& ln = g_ln_precomp[ln_id];

  const int x_idx = n_mean0.inputs->data[0];
  const int y_idx = n_add9.outputs->data[0];
  const TfLiteEvalTensor* x_t = &alloc.tensors[x_idx];
  const TfLiteEvalTensor* gamma_t = &alloc.tensors[n_mul5.inputs->data[1]];
  const TfLiteEvalTensor* beta_t = &alloc.tensors[n_sub8.inputs->data[0]];
  TfLiteEvalTensor* y_t = &alloc.tensors[y_idx];

  const int dims = x_t->dims->size;
  const int C = x_t->dims->data[dims - 1];
  int R = 1;
  for (int d = 0; d < dims - 1; ++d) R *= x_t->dims->data[d];
  if (row0_only && R > 1) R = 1;

  const int8_t* x_data = x_t->data.int8;
  const int8_t* gamma_data = gamma_t->data.int8;
  const int8_t* beta_data = beta_t->data.int8;
  int8_t* y_data = y_t->data.int8;

  const size_t total_bytes = static_cast<size_t>(R) * static_cast<size_t>(C);
  const uintptr_t xa = reinterpret_cast<uintptr_t>(x_data);
  const uintptr_t ya = reinterpret_cast<uintptr_t>(y_data);
  const bool partial_ov =
      (xa != ya) && (ya < xa + total_bytes) && (xa < ya + total_bytes);
  const bool rev_rows = partial_ov && (ya > xa);

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
  if ((C & 3) == 0 && C <= 512 &&
      (reinterpret_cast<uintptr_t>(y_data) & 3u) == 0u) {
    if (!g_tensor_is_ro[x_idx] && !DmaTrackIsCleanInDdr(x_data, total_bytes)) {
      npu_dcache_clean_range(x_data, total_bytes);
      DmaTrackRecordClean(x_data, total_bytes);
    }
    if (!DmaTrackPrepareDmaOut(y_data, total_bytes)) {
      npu_dcache_flush_range(y_data, total_bytes);
    }

    const int n4 = C >> 2;
    const bool can_async = !partial_ov;
    // Load gamma -> vbuf0 and beta -> vbuf1 ONCE per LayerNorm (const in DDR)
    npu_ew_dma_ld(0, gamma_data, n4);
    npu_ew_dma_ld(1, beta_data, n4);

    for (int ri = 0; ri < R; ++ri) {
      const int r = rev_rows ? (R - 1 - ri) : ri;
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(C);

      // 1) DMA load X[r] -> vbuf2 AND compute exact sum_x simultaneously
      const int32_t sum_x = npu_ew_dma_ld(2, x_data + off, n4);
      const int8_t mean_v = EvalMeanFromThr(ln.m0_thr, sum_x);

      // 2) Streaming SQDIFF(vbuf2, mean_v) -> returns exact sum_sq (no write!)
      npu_ew_cfg_off(sqp->input1_offset, sqp->input2_offset, sqp->output_offset,
                     sqp->quantized_activation_min,
                     sqp->quantized_activation_max);
      npu_ew_cfg_in1(sqp->input1_multiplier, sqp->input1_shift,
                     sqp->left_shift);
      npu_ew_cfg_in2(sqp->input2_multiplier, sqp->input2_shift);
      npu_ew_cfg_out(sqp->output_multiplier, sqp->output_shift);
      const int32_t sum_sq =
          npu_ew_vec_op(3, 0, 2, 0, 2, mean_v, /*no_write=*/true, n4);

      // 3) Exact MEAN2 + fused ADD(eps) + RSQRT lookup with domain check
      const int8_t var_v = EvalMeanFromThr(ln.m2_thr, sum_sq);
      const uint8_t var_u = static_cast<uint8_t>(var_v);
      if (__builtin_expect(!ln.var_valid[var_u], 0)) {
        if (can_async) npu_ew_wait_wb();
        return kTfLiteError;
      }
      const int8_t inv_std = ln.var_to_inv_std[var_u];

      // 4) MUL5: vbuf3 = inv_std * vbuf0(gamma)
      npu_ew_cfg_off(-mul5->input1_zero_point, -mul5->input2_zero_point,
                     mul5->output_zero_point, mul5->output_activation_min,
                     mul5->output_activation_max);
      npu_ew_cfg_out(mul5->output_multiplier, mul5->output_shift);
      npu_ew_vec_op(2, 3, 0, 0, 1, inv_std, false, n4);

      // 5) MUL6: vbuf4 = vbuf2(X) * vbuf3(sg)
      npu_ew_cfg_off(-mul6->input1_zero_point, -mul6->input2_zero_point,
                     mul6->output_zero_point, mul6->output_activation_min,
                     mul6->output_activation_max);
      npu_ew_cfg_out(mul6->output_multiplier, mul6->output_shift);
      npu_ew_vec_op(2, 4, 2, 3, 0, 0, false, n4);

      // 6) MUL7: vbuf3 = mean_v * vbuf3(sg) (in-place)
      npu_ew_cfg_off(-mul7->input1_zero_point, -mul7->input2_zero_point,
                     mul7->output_zero_point, mul7->output_activation_min,
                     mul7->output_activation_max);
      npu_ew_cfg_out(mul7->output_multiplier, mul7->output_shift);
      npu_ew_vec_op(2, 3, 0, 3, 1, mean_v, false, n4);

      // 7) SUB8: vbuf3 = vbuf1(beta) - vbuf3(mg) (in-place)
      npu_ew_cfg_off(sub8->input1_offset, sub8->input2_offset,
                     sub8->output_offset, sub8->output_activation_min,
                     sub8->output_activation_max);
      npu_ew_cfg_in1(sub8->input1_multiplier, sub8->input1_shift,
                     sub8->left_shift);
      npu_ew_cfg_in2(sub8->input2_multiplier, sub8->input2_shift);
      npu_ew_cfg_out(sub8->output_multiplier, sub8->output_shift);
      npu_ew_vec_op(1, 3, 1, 3, 0, 0, false, n4);

      // 8) ADD9: vbuf3 = vbuf4(xg) + vbuf3(bmg) (in-place)
      npu_ew_cfg_off(ad9->input1_offset, ad9->input2_offset, ad9->output_offset,
                     ad9->output_activation_min, ad9->output_activation_max);
      npu_ew_cfg_in1(ad9->input1_multiplier, ad9->input1_shift,
                     ad9->left_shift);
      npu_ew_cfg_in2(ad9->input2_multiplier, ad9->input2_shift);
      npu_ew_cfg_out(ad9->output_multiplier, ad9->output_shift);
      npu_ew_vec_op(0, 3, 4, 3, 0, 0, false, n4);

      // 9) DMA store vbuf3 -> Y[r] directly in DDR (overlapped with X[r+1] LD + SQDIFF!)
      if (can_async) {
        npu_ew_dma_st_async(3, y_data + off, n4);
      } else {
        npu_ew_dma_st(3, y_data + off, n4);
      }
    }
    if (can_async) npu_ew_wait_wb();
    DmaTrackOnDmaWrite(y_data, total_bytes);
    return kTfLiteOk;
  }
#endif

  DmaTrackOnCpuRead(x_data, total_bytes);
  DmaTrackOnCpuWrite(y_data, total_bytes);
  int8_t x_tmp[512];
  for (int ri = 0; ri < R; ++ri) {
    const int r = rev_rows ? (R - 1 - ri) : ri;
    const int8_t* x_row = x_data + r * C;
    if (partial_ov && C <= 512) {
      fast_memcpy(x_tmp, x_row, C);
      x_row = x_tmp;
    }
    int8_t* y_row = y_data + r * C;
    int32_t sum_x = 0;
    for (int i = 0; i < C; ++i) sum_x += x_row[i];
    const int8_t mean_v = EvalMeanFromThr(ln.m0_thr, sum_x);
    int32_t sum_sq = 0;
    const int32_t s2_sq = fast_mul_quant_le1(
        fast_lshift_i32(sqp->input2_offset + mean_v, sqp->left_shift),
        sqp->input2_multiplier, sqp->input2_shift);
    for (int i = 0; i < C; ++i) {
      const int32_t s1_sq = fast_mul_quant_le1(
          fast_lshift_i32(sqp->input1_offset + x_row[i], sqp->left_shift),
          sqp->input1_multiplier, sqp->input1_shift);
      const int32_t d = s1_sq - s2_sq;
      const int32_t q =
          fast_mul_quant_le1(d * d, sqp->output_multiplier, sqp->output_shift) +
          sqp->output_offset;
      sum_sq += fast_clamp_i8(q, sqp->quantized_activation_min,
                              sqp->quantized_activation_max);
    }
    const int8_t var_v = EvalMeanFromThr(ln.m2_thr, sum_sq);
    const uint8_t var_u = static_cast<uint8_t>(var_v);
    if (!ln.var_valid[var_u]) return kTfLiteError;
    const int8_t inv_std = ln.var_to_inv_std[var_u];
    for (int i = 0; i < C; ++i) {
      const int8_t sg = EvalMulInt8(mul5, inv_std, gamma_data[i]);
      const int8_t xg = EvalMulInt8(mul6, x_row[i], sg);
      const int8_t mg = EvalMulInt8(mul7, mean_v, sg);
      const int8_t bmg = EvalSubInt8(sub8, beta_data[i], mg);
      y_row[i] = EvalAddInt8(ad9, xg, bmg);
    }
  }
  return kTfLiteOk;
}

void AnalyzeSubgraph0(const Model* model, const SubGraph* subgraph,
                      const SubgraphAllocations& alloc) {
  g_opt_ready = false;
  g_arena_verified = false;
  g_opt_seq_len = 0;
  g_ln_precomp_cnt = 0;
  g_sm_precomp_cnt = 0;

  if (model == nullptr || subgraph == nullptr ||
      subgraph->operators() == nullptr || subgraph->tensors() == nullptr) {
    return;
  }
  const size_t num_ops = subgraph->operators()->size();
  const size_t num_tensors = subgraph->tensors()->size();
  if (num_ops == 0 || num_ops > kMaxOptOps || num_tensors > kMaxOptTensors) {
    return;
  }

  for (size_t i = 0; i < num_ops; ++i) {
    g_opt_mode[i] = kOptNormal;
    g_opt_const_val[i] = 0;
    g_opt_aux_op[i] = -1;
    g_opt_aux_t0[i] = -1;
    g_opt_aux_t1[i] = -1;
    g_opt_aux_t2[i] = -1;
    g_opt_skip_op0[i] = -1;
    g_opt_skip_op1[i] = -1;
    g_opt_skip_op2[i] = -1;
    g_opt_skip_op3[i] = -1;
    g_opt_bmm_v_tr_op[i] = -1;
    g_opt_bmm_v_rs_op[i] = -1;
    g_opt_aux_t2[i] = -1;
    g_opt_tr_d1[i] = 0;
    g_opt_tr_d2[i] = 0;
    g_opt_tr_d3[i] = 0;
    g_opt_aux_c[i] = 0;
  }
  for (size_t t = 0; t < num_tensors; ++t) {
    const Tensor* tens = subgraph->tensors()->Get(t);
    g_tensor_is_ro[t] = TensorIsConstant(model, tens);
    g_tensor_is_const_val[t] = false;
    g_tensor_const_val[t] = 0;
    int8_t sc = 0;
    if (GetConstInt8Scalar(model, tens, &sc)) {
      g_tensor_is_const_val[t] = true;
      g_tensor_const_val[t] = sc;
    }
  }

  // Pass 1: Forward constant-output detection (MUL / SUB)
  for (size_t i = 0; i < num_ops; ++i) {
    const TfLiteNode& node = alloc.node_and_registrations[i].node;
    const TfLiteRegistration* reg = alloc.node_and_registrations[i].registration;
    if (reg == nullptr || node.inputs == nullptr || node.inputs->size != 2 ||
        node.outputs == nullptr || node.outputs->size != 1) {
      continue;
    }
    const int in0_idx = node.inputs->data[0];
    const int in1_idx = node.inputs->data[1];
    const int out_idx = node.outputs->data[0];
    if (in0_idx < 0 || in1_idx < 0 || out_idx < 0) continue;

    const Tensor* t0 = subgraph->tensors()->Get(in0_idx);
    const Tensor* t1 = subgraph->tensors()->Get(in1_idx);
    const Tensor* to = subgraph->tensors()->Get(out_idx);
    if (t0->type() != TensorType_INT8 || t1->type() != TensorType_INT8 ||
        to->type() != TensorType_INT8) {
      continue;
    }

    if (reg->builtin_code == BuiltinOperator_MUL) {
      const OpDataMul* md = static_cast<const OpDataMul*>(node.user_data);
      if (md == nullptr) continue;
      if (g_tensor_is_const_val[in0_idx] && g_tensor_is_const_val[in1_idx]) {
        const int8_t c = EvalMulInt8(md, g_tensor_const_val[in0_idx],
                                     g_tensor_const_val[in1_idx]);
        g_opt_mode[i] = kOptConstFill;
        g_opt_const_val[i] = c;
        g_tensor_is_const_val[out_idx] = true;
        g_tensor_const_val[out_idx] = c;
      } else if (g_tensor_is_const_val[in1_idx]) {
        const int8_t c1 = g_tensor_const_val[in1_idx];
        int8_t first_out = 0;
        bool all_same = true;
        for (int u = 0; u < 256; ++u) {
          const int8_t c = EvalMulInt8(md, static_cast<int8_t>(u), c1);
          if (u == 0) first_out = c;
          else if (c != first_out) { all_same = false; break; }
        }
        if (all_same) {
          g_opt_mode[i] = kOptConstFill;
          g_opt_const_val[i] = first_out;
          g_tensor_is_const_val[out_idx] = true;
          g_tensor_const_val[out_idx] = first_out;
        }
      }
    } else if (reg->builtin_code == BuiltinOperator_SUB) {
      const OpDataSub* sd = static_cast<const OpDataSub*>(node.user_data);
      if (sd == nullptr) continue;
      if (g_tensor_is_const_val[in0_idx]) {
        const int8_t c0 = g_tensor_const_val[in0_idx];
        int8_t first_out = 0;
        bool all_same = true;
        for (int u = 0; u < 256; ++u) {
          const int8_t c = EvalSubInt8(sd, c0, static_cast<int8_t>(u));
          if (u == 0) first_out = c;
          else if (c != first_out) { all_same = false; break; }
        }
        if (all_same) {
          g_opt_mode[i] = kOptConstFill;
          g_opt_const_val[i] = first_out;
          g_tensor_is_const_val[out_idx] = true;
          g_tensor_const_val[out_idx] = first_out;
        }
      }
    }
  }

  // Pass 2: Backward dead-code elimination
  bool live[kMaxOptTensors];
  std::memset(live, 0, num_tensors * sizeof(bool));
  if (subgraph->outputs() != nullptr) {
    for (size_t k = 0; k < subgraph->outputs()->size(); ++k) {
      const int t = subgraph->outputs()->Get(k);
      if (t >= 0 && static_cast<size_t>(t) < num_tensors) live[t] = true;
    }
  }
  for (int i = static_cast<int>(num_ops) - 1; i >= 0; --i) {
    const TfLiteNode& node = alloc.node_and_registrations[i].node;
    bool any_out_live = false;
    if (node.outputs != nullptr) {
      for (int k = 0; k < node.outputs->size; ++k) {
        const int t = node.outputs->data[k];
        if (t >= 0 && static_cast<size_t>(t) < num_tensors && live[t]) {
          any_out_live = true;
          break;
        }
      }
    }
    if (!any_out_live) {
      g_opt_mode[i] = kOptSkip;
    } else if (g_opt_mode[i] != kOptConstFill && node.inputs != nullptr) {
      for (int k = 0; k < node.inputs->size; ++k) {
        const int t = node.inputs->data[k];
        if (t >= 0 && static_cast<size_t>(t) < num_tensors) live[t] = true;
      }
    }
  }

  // Pass 3: Backward [CLS] row-0-only propagation from STRIDED_SLICE
  bool full_live[kMaxOptTensors];
  bool row0_live[kMaxOptTensors];
  std::memset(full_live, 0, num_tensors * sizeof(bool));
  std::memset(row0_live, 0, num_tensors * sizeof(bool));
  if (subgraph->outputs() != nullptr) {
    for (size_t k = 0; k < subgraph->outputs()->size(); ++k) {
      const int t = subgraph->outputs()->Get(k);
      if (t >= 0 && static_cast<size_t>(t) < num_tensors) full_live[t] = true;
    }
  }

  int target_M = 0;
  for (int i = static_cast<int>(num_ops) - 1; i >= 0; --i) {
    if (g_opt_mode[i] == kOptSkip || g_opt_mode[i] == kOptConstFill) continue;
    const TfLiteNode& node = alloc.node_and_registrations[i].node;
    const TfLiteRegistration* reg = alloc.node_and_registrations[i].registration;
    if (reg == nullptr) continue;

    if (reg->builtin_code == BuiltinOperator_STRIDED_SLICE &&
        node.inputs != nullptr && node.inputs->size == 4 &&
        node.builtin_data != nullptr) {
      const auto* ss =
          static_cast<const TfLiteStridedSliceParams*>(node.builtin_data);
      const int in_idx = node.inputs->data[0];
      const int beg_idx = node.inputs->data[1];
      const int end_idx = node.inputs->data[2];
      const int str_idx = node.inputs->data[3];
      if (in_idx >= 0 && beg_idx >= 0 && end_idx >= 0 && str_idx >= 0) {
        const Tensor* in_t = subgraph->tensors()->Get(in_idx);
        const Tensor* beg_t = subgraph->tensors()->Get(beg_idx);
        const Tensor* end_t = subgraph->tensors()->Get(end_idx);
        const Tensor* str_t = subgraph->tensors()->Get(str_idx);
        if (in_t->shape() != nullptr && in_t->shape()->size() == 3 &&
            in_t->shape()->Get(0) == 1 && in_t->shape()->Get(1) > 1 &&
            TensorIsConstant(model, beg_t) && TensorIsConstant(model, end_t) &&
            TensorIsConstant(model, str_t) && ss->ellipsis_mask == 0 &&
            ss->new_axis_mask == 0 && (ss->begin_mask & 2) == 0 &&
            (ss->end_mask & 2) == 0) {
          const auto* b_buf = model->buffers()->Get(beg_t->buffer())->data();
          const auto* e_buf = model->buffers()->Get(end_t->buffer())->data();
          const auto* s_buf = model->buffers()->Get(str_t->buffer())->data();
          if (b_buf->size() == 12 && e_buf->size() == 12 &&
              s_buf->size() == 12) {
            int32_t bv[3], ev[3], sv[3];
            std::memcpy(bv, b_buf->data(), 12);
            std::memcpy(ev, e_buf->data(), 12);
            std::memcpy(sv, s_buf->data(), 12);
            if (bv[1] == 0 && ev[1] == 1 && sv[1] == 1 &&
                !full_live[in_idx]) {
              target_M = in_t->shape()->Get(1);
              row0_live[in_idx] = true;
              continue;
            }
          }
        }
      }
    }

    bool any_full = false;
    bool any_row0 = false;
    if (node.outputs != nullptr) {
      for (int k = 0; k < node.outputs->size; ++k) {
        const int t = node.outputs->data[k];
        if (t >= 0 && static_cast<size_t>(t) < num_tensors) {
          if (full_live[t]) any_full = true;
          if (row0_live[t]) any_row0 = true;
        }
      }
    }

    if (!any_full && any_row0 && target_M > 1 &&
        IsRow0CompatibleOp(reg->builtin_code, subgraph, model, &node,
                           target_M)) {
      g_opt_mode[i] = kOptRow0Only;
      if (node.inputs != nullptr) {
        for (int k = 0; k < node.inputs->size; ++k) {
          const int t = node.inputs->data[k];
          if (t >= 0 && static_cast<size_t>(t) < num_tensors &&
              !TensorIsConstant(model, subgraph->tensors()->Get(t))) {
            row0_live[t] = true;
          }
        }
      }
    } else if (node.inputs != nullptr) {
      for (int k = 0; k < node.inputs->size; ++k) {
        const int t = node.inputs->data[k];
        if (t >= 0 && static_cast<size_t>(t) < num_tensors) {
          full_live[t] = true;
        }
      }
    }
  }
  g_opt_seq_len = target_M;

  int consumer_cnt[kMaxOptTensors];
  int first_consumer[kMaxOptTensors];
  int producer_op[kMaxOptTensors];
  for (size_t t = 0; t < num_tensors; ++t) {
    consumer_cnt[t] = 0;
    first_consumer[t] = -1;
    producer_op[t] = -1;
  }
  for (size_t i = 0; i < num_ops; ++i) {
    if (g_opt_mode[i] == kOptSkip) continue;
    const TfLiteNode& node = alloc.node_and_registrations[i].node;
    if (node.inputs != nullptr) {
      for (int k = 0; k < node.inputs->size; ++k) {
        const int t = node.inputs->data[k];
        if (t >= 0 && static_cast<size_t>(t) < num_tensors) {
          if (consumer_cnt[t] == 0) first_consumer[t] = static_cast<int>(i);
          consumer_cnt[t]++;
        }
      }
    }
    if (node.outputs != nullptr) {
      for (int k = 0; k < node.outputs->size; ++k) {
        const int t = node.outputs->data[k];
        if (t >= 0 && static_cast<size_t>(t) < num_tensors) {
          producer_op[t] = static_cast<int>(i);
        }
      }
    }
  }

  // Pass 4: Constant-attention single-row collapse (6 of 8 layers)
  if (target_M > 1) {
    const int S = target_M;
    for (size_t i = 0; i + 3 < num_ops; ++i) {
      if (g_opt_mode[i] != kOptConstFill) continue;
      const TfLiteNode& nm = alloc.node_and_registrations[i].node;
      const int tm_out = nm.outputs->data[0];
      const Tensor* tm_t = subgraph->tensors()->Get(tm_out);
      if (tm_t->shape() == nullptr || tm_t->shape()->size() != 4 ||
          tm_t->shape()->Get(2) != S || tm_t->shape()->Get(3) != S) {
        continue;
      }
      if (consumer_cnt[tm_out] != 1 ||
          first_consumer[tm_out] != static_cast<int>(i + 1)) {
        continue;
      }
      if (alloc.node_and_registrations[i + 1].registration->builtin_code !=
              BuiltinOperator_ADD ||
          alloc.node_and_registrations[i + 2].registration->builtin_code !=
              BuiltinOperator_ADD ||
          alloc.node_and_registrations[i + 3].registration->builtin_code !=
              BuiltinOperator_SOFTMAX) {
        continue;
      }
      const TfLiteNode& na1 = alloc.node_and_registrations[i + 1].node;
      const TfLiteNode& na2 = alloc.node_and_registrations[i + 2].node;
      if (na1.inputs == nullptr || na1.inputs->size != 2 ||
          na2.inputs == nullptr || na2.inputs->size != 2) {
        continue;
      }
      const int ta1_out = na1.outputs->data[0];
      const int ta2_out = na2.outputs->data[0];
      const int tsm_out =
          alloc.node_and_registrations[i + 3].node.outputs->data[0];
      const int a1_other =
          (na1.inputs->data[0] == tm_out) ? na1.inputs->data[1]
                                          : ((na1.inputs->data[1] == tm_out)
                                                 ? na1.inputs->data[0]
                                                 : -1);
      const int a2_other =
          (na2.inputs->data[0] == ta1_out) ? na2.inputs->data[1]
                                           : ((na2.inputs->data[1] == ta1_out)
                                                  ? na2.inputs->data[0]
                                                  : -1);
      if (!IsConstOrRowBroadcastTensor(subgraph, a1_other) ||
          !IsConstOrRowBroadcastTensor(subgraph, a2_other)) {
        continue;
      }
      if (consumer_cnt[ta1_out] != 1 ||
          first_consumer[ta1_out] != static_cast<int>(i + 2) ||
          consumer_cnt[ta2_out] != 1 ||
          first_consumer[ta2_out] != static_cast<int>(i + 3) ||
          consumer_cnt[tsm_out] != 1) {
        continue;
      }

      const int bmm_op = first_consumer[tsm_out];
      if (bmm_op < 0 ||
          alloc.node_and_registrations[bmm_op].registration->builtin_code !=
              BuiltinOperator_BATCH_MATMUL) {
        continue;
      }
      const TfLiteNode& nbmm = alloc.node_and_registrations[bmm_op].node;
      const auto* bp =
          static_cast<const TfLiteBatchMatMulParams*>(nbmm.builtin_data);
      if (bp == nullptr || bp->adj_x || bp->adj_y ||
          nbmm.inputs->data[0] != tsm_out) {
        continue;
      }
      const int tbmm_out = nbmm.outputs->data[0];
      if (consumer_cnt[tbmm_out] != 1) continue;

      const int tr_op = first_consumer[tbmm_out];
      if (tr_op < 0 ||
          alloc.node_and_registrations[tr_op].registration->builtin_code !=
              BuiltinOperator_TRANSPOSE) {
        continue;
      }
      const int ttr_out =
          alloc.node_and_registrations[tr_op].node.outputs->data[0];
      if (consumer_cnt[ttr_out] != 1) continue;

      const int rs_op = first_consumer[ttr_out];
      if (rs_op < 0 ||
          alloc.node_and_registrations[rs_op].registration->builtin_code !=
              BuiltinOperator_RESHAPE) {
        continue;
      }
      const int trs_out =
          alloc.node_and_registrations[rs_op].node.outputs->data[0];
      if (consumer_cnt[trs_out] != 1) continue;

      const int wo_op = first_consumer[trs_out];
      if (wo_op < 0 ||
          alloc.node_and_registrations[wo_op].registration->builtin_code !=
              BuiltinOperator_FULLY_CONNECTED) {
        continue;
      }

      g_opt_mode[i] = kOptConstAttnFill;
      g_opt_mode[i + 1] = kOptConstAttnRow0;
      g_opt_mode[i + 2] = kOptConstAttnRow0;
      g_opt_mode[i + 3] = kOptConstAttnRow0;
      g_opt_mode[bmm_op] = kOptConstAttnBmm;
      g_opt_mode[tr_op] = kOptRow0Only;
      g_opt_mode[rs_op] = kOptRow0Only;
      if (g_opt_mode[wo_op] != kOptRow0Only) {
        g_opt_mode[wo_op] = kOptBroadcastRow0;
      }

      // Direct V[S, 512] -> W_O_in[512] collapse: eliminate RESHAPE+TRANSPOSE
      // before BMM and TRANSPOSE+RESHAPE after BMM on constant-attention layers.
      const int tr_v_out = nbmm.inputs->data[1];
      const int tr_v_op =
          (tr_v_out >= 0) ? producer_op[tr_v_out] : -1;
      if (tr_v_op >= 0 && consumer_cnt[tr_v_out] == 1 &&
          alloc.node_and_registrations[tr_v_op].registration->builtin_code ==
              BuiltinOperator_TRANSPOSE &&
          IsTransposePerm0213(model, subgraph,
                              alloc.node_and_registrations[tr_v_op].node) &&
          IsTransposePerm0213(model, subgraph,
                              alloc.node_and_registrations[tr_op].node)) {
        const int rs_v_out =
            alloc.node_and_registrations[tr_v_op].node.inputs->data[0];
        const int rs_v_op =
            (rs_v_out >= 0) ? producer_op[rs_v_out] : -1;
        const Tensor* tr_v_t = subgraph->tensors()->Get(tr_v_out);
        int32_t d_lzp, d_rzp, d_ozp, d_om, d_amin, d_amax;
        int d_os;
        if (rs_v_op >= 0 && consumer_cnt[rs_v_out] == 1 &&
            alloc.node_and_registrations[rs_v_op].registration->builtin_code ==
                BuiltinOperator_RESHAPE &&
            tr_v_t->shape() != nullptr && tr_v_t->shape()->size() == 4 &&
            tr_v_t->shape()->Get(0) == 1 &&
            tr_v_t->shape()->Get(2) == S &&
            tr_v_t->shape()->Get(1) * tr_v_t->shape()->Get(3) == 512 &&
            GetBatchMatMulQuantParams(&nbmm, &d_lzp, &d_rzp, &d_ozp, &d_om,
                                      &d_os, &d_amin, &d_amax)) {
          const int v_raw_t =
              alloc.node_and_registrations[rs_v_op].node.inputs->data[0];
          const Tensor* v_raw_tensor = subgraph->tensors()->Get(v_raw_t);
          if (v_raw_tensor->type() == TensorType_INT8) {
            g_opt_mode[rs_v_op] = kOptSkip;
            g_opt_mode[tr_v_op] = kOptSkip;
            g_opt_mode[tr_op] = kOptSkip;
            g_opt_mode[rs_op] = kOptSkip;
            g_opt_mode[bmm_op] = kOptDirectConstAttnV;
            g_opt_aux_t0[bmm_op] = static_cast<int16_t>(v_raw_t);
            g_opt_aux_t1[bmm_op] = static_cast<int16_t>(trs_out);
            g_opt_skip_op0[bmm_op] = static_cast<int16_t>(rs_v_op);
            g_opt_skip_op1[bmm_op] = static_cast<int16_t>(tr_v_op);
            g_opt_skip_op2[bmm_op] = static_cast<int16_t>(tr_op);
            g_opt_skip_op3[bmm_op] = static_cast<int16_t>(rs_op);
          }
        }
      }
    }
  }

  // Pass 5: Fused MUL(scalar) + Identity ADD + Identity ADD + Softmax(diff_min==0)
  for (size_t i = 3; i < num_ops; ++i) {
    if (g_opt_mode[i] != kOptNormal) continue;
    const TfLiteRegistration* reg = alloc.node_and_registrations[i].registration;
    if (reg == nullptr || reg->builtin_code != BuiltinOperator_SOFTMAX) continue;
    if (g_opt_mode[i - 3] != kOptNormal || g_opt_mode[i - 2] != kOptNormal ||
        g_opt_mode[i - 1] != kOptNormal) {
      continue;
    }
    if (alloc.node_and_registrations[i - 3].registration->builtin_code !=
            BuiltinOperator_MUL ||
        alloc.node_and_registrations[i - 2].registration->builtin_code !=
            BuiltinOperator_ADD ||
        alloc.node_and_registrations[i - 1].registration->builtin_code !=
            BuiltinOperator_ADD) {
      continue;
    }
    const TfLiteNode& nm = alloc.node_and_registrations[i - 3].node;
    const TfLiteNode& na1 = alloc.node_and_registrations[i - 2].node;
    const TfLiteNode& na2 = alloc.node_and_registrations[i - 1].node;
    const TfLiteNode& nsm = alloc.node_and_registrations[i].node;
    const int tm_out = nm.outputs->data[0];
    const int ta1_out = na1.outputs->data[0];
    const int ta2_out = na2.outputs->data[0];
    if (consumer_cnt[tm_out] != 1 || na1.inputs->data[0] != tm_out ||
        consumer_cnt[ta1_out] != 1 || na2.inputs->data[0] != ta1_out ||
        consumer_cnt[ta2_out] != 1 || nsm.inputs->data[0] != ta2_out) {
      continue;
    }
    const int mul_c_t = nm.inputs->data[1];
    const int a1_c_t = na1.inputs->data[1];
    const int a2_c_t = na2.inputs->data[1];
    if (!g_tensor_is_const_val[mul_c_t] || !g_tensor_is_const_val[a1_c_t] ||
        !g_tensor_is_const_val[a2_c_t]) {
      continue;
    }
    const OpDataMul* md = static_cast<const OpDataMul*>(nm.user_data);
    const OpDataAdd* ad1 = static_cast<const OpDataAdd*>(na1.user_data);
    const OpDataAdd* ad2 = static_cast<const OpDataAdd*>(na2.user_data);
    const SoftmaxParams* sp = static_cast<const SoftmaxParams*>(nsm.user_data);
    const Tensor* sm_out_t = subgraph->tensors()->Get(nsm.outputs->data[0]);
    float sm_sc = 0.0f;
    int32_t sm_zp = 0;
    if (md == nullptr || ad1 == nullptr || ad2 == nullptr || sp == nullptr ||
        sp->diff_min != 0 || sm_out_t->type() != TensorType_INT8 ||
        !GetTensorQuant(sm_out_t, &sm_sc, &sm_zp) || sm_zp != -128) {
      continue;
    }
    if (!IsAddWithConstIdentity(ad1, g_tensor_const_val[a1_c_t]) ||
        !IsAddWithConstIdentity(ad2, g_tensor_const_val[a2_c_t])) {
      continue;
    }
    if (g_sm_precomp_cnt >= kMaxPrecompSm) continue;
    const Tensor* mul_in_t = subgraph->tensors()->Get(nm.inputs->data[0]);
    if (mul_in_t->shape() == nullptr || mul_in_t->shape()->size() < 1) continue;
    const int depth = mul_in_t->shape()->Get(mul_in_t->shape()->size() - 1);
    const int sm_id = g_sm_precomp_cnt++;
    SmPrecomp& smp = g_sm_precomp[sm_id];
    const int8_t mul_c = g_tensor_const_val[mul_c_t];
    for (int u = 0; u < 256; ++u) {
      smp.mul_lut[u] = EvalMulInt8(md, static_cast<int8_t>(u), mul_c);
    }
    smp.mono_inc = true;
    for (int x = -127; x <= 127; ++x) {
      if (smp.mul_lut[static_cast<uint8_t>(static_cast<int8_t>(x))] <
          smp.mul_lut[static_cast<uint8_t>(static_cast<int8_t>(x - 1))]) {
        smp.mono_inc = false;
        break;
      }
    }
    if (smp.mono_inc) {
      for (int x = 127; x >= -128; --x) {
        const int8_t sx = static_cast<int8_t>(x);
        smp.lo_for_val[static_cast<uint8_t>(
            smp.mul_lut[static_cast<uint8_t>(sx)])] = sx;
      }
    }
    using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
    const FixedPoint0 exp0 =
        exp_on_negative_values(gemmlowp::FixedPoint<int32_t, 5>::FromRaw(0));
    const int32_t exp0_raw = exp0.raw();
    const int32_t exp0_acc = gemmlowp::Rescale<12>(exp0).raw();
    smp.max_cnt = (depth < 255) ? depth : 255;
    smp.val_for_cnt[0] = -128;
    for (int cnt = 1; cnt <= smp.max_cnt; ++cnt) {
      int num_bits_over_unit = 0;
      const int32_t scale_raw =
          GetReciprocal(cnt * exp0_acc, 12, &num_bits_over_unit);
      const int rshift = num_bits_over_unit + 31 - 8;
      const int32_t prod = fast_srdhm_pos_b(scale_raw, exp0_raw);
      const int32_t unsat = fast_rdbpot(prod, rshift);
      smp.val_for_cnt[cnt] = fast_clamp_i8(unsat - 128, -128, 127);
    }

    g_opt_mode[i - 3] = kOptSkip;
    g_opt_mode[i - 2] = kOptSkip;
    g_opt_mode[i - 1] = kOptSkip;
    g_opt_mode[i] = kOptFusedAttnSm;
    g_opt_aux_op[i] = static_cast<int16_t>(i - 3);
    g_opt_aux_t0[i] = static_cast<int16_t>(sm_id);
  }

  // Pass 6: Fused Hardware Streaming LayerNorm (10-op pattern)
  static const int32_t kLnPattern[10] = {
      BuiltinOperator_MEAN,
      BuiltinOperator_SQUARED_DIFFERENCE,
      BuiltinOperator_MEAN,
      BuiltinOperator_ADD,
      BuiltinOperator_RSQRT,
      BuiltinOperator_MUL,
      BuiltinOperator_MUL,
      BuiltinOperator_MUL,
      BuiltinOperator_SUB,
      BuiltinOperator_ADD,
  };
  for (size_t i = 0; i + 9 < num_ops; ++i) {
    bool match = true;
    const bool is_row0 = (g_opt_mode[i + 9] == kOptRow0Only);
    for (int k = 0; k < 10; ++k) {
      const uint8_t m = g_opt_mode[i + k];
      if (m != (is_row0 ? kOptRow0Only : kOptNormal)) {
        match = false;
        break;
      }
      if (alloc.node_and_registrations[i + k].registration->builtin_code !=
          kLnPattern[k]) {
        match = false;
        break;
      }
    }
    if (!match) continue;

    const TfLiteNode& n0 = alloc.node_and_registrations[i + 0].node;
    const TfLiteNode& n1 = alloc.node_and_registrations[i + 1].node;
    const TfLiteNode& n2 = alloc.node_and_registrations[i + 2].node;
    const TfLiteNode& n3 = alloc.node_and_registrations[i + 3].node;
    const TfLiteNode& n4 = alloc.node_and_registrations[i + 4].node;
    const TfLiteNode& n5 = alloc.node_and_registrations[i + 5].node;
    const TfLiteNode& n6 = alloc.node_and_registrations[i + 6].node;
    const TfLiteNode& n7 = alloc.node_and_registrations[i + 7].node;
    const TfLiteNode& n8 = alloc.node_and_registrations[i + 8].node;
    const TfLiteNode& n9 = alloc.node_and_registrations[i + 9].node;

    const int tx = n0.inputs->data[0];
    const int tmean = n0.outputs->data[0];
    const int tsq = n1.outputs->data[0];
    const int tvar = n2.outputs->data[0];
    const int tve = n3.outputs->data[0];
    const int tinv = n4.outputs->data[0];
    const int tsg = n5.outputs->data[0];
    const int txg = n6.outputs->data[0];
    const int tmg = n7.outputs->data[0];
    const int tbmg = n8.outputs->data[0];

    const Tensor* xt = subgraph->tensors()->Get(tx);
    if (xt->type() != TensorType_INT8 || xt->shape() == nullptr ||
        xt->shape()->size() != 3 || xt->shape()->Get(2) != 512) {
      continue;
    }
    if (n1.inputs->data[0] != tx || n1.inputs->data[1] != tmean ||
        n2.inputs->data[0] != tsq || n3.inputs->data[0] != tvar ||
        n4.inputs->data[0] != tve || n5.inputs->data[0] != tinv ||
        n6.inputs->data[0] != tx || n6.inputs->data[1] != tsg ||
        n7.inputs->data[0] != tmean || n7.inputs->data[1] != tsg ||
        n8.inputs->data[1] != tmg || n9.inputs->data[0] != txg ||
        n9.inputs->data[1] != tbmg) {
      continue;
    }
    if (consumer_cnt[tmean] != 2 || consumer_cnt[tsq] != 1 ||
        consumer_cnt[tvar] != 1 || consumer_cnt[tve] != 1 ||
        consumer_cnt[tinv] != 1 || consumer_cnt[tsg] != 2 ||
        consumer_cnt[txg] != 1 || consumer_cnt[tmg] != 1 ||
        consumer_cnt[tbmg] != 1) {
      continue;
    }
    if (GetSqDiffArithmeticParams(&n1) == nullptr) continue;
    if (!IsMeanLastAxis(model, subgraph, n0) ||
        !IsMeanLastAxis(model, subgraph, n2)) {
      continue;
    }
    if (!IsConst1DInt8OfSize(model, subgraph, n5.inputs->data[1], 512) ||
        !IsConst1DInt8OfSize(model, subgraph, n8.inputs->data[0], 512)) {
      continue;
    }
    if (g_ln_precomp_cnt >= kMaxPrecompLN) continue;
    const int eps_t_idx = n3.inputs->data[1];
    int8_t eps_val = 0;
    if (eps_t_idx < 0 || !g_tensor_is_const_val[eps_t_idx]) continue;
    eps_val = g_tensor_const_val[eps_t_idx];
    const OpDataReduce* m0 = static_cast<const OpDataReduce*>(n0.user_data);
    const OpDataReduce* m2 = static_cast<const OpDataReduce*>(n2.user_data);
    const OpDataAdd* ad3 = static_cast<const OpDataAdd*>(n3.user_data);
    if (m0 == nullptr || m2 == nullptr || ad3 == nullptr) continue;
    const int32_t rsqrt_in_off = GetRsqrtInputOffset(&n4);

    const int ln_id = g_ln_precomp_cnt++;
    LnPrecomp& lnp = g_ln_precomp[ln_id];
    BuildMeanExactThr(lnp.m0_thr, m0, 512);
    BuildMeanExactThr(lnp.m2_thr, m2, 512);
    for (int u = 0; u < 256; ++u) {
      const int8_t ve = EvalAddInt8(ad3, static_cast<int8_t>(u), eps_val);
      const bool ok = (static_cast<int32_t>(ve) >= rsqrt_in_off);
      lnp.var_valid[u] = ok;
      lnp.var_to_inv_std[u] = ok ? EvalRsqrtInt8Fast(&n4, ve) : 0;
    }

    g_opt_mode[i] = is_row0 ? kOptFusedLNRow0 : kOptFusedLN;
    g_opt_aux_t0[i] = static_cast<int16_t>(ln_id);
    for (int k = 1; k < 10; ++k) {
      g_opt_mode[i + k] = kOptSkip;
    }
    i += 9;
  }

  // Pass 7: Hardware Streaming DMA ADD for Residual / Pos-Emb INT8 ADDs
  // with equal flat sizes and trailing dim == 512.
  for (size_t i = 0; i < num_ops; ++i) {
    if (g_opt_mode[i] != kOptNormal && g_opt_mode[i] != kOptRow0Only) continue;
    const TfLiteRegistration* reg = alloc.node_and_registrations[i].registration;
    if (reg == nullptr || reg->builtin_code != BuiltinOperator_ADD) continue;
    const TfLiteNode& node = alloc.node_and_registrations[i].node;
    if (node.inputs == nullptr || node.inputs->size != 2 ||
        node.outputs == nullptr || node.outputs->size != 1 ||
        node.user_data == nullptr) {
      continue;
    }
    const Tensor* t0 = subgraph->tensors()->Get(node.inputs->data[0]);
    const Tensor* t1 = subgraph->tensors()->Get(node.inputs->data[1]);
    const Tensor* to = subgraph->tensors()->Get(node.outputs->data[0]);
    if (t0->type() != TensorType_INT8 || t1->type() != TensorType_INT8 ||
        to->type() != TensorType_INT8 || t0->shape() == nullptr ||
        t1->shape() == nullptr || to->shape() == nullptr) {
      continue;
    }
    auto flat_sz = [](const Tensor* t) -> int {
      int n = 1;
      for (size_t d = 0; d < t->shape()->size(); ++d) n *= t->shape()->Get(d);
      return n;
    };
    const int fo = flat_sz(to);
    const int last_d = to->shape()->Get(to->shape()->size() - 1);
    if (flat_sz(t0) == fo && flat_sz(t1) == fo && last_d == 512) {
      if (g_opt_mode[i] == kOptRow0Only) {
        g_opt_mode[i] = kOptDmaAddRow0;
      } else {
        const int in0_t = node.inputs->data[0];
        const int in1_t = node.inputs->data[1];
        const int p0 = (in0_t >= 0) ? producer_op[in0_t] : -1;
        const int p1 = (in1_t >= 0) ? producer_op[in1_t] : -1;
        if (p0 >= 0 && g_opt_mode[p0] == kOptBroadcastRow0 &&
            consumer_cnt[in0_t] == 1) {
          g_opt_mode[p0] = kOptRow0Only;
          g_opt_mode[i] = kOptDmaAddBcast0;
        } else if (p1 >= 0 && g_opt_mode[p1] == kOptBroadcastRow0 &&
                   consumer_cnt[in1_t] == 1) {
          g_opt_mode[p1] = kOptRow0Only;
          g_opt_mode[i] = kOptDmaAddBcast1;
        } else {
          g_opt_mode[i] = kOptDmaAdd;
        }
      }
    }
  }

  // Pass 8: Fuse adjacent RESHAPE + 4D TRANSPOSE(0,2,1,3) into Hardware DMA
  // Transpose on dynamic attention layers (Layers 1 & 4: Q, K, V, AttnOut).
  for (size_t i = 0; i < num_ops; ++i) {
    if (g_opt_mode[i] != kOptNormal) continue;
    const TfLiteRegistration* reg = alloc.node_and_registrations[i].registration;
    if (reg == nullptr || reg->builtin_code != BuiltinOperator_TRANSPOSE) {
      continue;
    }
    const TfLiteNode& node = alloc.node_and_registrations[i].node;
    if (!IsTransposePerm0213(model, subgraph, node) ||
        node.outputs == nullptr || node.outputs->size != 1) {
      continue;
    }
    const int in_t = node.inputs->data[0];
    const int out_t = node.outputs->data[0];
    const Tensor* tin = subgraph->tensors()->Get(in_t);
    const Tensor* tout = subgraph->tensors()->Get(out_t);
    if (tin->type() != TensorType_INT8 || tout->type() != TensorType_INT8 ||
        tin->shape() == nullptr || tin->shape()->size() != 4 ||
        tin->shape()->Get(0) != 1) {
      continue;
    }
    const int D1 = tin->shape()->Get(1);
    const int D2 = tin->shape()->Get(2);
    const int D3 = tin->shape()->Get(3);
    if ((D3 & 3) != 0 || D3 <= 0 || D3 > 512) continue;

    int src_t = in_t;
    int dst_t = out_t;
    int mid_t = -1;
    const int p_rs = producer_op[in_t];
    if (p_rs >= 0 && g_opt_mode[p_rs] == kOptNormal &&
        consumer_cnt[in_t] == 1 &&
        alloc.node_and_registrations[p_rs].registration->builtin_code ==
            BuiltinOperator_RESHAPE) {
      const int rs_in = alloc.node_and_registrations[p_rs].node.inputs->data[0];
      if (rs_in >= 0 &&
          subgraph->tensors()->Get(rs_in)->type() == TensorType_INT8) {
        g_opt_mode[p_rs] = kOptSkip;
        mid_t = in_t;
        src_t = rs_in;
      }
    }
    if (mid_t < 0 && consumer_cnt[out_t] == 1) {
      const int c_rs = first_consumer[out_t];
      if (c_rs >= 0 && g_opt_mode[c_rs] == kOptNormal &&
          alloc.node_and_registrations[c_rs].registration->builtin_code ==
              BuiltinOperator_RESHAPE &&
          alloc.node_and_registrations[c_rs].node.inputs->data[0] == out_t) {
        const int rs_out =
            alloc.node_and_registrations[c_rs].node.outputs->data[0];
        if (rs_out >= 0 &&
            subgraph->tensors()->Get(rs_out)->type() == TensorType_INT8) {
          g_opt_mode[c_rs] = kOptSkip;
          mid_t = out_t;
          dst_t = rs_out;
        }
      }
    }
    // Single-pass V transpose fusion for dynamic attention layers:
    // If RESHAPE + TRANSPOSE(0,2,1,3) feeds directly into BMM(!adj_x && !adj_y)
    // as RHS, skip the intermediate 4D DMA transpose and let BMM transpose
    // V_raw[S, H*D] -> [H, D, S] in one pass!
    if (mid_t >= 0 && dst_t == out_t && consumer_cnt[out_t] == 1 &&
        D1 == target_M && D2 * D3 == 512) {
      const int c_bmm = first_consumer[out_t];
      if (c_bmm >= 0 && g_opt_mode[c_bmm] == kOptNormal &&
          alloc.node_and_registrations[c_bmm].registration->builtin_code ==
              BuiltinOperator_BATCH_MATMUL) {
        const TfLiteNode& nb = alloc.node_and_registrations[c_bmm].node;
        const auto* bp =
            static_cast<const TfLiteBatchMatMulParams*>(nb.builtin_data);
        if (bp != nullptr && !bp->adj_x && !bp->adj_y &&
            nb.inputs != nullptr && nb.inputs->size == 2 &&
            nb.inputs->data[1] == out_t) {
          g_opt_mode[i] = kOptSkip;
          g_opt_aux_t0[i] = static_cast<int16_t>(src_t);
          g_opt_aux_t1[i] = static_cast<int16_t>(dst_t);
          g_opt_aux_t2[i] = static_cast<int16_t>(mid_t);
          g_opt_tr_d1[i] = static_cast<int16_t>(D1);
          g_opt_tr_d2[i] = static_cast<int16_t>(D2);
          g_opt_tr_d3[i] = static_cast<int16_t>(D3);
          g_opt_aux_t0[c_bmm] = static_cast<int16_t>(src_t);
          g_opt_bmm_v_tr_op[c_bmm] = static_cast<int16_t>(i);
          g_opt_bmm_v_rs_op[c_bmm] = static_cast<int16_t>(p_rs);
          continue;
        }
      }
    }
    g_opt_mode[i] = kOptDmaTrans4D;
    g_opt_aux_t0[i] = static_cast<int16_t>(src_t);
    g_opt_aux_t1[i] = static_cast<int16_t>(dst_t);
    g_opt_aux_t2[i] = static_cast<int16_t>(mid_t);
    g_opt_tr_d1[i] = static_cast<int16_t>(D1);
    g_opt_tr_d2[i] = static_cast<int16_t>(D2);
    g_opt_tr_d3[i] = static_cast<int16_t>(D3);
  }

  // Pass 9: Hardware DMA GATHER (axis=0, batch_dims=0) for INT8 embeddings.
  for (size_t i = 0; i < num_ops; ++i) {
    if (g_opt_mode[i] != kOptNormal) continue;
    const TfLiteRegistration* reg = alloc.node_and_registrations[i].registration;
    if (reg == nullptr || reg->builtin_code != BuiltinOperator_GATHER) continue;
    const TfLiteNode& node = alloc.node_and_registrations[i].node;
    if (node.inputs == nullptr || node.inputs->size != 2 ||
        node.outputs == nullptr || node.outputs->size != 1 ||
        node.builtin_data == nullptr) {
      continue;
    }
    const auto* gp = static_cast<const TfLiteGatherParams*>(node.builtin_data);
    if (gp->axis != 0 || gp->batch_dims != 0) continue;
    const Tensor* tp = subgraph->tensors()->Get(node.inputs->data[0]);
    const Tensor* ti = subgraph->tensors()->Get(node.inputs->data[1]);
    const Tensor* to = subgraph->tensors()->Get(node.outputs->data[0]);
    if (tp->type() == TensorType_INT8 && ti->type() == TensorType_INT32 &&
        to->type() == TensorType_INT8 && tp->shape() != nullptr &&
        tp->shape()->size() == 2) {
      const int C = tp->shape()->Get(1);
      if (C > 0 && C <= 512 && (C & 3) == 0) {
        g_opt_mode[i] = kOptDmaGather;
      }
    }
  }

  g_opt_num_ops = num_ops;
  g_opt_ready = true;
}

bool RangesOverlap(uintptr_t s0, size_t len0, uintptr_t s1, size_t len1) {
  if (len0 == 0 || len1 == 0) return false;
  return (s0 < s1 + len1) && (s1 < s0 + len0);
}

// Verify once after FinishModelAllocation() that no extended-lifetime shortcut
// reads a tensor whose arena buffer is overwritten by an intermediate op, nor
// writes an early output whose buffer is still live in an intermediate op.
void VerifyArenaLivenessOnce(const SubgraphAllocations& alloc) {
  g_arena_verified = true;
  const size_t n = g_opt_num_ops;

  auto is_written_between = [&](size_t op_lo, size_t op_hi, uintptr_t base,
                                size_t bytes) -> bool {
    for (size_t k = op_lo + 1; k < op_hi; ++k) {
      if (g_opt_mode[k] == kOptSkip) continue;
      const TfLiteNode& nd = alloc.node_and_registrations[k].node;
      if (nd.outputs == nullptr) continue;
      for (int o = 0; o < nd.outputs->size; ++o) {
        const int ot = nd.outputs->data[o];
        if (ot < 0) continue;
        const TfLiteEvalTensor* et = &alloc.tensors[ot];
        size_t ob = 0;
        if (et->data.raw != nullptr &&
            TfLiteEvalTensorByteLength(et, &ob) == kTfLiteOk &&
            RangesOverlap(base, bytes, reinterpret_cast<uintptr_t>(et->data.raw),
                          ob)) {
          return true;
        }
      }
      if (g_opt_mode[k] == kOptFusedLN || g_opt_mode[k] == kOptFusedLNRow0) {
        const TfLiteNode& ln_out = alloc.node_and_registrations[k + 9].node;
        const int ot = ln_out.outputs->data[0];
        const TfLiteEvalTensor* et = &alloc.tensors[ot];
        size_t ob = 0;
        if (et->data.raw != nullptr &&
            TfLiteEvalTensorByteLength(et, &ob) == kTfLiteOk &&
            RangesOverlap(base, bytes, reinterpret_cast<uintptr_t>(et->data.raw),
                          ob)) {
          return true;
        }
      } else if (g_opt_mode[k] == kOptDirectConstAttnV) {
        const TfLiteEvalTensor* et = &alloc.tensors[g_opt_aux_t1[k]];
        if (et->data.raw != nullptr &&
            RangesOverlap(base, bytes, reinterpret_cast<uintptr_t>(et->data.raw),
                          512)) {
          return true;
        }
      } else if (g_opt_mode[k] == kOptDmaTrans4D) {
        const TfLiteEvalTensor* et = &alloc.tensors[g_opt_aux_t1[k]];
        size_t ob = 0;
        if (et->data.raw != nullptr &&
            TfLiteEvalTensorByteLength(et, &ob) == kTfLiteOk &&
            RangesOverlap(base, bytes, reinterpret_cast<uintptr_t>(et->data.raw),
                          ob)) {
          return true;
        }
      }
    }
    return false;
  };

  auto is_accessed_between = [&](size_t op_lo, size_t op_hi, uintptr_t base,
                                 size_t bytes) -> bool {
    if (is_written_between(op_lo, op_hi, base, bytes)) return true;
    for (size_t k = op_lo + 1; k < op_hi; ++k) {
      if (g_opt_mode[k] == kOptSkip) continue;
      const TfLiteNode& nd = alloc.node_and_registrations[k].node;
      if (nd.inputs == nullptr) continue;
      for (int in_i = 0; in_i < nd.inputs->size; ++in_i) {
        const int it = nd.inputs->data[in_i];
        if (it < 0) continue;
        const TfLiteEvalTensor* et = &alloc.tensors[it];
        size_t ib = 0;
        if (et->data.raw != nullptr &&
            TfLiteEvalTensorByteLength(et, &ib) == kTfLiteOk &&
            RangesOverlap(base, bytes, reinterpret_cast<uintptr_t>(et->data.raw),
                          ib)) {
          return true;
        }
      }
    }
    return false;
  };

  for (size_t i = 0; i < n; ++i) {
    if (g_opt_mode[i] == kOptDirectConstAttnV) {
      const int rs_v_op = g_opt_skip_op0[i];
      const int tr_v_op = g_opt_skip_op1[i];
      const int tr_op = g_opt_skip_op2[i];
      const int rs_op = g_opt_skip_op3[i];
      const TfLiteEvalTensor* vin = &alloc.tensors[g_opt_aux_t0[i]];
      const TfLiteEvalTensor* vout = &alloc.tensors[g_opt_aux_t1[i]];
      size_t vin_bytes = 0;
      bool bad = (vin->data.raw == nullptr || vout->data.raw == nullptr ||
                  TfLiteEvalTensorByteLength(vin, &vin_bytes) != kTfLiteOk);
      if (!bad && rs_v_op >= 0 && static_cast<size_t>(rs_v_op) < i) {
        if (is_written_between(static_cast<size_t>(rs_v_op), i,
                               reinterpret_cast<uintptr_t>(vin->data.raw),
                               vin_bytes)) {
          bad = true;
        }
      }
      if (!bad && rs_op >= 0 && static_cast<size_t>(rs_op) > i) {
        if (is_accessed_between(i, static_cast<size_t>(rs_op),
                                reinterpret_cast<uintptr_t>(vout->data.raw),
                                512)) {
          bad = true;
        }
      }
      if (bad) {
        g_opt_mode[i] = kOptConstAttnBmm;
        if (rs_v_op >= 0) g_opt_mode[rs_v_op] = kOptNormal;
        if (tr_v_op >= 0) g_opt_mode[tr_v_op] = kOptNormal;
        if (tr_op >= 0) g_opt_mode[tr_op] = kOptRow0Only;
        if (rs_op >= 0) g_opt_mode[rs_op] = kOptRow0Only;
      }
    }
  }

  for (size_t i = 0; i < n; ++i) {
    if (g_opt_mode[i] == kOptNormal && g_opt_bmm_v_tr_op[i] >= 0 &&
        g_opt_aux_t0[i] >= 0) {
      const int tr_v_op = g_opt_bmm_v_tr_op[i];
      const int rs_v_op = g_opt_bmm_v_rs_op[i];
      const TfLiteEvalTensor* vin = &alloc.tensors[g_opt_aux_t0[i]];
      size_t vin_bytes = 0;
      bool bad = (vin->data.raw == nullptr ||
                  TfLiteEvalTensorByteLength(vin, &vin_bytes) != kTfLiteOk);
      if (!bad && rs_v_op >= 0 && static_cast<size_t>(rs_v_op) < i) {
        if (is_written_between(static_cast<size_t>(rs_v_op), i,
                               reinterpret_cast<uintptr_t>(vin->data.raw),
                               vin_bytes)) {
          bad = true;
        }
      }
      if (bad) {
        g_opt_mode[tr_v_op] = kOptDmaTrans4D;
        g_opt_aux_t0[i] = -1;
        g_opt_bmm_v_tr_op[i] = -1;
      }
    }
  }
}

}  // namespace

MicroGraph::MicroGraph(TfLiteContext* context, const Model* model,
                       MicroAllocator* allocator,
                       MicroResourceVariables* resource_variables)
    : context_(context),
      model_(model),
      allocator_(allocator),
      current_subgraph_index_(0),
      resource_variables_(resource_variables) {
  if (model != nullptr) {
    subgraphs_ = model->subgraphs();
  }
}

MicroGraph::~MicroGraph() {}

TfLiteStatus MicroGraph::InitSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      size_t init_data_size;
      const char* init_data;
      if (registration->builtin_code == BuiltinOperator_CUSTOM) {
        init_data = reinterpret_cast<const char*>(node->custom_initial_data);
        init_data_size = node->custom_initial_data_size;
      } else {
        init_data = reinterpret_cast<const char*>(node->builtin_data);
        init_data_size = 0;
      }
      if (registration->init) {
        node->user_data =
            registration->init(context_, init_data, init_data_size);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::PrepareSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      if (registration->prepare != nullptr) {
        TfLiteStatus prepare_status = registration->prepare(context_, node);
        if (prepare_status != kTfLiteOk) {
          MicroPrintf("Node %s (number %df) failed to prepare with status %d",
                      OpNameFromRegistration(registration), i, prepare_status);
          return kTfLiteError;
        }
      }
      allocator_->FinishPrepareNodeAllocations(/*node_id=*/i);
    }
  }
  if (subgraphs_ != nullptr && subgraphs_->size() > 0) {
    AnalyzeSubgraph0(model_, (*subgraphs_)[0], subgraph_allocations_[0]);
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::FreeSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      if (registration != nullptr && registration->free != nullptr) {
        registration->free(context_, node->user_data);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::InvokeSubgraph(int subgraph_idx) {
  int previous_subgraph_idx = current_subgraph_index_;
  current_subgraph_index_ = subgraph_idx;

  if (static_cast<size_t>(subgraph_idx) >= subgraphs_->size()) {
    MicroPrintf("Accessing subgraph %d but only %d subgraphs found",
                subgraph_idx, subgraphs_->size());
    return kTfLiteError;
  }
  uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
  const bool use_opt =
      (subgraph_idx == 0) && g_opt_ready && (operators_size == g_opt_num_ops);
  if (use_opt && !g_arena_verified) {
    VerifyArenaLivenessOnce(subgraph_allocations_[subgraph_idx]);
  }
  const int seq_S = g_opt_seq_len;
  DmaTrackReset();

  for (size_t i = 0; i < operators_size; ++i) {
    TfLiteNode* node =
        &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
    const TfLiteRegistration* registration = subgraph_allocations_[subgraph_idx]
                                                 .node_and_registrations[i]
                                                 .registration;

    const uint8_t mode = use_opt ? g_opt_mode[i] : kOptNormal;
    if (mode == kOptSkip) {
      continue;
    }

    if (mode == kOptConstFill && node->outputs != nullptr &&
        node->outputs->size == 1) {
      const int out_idx = node->outputs->data[0];
      TfLiteEvalTensor* out_eval =
          &subgraph_allocations_[subgraph_idx].tensors[out_idx];
      size_t bytes = 0;
      if (TfLiteEvalTensorByteLength(out_eval, &bytes) == kTfLiteOk &&
          out_eval->data.raw != nullptr) {
        fast_memset(out_eval->data.raw,
                    static_cast<uint8_t>(g_opt_const_val[i]), bytes);
        DmaTrackOnCpuWrite(out_eval->data.raw, bytes);
        continue;
      }
    }
    if (mode == kOptConstAttnFill && node->outputs != nullptr &&
        node->outputs->size == 1) {
      const int out_idx = node->outputs->data[0];
      TfLiteEvalTensor* out_eval =
          &subgraph_allocations_[subgraph_idx].tensors[out_idx];
      if (out_eval->data.raw != nullptr && seq_S > 0) {
        fast_memset(out_eval->data.raw,
                    static_cast<uint8_t>(g_opt_const_val[i]),
                    static_cast<size_t>(seq_S));
        DmaTrackOnCpuWrite(out_eval->data.raw, static_cast<size_t>(seq_S));
        continue;
      }
    }
    if (mode == kOptFusedAttnSm) {
      RunFusedAttnMulSoftmax(subgraph_allocations_[subgraph_idx], i,
                             static_cast<size_t>(g_opt_aux_op[i]),
                             g_opt_aux_t0[i]);
      continue;
    }
    if (mode == kOptFusedLN || mode == kOptFusedLNRow0) {
      TfLiteStatus ln_st =
          RunFusedLayerNorm(subgraph_allocations_[subgraph_idx], i,
                            mode == kOptFusedLNRow0, g_opt_aux_t0[i]);
      if (ln_st != kTfLiteOk) return ln_st;
      continue;
    }
    if (mode == kOptDmaAdd || mode == kOptDmaAddRow0 ||
        mode == kOptDmaAddBcast0 || mode == kOptDmaAddBcast1) {
      const int bcast = (mode == kOptDmaAddBcast0)
                            ? 0
                            : ((mode == kOptDmaAddBcast1) ? 1 : -1);
      if (RunDmaAdd(subgraph_allocations_[subgraph_idx], i,
                    mode == kOptDmaAddRow0, bcast)) {
        continue;
      }
    }
    if (mode == kOptDirectConstAttnV) {
      RunDirectConstAttnV(subgraph_allocations_[subgraph_idx], i,
                          g_opt_aux_t0[i], g_opt_aux_t1[i], seq_S);
      continue;
    }
    if (mode == kOptDmaTrans4D) {
      RunDmaTrans4D(subgraph_allocations_[subgraph_idx], g_opt_aux_t0[i],
                    g_opt_aux_t1[i], g_opt_aux_t2[i], g_opt_tr_d1[i],
                    g_opt_tr_d2[i], g_opt_tr_d3[i]);
      continue;
    }
    if (mode == kOptDmaGather &&
        RunDmaGather(subgraph_allocations_[subgraph_idx], i)) {
      continue;
    }

#if !defined(TF_LITE_STRIP_ERROR_STRINGS)
    ScopedMicroProfiler scoped_profiler(
        OpNameFromRegistration(registration),
        reinterpret_cast<MicroProfilerInterface*>(context_->profiler));
#endif

    TFLITE_DCHECK(registration->invoke);
    g_npu_active_rows = 0;
    g_npu_seq_len = seq_S;
    g_npu_const_attn_row0 = 0;
    g_npu_const_attn_bmm = 0;
    g_npu_broadcast_row0 = 0;
    g_npu_skip_a_clean = 0;
    g_npu_skip_b_clean = 0;
    g_npu_skip_c_flush = 0;
    g_npu_last_dma_write = 0;
    g_npu_bmm_rhs_vraw = nullptr;

    switch (mode) {
      case kOptRow0Only:
        g_npu_active_rows = 1;
        break;
      case kOptConstAttnRow0:
        g_npu_const_attn_row0 = 1;
        break;
      case kOptConstAttnBmm:
        g_npu_const_attn_bmm = 1;
        break;
      case kOptBroadcastRow0:
        g_npu_broadcast_row0 = 1;
        break;
      default:
        break;
    }

    // Smart NPU DMA coherence for FULLY_CONNECTED & BATCH_MATMUL
    const bool is_fc =
        (registration->builtin_code == BuiltinOperator_FULLY_CONNECTED) &&
        node->inputs != nullptr && node->inputs->size >= 2 &&
        node->outputs != nullptr && node->outputs->size == 1;
    const bool is_bmm =
        (registration->builtin_code == BuiltinOperator_BATCH_MATMUL) &&
        mode != kOptConstAttnBmm && node->inputs != nullptr &&
        node->inputs->size == 2 && node->outputs != nullptr &&
        node->outputs->size == 1 && node->builtin_data != nullptr;
    bool fc_dma_out_valid = false;
    void* fc_out_ptr = nullptr;
    size_t fc_out_bytes = 0;
    bool bmm_pure_dma_in = false;
    if (is_fc) {
      const int in0_idx = node->inputs->data[0];
      const int flt_idx = node->inputs->data[1];
      const int out_idx = node->outputs->data[0];
      const TfLiteEvalTensor* in0_t =
          &subgraph_allocations_[subgraph_idx].tensors[in0_idx];
      const TfLiteEvalTensor* flt_t =
          &subgraph_allocations_[subgraph_idx].tensors[flt_idx];
      TfLiteEvalTensor* out_t =
          &subgraph_allocations_[subgraph_idx].tensors[out_idx];
      size_t in_bytes = 0, out_bytes = 0;
      const int accum_depth =
          (flt_t->dims != nullptr && flt_t->dims->size >= 2)
              ? flt_t->dims->data[flt_t->dims->size - 1]
              : 0;
      if (in0_t->type == kTfLiteInt8 && out_t->type == kTfLiteInt8 &&
          accum_depth > 0 && accum_depth <= 2048 &&
          TfLiteEvalTensorByteLength(in0_t, &in_bytes) == kTfLiteOk &&
          TfLiteEvalTensorByteLength(out_t, &out_bytes) == kTfLiteOk) {
        size_t eff_in = in_bytes;
        size_t eff_out = out_bytes;
        if (mode == kOptRow0Only && in0_t->dims->size >= 2) {
          eff_in = static_cast<size_t>(
              in0_t->dims->data[in0_t->dims->size - 1]);
          eff_out = static_cast<size_t>(
              out_t->dims->data[out_t->dims->size - 1]);
        } else if (mode == kOptBroadcastRow0 && in0_t->dims->size >= 2) {
          eff_in = static_cast<size_t>(
              in0_t->dims->data[in0_t->dims->size - 1]);
        }
        if (DmaTrackIsCleanInDdr(in0_t->data.raw, eff_in)) {
          g_npu_skip_a_clean = 1;
        }
        if (mode != kOptBroadcastRow0 &&
            DmaTrackPrepareDmaOut(out_t->data.raw, eff_out)) {
          g_npu_skip_c_flush = 1;
        }
        if (mode != kOptBroadcastRow0) {
          fc_dma_out_valid = true;
          fc_out_ptr = out_t->data.raw;
          fc_out_bytes = eff_out;
        }
      }
    } else if (is_bmm) {
      const auto* bp =
          static_cast<const TfLiteBatchMatMulParams*>(node->builtin_data);
      const TfLiteEvalTensor* lhs_t =
          &subgraph_allocations_[subgraph_idx].tensors[node->inputs->data[0]];
      const TfLiteEvalTensor* rhs_t =
          &subgraph_allocations_[subgraph_idx].tensors[node->inputs->data[1]];
      TfLiteEvalTensor* out_t =
          &subgraph_allocations_[subgraph_idx].tensors[node->outputs->data[0]];
      size_t lb = 0, rb = 0, ob = 0;
      if (lhs_t->type == kTfLiteInt8 && rhs_t->type == kTfLiteInt8 &&
          out_t->type == kTfLiteInt8 &&
          TfLiteEvalTensorByteLength(lhs_t, &lb) == kTfLiteOk &&
          TfLiteEvalTensorByteLength(rhs_t, &rb) == kTfLiteOk &&
          TfLiteEvalTensorByteLength(out_t, &ob) == kTfLiteOk) {
        if (!bp->adj_x && bp->adj_y) {
          bmm_pure_dma_in = true;
          if (DmaTrackIsCleanInDdr(lhs_t->data.raw, lb)) {
            g_npu_skip_a_clean = 1;
          }
          if (DmaTrackIsCleanInDdr(rhs_t->data.raw, rb)) {
            g_npu_skip_b_clean = 1;
          }
        } else if (!bp->adj_x && !bp->adj_y && use_opt &&
                   g_opt_aux_t0[i] >= 0) {
          const TfLiteEvalTensor* vraw_t =
              &subgraph_allocations_[subgraph_idx].tensors[g_opt_aux_t0[i]];
          g_npu_bmm_rhs_vraw = vraw_t->data.int8;
          DmaTrackOnCpuRead(vraw_t->data.raw, rb);
        }
        if (DmaTrackPrepareDmaOut(out_t->data.raw, ob)) {
          g_npu_skip_c_flush = 1;
        }
      }
    }

    TfLiteStatus invoke_status = registration->invoke(context_, node);

    g_npu_active_rows = 0;
    g_npu_seq_len = 0;
    g_npu_const_attn_row0 = 0;
    g_npu_const_attn_bmm = 0;
    g_npu_broadcast_row0 = 0;
    g_npu_skip_a_clean = 0;
    g_npu_skip_b_clean = 0;
    g_npu_skip_c_flush = 0;
    g_npu_bmm_rhs_vraw = nullptr;

    // Update DMA coherence tracker conservatively after every op
    const bool hw_dma_wrote = (g_npu_last_dma_write != 0);
    g_npu_last_dma_write = 0;
    if (fc_dma_out_valid && hw_dma_wrote) {
      DmaTrackOnDmaWrite(fc_out_ptr, fc_out_bytes);
      const int in0_idx = node->inputs->data[0];
      const TfLiteEvalTensor* in0_t =
          &subgraph_allocations_[subgraph_idx].tensors[in0_idx];
      size_t in_bytes = 0;
      if (mode == kOptNormal &&
          TfLiteEvalTensorByteLength(in0_t, &in_bytes) == kTfLiteOk) {
        DmaTrackRecordClean(in0_t->data.raw, in_bytes);
      }
    } else if (is_bmm && hw_dma_wrote) {
      if (!bmm_pure_dma_in && node->inputs != nullptr) {
        for (int k = 0; k < node->inputs->size; ++k) {
          const int tid = node->inputs->data[k];
          if (tid >= 0) {
            const TfLiteEvalTensor* tt =
                &subgraph_allocations_[subgraph_idx].tensors[tid];
            size_t tb = 0;
            if (TfLiteEvalTensorByteLength(tt, &tb) == kTfLiteOk) {
              DmaTrackOnCpuRead(tt->data.raw, tb);
            }
          }
        }
      }
      if (node->outputs != nullptr && node->outputs->size == 1) {
        const TfLiteEvalTensor* ot =
            &subgraph_allocations_[subgraph_idx].tensors[node->outputs->data[0]];
        size_t ob = 0;
        if (TfLiteEvalTensorByteLength(ot, &ob) == kTfLiteOk) {
          DmaTrackOnDmaWrite(ot->data.raw, ob);
        }
      }
    } else {
      // Any CPU op (including kOptBroadcastRow0 which writes rows 1..124 via CPU)
      if (node->inputs != nullptr) {
        for (int k = 0; k < node->inputs->size; ++k) {
          const int tid = node->inputs->data[k];
          if (tid >= 0) {
            const TfLiteEvalTensor* tt =
                &subgraph_allocations_[subgraph_idx].tensors[tid];
            size_t tb = 0;
            if (TfLiteEvalTensorByteLength(tt, &tb) == kTfLiteOk) {
              DmaTrackOnCpuRead(tt->data.raw, tb);
            }
          }
        }
      }
      if (node->outputs != nullptr) {
        for (int k = 0; k < node->outputs->size; ++k) {
          const int tid = node->outputs->data[k];
          if (tid >= 0) {
            const TfLiteEvalTensor* ot =
                &subgraph_allocations_[subgraph_idx].tensors[tid];
            size_t ob = 0;
            if (TfLiteEvalTensorByteLength(ot, &ob) == kTfLiteOk) {
              DmaTrackOnCpuWrite(ot->data.raw, ob);
            }
          }
        }
      }
    }

    allocator_->ResetTempAllocations();

    if (invoke_status == kTfLiteError) {
      MicroPrintf("Node %s (number %d) failed to invoke with status %d",
                  OpNameFromRegistration(registration), i, invoke_status);
      return kTfLiteError;
    } else if (invoke_status != kTfLiteOk) {
      return invoke_status;
    }
  }

  current_subgraph_index_ = previous_subgraph_idx;
  return kTfLiteOk;
}

TfLiteStatus MicroGraph::ResetVariableTensors() {
  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    const SubGraph* subgraph = (*subgraphs_)[subgraph_idx];
    for (size_t i = 0; i < subgraph->tensors()->size(); ++i) {
      auto* tensor = subgraph->tensors()->Get(i);
      if (tensor->is_variable()) {
        size_t buffer_size;
        TF_LITE_ENSURE_STATUS(TfLiteEvalTensorByteLength(
            &subgraph_allocations_[subgraph_idx].tensors[i], &buffer_size));

        int value = 0;
        if (tensor->type() == tflite::TensorType_INT8) {
          value = tensor->quantization()->zero_point()->Get(0);
        }
        memset(subgraph_allocations_[subgraph_idx].tensors[i].data.raw, value,
               buffer_size);
      }
    }
  }
  if (resource_variables_ != nullptr) {
    resource_variables_->ResetAll();
  }

  return kTfLiteOk;
}

int MicroGraph::NumSubgraphs() { return model_->subgraphs()->size(); }

void MicroGraph::SetSubgraphAllocations(
    SubgraphAllocations* subgraph_allocations) {
  subgraph_allocations_ = subgraph_allocations;
}

size_t MicroGraph::NumSubgraphInputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->inputs()->size();
}

TfLiteEvalTensor* MicroGraph::GetSubgraphInput(int subgraph_idx,
                                               int input_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->inputs()->Get(input_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

size_t MicroGraph::NumSubgraphOutputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->outputs()->size();
}

TfLiteEvalTensor* MicroGraph::GetSubgraphOutput(int subgraph_idx,
                                                int output_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->outputs()->Get(output_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

}  // namespace tflite
