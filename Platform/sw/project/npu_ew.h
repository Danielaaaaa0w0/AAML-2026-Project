#ifndef PLATFORM_SW_PROJECT_NPU_EW_H_
#define PLATFORM_SW_PROJECT_NPU_EW_H_

#include <stddef.h>
#include <stdint.h>
#include "cfu.h"

extern volatile int g_npu_active_rows;
extern volatile int g_npu_seq_len;
extern volatile int g_npu_const_attn_row0;
extern volatile int g_npu_const_attn_bmm;
extern volatile int g_npu_broadcast_row0;
extern volatile int g_npu_skip_a_clean;
extern volatile int g_npu_skip_b_clean;
extern volatile int g_npu_skip_c_flush;
extern volatile int g_npu_last_dma_write;
extern const int8_t* g_npu_bmm_rhs_vraw;

static inline int npu_eff_rows(int total_rows) {
  const int lim = g_npu_active_rows;
  return (lim > 0 && lim < total_rows) ? lim : total_rows;
}

void npu_dcache_clean_range(const void* ptr, size_t bytes);
void npu_dcache_flush_range(void* ptr, size_t bytes);
void npu_dcache_flush_line(void* addr);

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)

static inline void npu_ew_cfg_off(int32_t off1, int32_t off2, int32_t out_off,
                                  int32_t act_min, int32_t act_max) {
  uint32_t rs1 =
      (static_cast<uint32_t>(static_cast<uint16_t>(off2)) << 16) |
      static_cast<uint32_t>(static_cast<uint16_t>(off1));
  uint32_t rs2 =
      (static_cast<uint32_t>(static_cast<uint8_t>(act_max)) << 24) |
      (static_cast<uint32_t>(static_cast<uint8_t>(act_min)) << 16) |
      static_cast<uint32_t>(static_cast<uint16_t>(out_off));
  cfu_op5_hw(0, rs1, rs2);
}

static inline void npu_ew_cfg_in1(int32_t in1_mult, int in1_shift, int lshift) {
  uint32_t rs2 = (static_cast<uint32_t>(lshift & 0x1F) << 16) |
                 static_cast<uint32_t>((-in1_shift) & 0x1F);
  cfu_op5_hw(1, static_cast<uint32_t>(in1_mult), rs2);
}

static inline void npu_ew_cfg_in2(int32_t in2_mult, int in2_shift) {
  cfu_op5_hw(2, static_cast<uint32_t>(in2_mult),
             static_cast<uint32_t>((-in2_shift) & 0x1F));
}

static inline void npu_ew_cfg_out(int32_t out_mult, int out_shift) {
  cfu_op5_hw(3, static_cast<uint32_t>(out_mult),
             static_cast<uint32_t>(out_shift));
}

static inline uint32_t npu_ew_add4(uint32_t a4, uint32_t b4) {
  return cfu_op5_hw(4, a4, b4);
}

static inline uint32_t npu_ew_sub4(uint32_t a4, uint32_t b4) {
  return cfu_op5_hw(5, a4, b4);
}

static inline uint32_t npu_ew_mul4(uint32_t a4, uint32_t b4) {
  return cfu_op5_hw(6, a4, b4);
}

static inline uint32_t npu_ew_sqdiff4(uint32_t a4, uint32_t b4) {
  return cfu_op5_hw(7, a4, b4);
}

// v4 Streaming Vector-EW DMA & 1-word/cycle SIMD instructions
// EW_DMA_LD: loads `words` (1..128) 32-bit words into vbuf[buf_id] (0..4)
// and returns exact signed-byte sum of all 4*words bytes.
static inline int32_t npu_ew_dma_ld(int buf_id, const void* addr, int words) {
  uint32_t rs2 = (static_cast<uint32_t>(buf_id & 7) << 16) |
                 static_cast<uint32_t>(words & 0xFF);
  return static_cast<int32_t>(
      cfu_op5_hw(8, reinterpret_cast<uintptr_t>(addr), rs2));
}

// EW_DMA_ST: stores `words` (1..128) 32-bit words from vbuf[buf_id] to 4B-aligned addr.
static inline void npu_ew_dma_st(int buf_id, void* addr, int words) {
  uint32_t rs2 = (static_cast<uint32_t>(buf_id & 7) << 16) |
                 static_cast<uint32_t>(words & 0xFF);
  cfu_op5_hw(9, reinterpret_cast<uintptr_t>(addr), rs2);
}

// EW_VEC_OP: streams `words` (1..128) through 4-lane EW SIMD at 1 word/cycle.
// op: 0=ADD, 1=SUB, 2=MUL, 3=SQDIFF
// smode: 0=vec1 op vec2, 1=scalar op vec2, 2=vec1 op scalar
// Returns exact signed-byte sum of all 4*words output bytes.
static inline int32_t npu_ew_vec_op(int op, int dst_id, int src1_id,
                                    int src2_id, int smode, int8_t scalar,
                                    bool no_write, int words) {
  uint32_t cmd =
      (static_cast<uint32_t>(static_cast<uint8_t>(scalar)) << 24) |
      (static_cast<uint32_t>(smode & 3) << 22) |
      (static_cast<uint32_t>(op & 3) << 20) |
      (static_cast<uint32_t>(no_write ? 1u : 0u) << 19) |
      (static_cast<uint32_t>(dst_id & 7) << 16) |
      (static_cast<uint32_t>(src2_id & 7) << 13) |
      (static_cast<uint32_t>(src1_id & 7) << 10) |
      static_cast<uint32_t>(words & 0x3FF);
  return static_cast<int32_t>(cfu_op5_hw(10, cmd, 0u));
}

// v5 Wire-Speed 512-Channel Column-Sum & Overlapped Async Vector Store
// EW_COL_SUM: streams rows x (4*words_per_row) bytes from 4B-aligned addr
// and accumulates 4*words_per_row exact signed int16 column sums in CSUM_RAM.
static inline uint32_t npu_ew_col_sum(const void* addr, int rows,
                                      int words_per_row) {
  uint32_t rs2 = (static_cast<uint32_t>(rows & 0xFF) << 8) |
                 static_cast<uint32_t>(words_per_row & 0xFF);
  return cfu_op5_hw(11, reinterpret_cast<uintptr_t>(addr), rs2);
}

// EW_CSUM_RD: reads pair_idx (0..255) -> {int16 sum[2*p+1], int16 sum[2*p]}.
static inline uint32_t npu_ew_csum_rd(int pair_idx) {
  return cfu_op5_hw(12, static_cast<uint32_t>(pair_idx & 0xFF), 0u);
}

// EW_DMA_ST_ASYNC: non-blocking burst store from vbuf[buf_id] to 4B-aligned addr.
// Overlaps with subsequent EW_DMA_LD / EW_VEC_OP on other vbuf banks.
static inline void npu_ew_dma_st_async(int buf_id, void* addr, int words) {
  uint32_t rs2 = (static_cast<uint32_t>(buf_id & 7) << 16) |
                 static_cast<uint32_t>(words & 0xFF);
  cfu_op5_hw(13, reinterpret_cast<uintptr_t>(addr), rs2);
}

// EW_WAIT_WB: waits for all in-flight async writebacks + AXI BVALID.
static inline uint32_t npu_ew_wait_wb() { return cfu_op5_hw(14, 0u, 0u); }

#endif  // defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)

#endif  // PLATFORM_SW_PROJECT_NPU_EW_H_
