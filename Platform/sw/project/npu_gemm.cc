#include "npu_gemm.h"
#include "npu_ew.h"

#include <stddef.h>
#include <stdint.h>

#include "cbo.h"
#include "cfu.h"

volatile int g_npu_active_rows = 0;
volatile int g_npu_seq_len = 0;
volatile int g_npu_const_attn_row0 = 0;
volatile int g_npu_const_attn_bmm = 0;
volatile int g_npu_broadcast_row0 = 0;
volatile int g_npu_skip_a_clean = 0;
volatile int g_npu_skip_b_clean = 0;
volatile int g_npu_skip_c_flush = 0;
volatile int g_npu_last_dma_write = 0;
const int8_t* g_npu_bmm_rhs_vraw = nullptr;

namespace {

constexpr uintptr_t kCacheLineBytes = 32u;
constexpr uintptr_t kCacheLineMask = ~(kCacheLineBytes - 1u);

static inline void dcache_clean_range(const void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return;
  uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & kCacheLineMask;
  uintptr_t end =
      (reinterpret_cast<uintptr_t>(ptr) + bytes - 1u) & kCacheLineMask;
  for (uintptr_t addr = start; addr <= end; addr += kCacheLineBytes) {
    cbo_clean(reinterpret_cast<const void*>(addr));
  }
}

static inline void dcache_flush_range(void* ptr, size_t bytes) {
  if (bytes == 0 || ptr == nullptr) return;
  uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & kCacheLineMask;
  uintptr_t end =
      (reinterpret_cast<uintptr_t>(ptr) + bytes - 1u) & kCacheLineMask;
  for (uintptr_t addr = start; addr <= end; addr += kCacheLineBytes) {
    cbo_clean(reinterpret_cast<const void*>(addr));
    cbo_invalidate(reinterpret_cast<const void*>(addr));
  }
}

static inline uint32_t npu_cfg_dims(int mt, int nt, int K) {
  uint32_t rs1 = (static_cast<uint32_t>(nt) << 16) | static_cast<uint32_t>(mt);
  return cfu_op6_hw(0, rs1, static_cast<uint32_t>(K));
}

static inline uint32_t npu_cfg_zp(int32_t zpA, int32_t zpB, int32_t zpOut,
                                  int32_t act_min, int32_t act_max) {
  uint32_t rs1 =
      (static_cast<uint32_t>(static_cast<uint16_t>(zpB)) << 16) |
      static_cast<uint32_t>(static_cast<uint16_t>(zpA));
  uint32_t rs2 =
      (static_cast<uint32_t>(static_cast<uint8_t>(act_max)) << 24) |
      (static_cast<uint32_t>(static_cast<uint8_t>(act_min)) << 16) |
      static_cast<uint32_t>(static_cast<uint16_t>(zpOut));
  return cfu_op6_hw(1, rs1, rs2);
}

static inline uint32_t npu_cfg_quant(int32_t mult, int shift) {
  return cfu_op6_hw(2, static_cast<uint32_t>(mult),
                    static_cast<uint32_t>(shift));
}

static inline uint32_t npu_cfg_strides(int a_stride, int b_stride) {
  return cfu_op6_hw(3, static_cast<uint32_t>(a_stride),
                    static_cast<uint32_t>(b_stride));
}

static inline uint32_t npu_cfg_c_stride(int c_stride) {
  return cfu_op6_hw(7, static_cast<uint32_t>(c_stride), 0u);
}

static inline uint32_t npu_load_a(const int8_t* a_ptr) {
  return cfu_op6_hw(4, reinterpret_cast<uintptr_t>(a_ptr), 0u);
}

static inline uint32_t npu_load_bias(const int32_t* bias_ptr) {
  return cfu_op6_hw(5, reinterpret_cast<uintptr_t>(bias_ptr), 0u);
}

static inline uint32_t npu_run_store(const int8_t* b_ptr, int8_t* c_ptr) {
  return cfu_op6_hw(6, reinterpret_cast<uintptr_t>(b_ptr),
                    reinterpret_cast<uintptr_t>(c_ptr));
}

static inline uint32_t npu_run_async_store(const int8_t* b_ptr, int8_t* c_ptr) {
  return cfu_op6_hw(9, reinterpret_cast<uintptr_t>(b_ptr),
                    reinterpret_cast<uintptr_t>(c_ptr));
}

static inline uint32_t npu_gemm_wait_wb() { return cfu_op6_hw(10, 0u, 0u); }

}  // namespace

void npu_dcache_clean_range(const void* ptr, size_t bytes) {
  dcache_clean_range(ptr, bytes);
}

void npu_dcache_flush_range(void* ptr, size_t bytes) {
  dcache_flush_range(ptr, bytes);
}

void npu_dcache_flush_line(void* addr) {
  void* line =
      reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(addr) & kCacheLineMask);
  cbo_clean(line);
  cbo_invalidate(line);
}

void npu_gemm_int8(
    int M, int N, int K,
    const int8_t* a_data, int a_stride,
    const int8_t* b_data, int b_stride, bool b_is_const,
    const int32_t* bias_data,
    int8_t* c_data, int c_stride,
    int32_t zpA, int32_t zpB, int32_t zpOut,
    int32_t output_multiplier, int output_shift,
    int32_t act_min, int32_t act_max) {
  if (M <= 0 || N <= 0 || K <= 0) return;

  // Ensure DDR has latest CPU writes for dynamic input matrices and bias,
  // and evict C lines (clean+invalidate preserves unaligned neighbor bytes).
  if (!g_npu_skip_a_clean) {
    const size_t a_span =
        static_cast<size_t>(M - 1) * static_cast<size_t>(a_stride) +
        static_cast<size_t>(K);
    dcache_clean_range(a_data, a_span);
  }

  if (!b_is_const && !g_npu_skip_b_clean) {
    const size_t b_span =
        static_cast<size_t>(N - 1) * static_cast<size_t>(b_stride) +
        static_cast<size_t>(K);
    dcache_clean_range(b_data, b_span);
  }

  if (bias_data != nullptr && !b_is_const) {
    dcache_clean_range(bias_data, static_cast<size_t>(N) * sizeof(int32_t));
  }

  if (!g_npu_skip_c_flush) {
    const size_t c_span =
        static_cast<size_t>(M - 1) * static_cast<size_t>(c_stride) +
        static_cast<size_t>(N);
    dcache_flush_range(c_data, c_span);
  }

  // Layer-wide quantization parameters
  npu_cfg_zp(zpA, zpB, zpOut, act_min, act_max);
  npu_cfg_quant(output_multiplier, output_shift);

  const int k_words = (K + 3) >> 2;
  int max_groups = 1024 / k_words;
  if (max_groups > 2) max_groups = 2;
  if (max_groups < 1) max_groups = 1;
  const int m_tile_max = max_groups * 64;

  for (int m0 = 0; m0 < M; m0 += m_tile_max) {
    int mt = M - m0;
    if (mt > m_tile_max) mt = m_tile_max;

    int max_n_words = 4096 / mt;
    if (max_n_words > 64) max_n_words = 64;
    if (max_n_words < 1) max_n_words = 1;
    const int n_tile_max = max_n_words * 4;

    int first_nt = N;
    if (first_nt > n_tile_max) first_nt = n_tile_max;

    // Configure dimensions & strides and load A tile once into A_BUF
    npu_cfg_dims(mt, first_nt, K);
    npu_cfg_strides(a_stride, b_stride);
    npu_cfg_c_stride(c_stride);
    npu_load_a(a_data + static_cast<size_t>(m0) * static_cast<size_t>(a_stride));

    int cur_nt = first_nt;
    for (int n0 = 0; n0 < N; n0 += n_tile_max) {
      int nt = N - n0;
      if (nt > n_tile_max) nt = n_tile_max;

      if (nt != cur_nt) {
        npu_cfg_dims(mt, nt, K);
        npu_cfg_strides(a_stride, b_stride);
        npu_cfg_c_stride(c_stride);
        cur_nt = nt;
      }

      if (bias_data != nullptr) {
        npu_load_bias(bias_data + n0);
      } else {
        npu_load_bias(nullptr);
      }

      const int8_t* b_tile =
          b_data + static_cast<size_t>(n0) * static_cast<size_t>(b_stride);
      int8_t* c_tile =
          c_data + static_cast<size_t>(m0) * static_cast<size_t>(c_stride) + n0;
      if (n0 + n_tile_max < N) {
        // Overlap C_BUF writeback with next N-tile's BIAS + B DMA + MAC compute
        npu_run_async_store(b_tile, c_tile);
      } else {
        // Final N-tile blocks until all AXI writebacks + BVALID commit to DDR
        npu_run_store(b_tile, c_tile);
      }
    }
  }
  g_npu_last_dma_write = 1;
}
