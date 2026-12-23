#ifndef PLATFORM_SW_PROJECT_FAST_QUANT_H_
#define PLATFORM_SW_PROJECT_FAST_QUANT_H_

#include <stddef.h>
#include <stdint.h>

// Bit-exact match to gemmlowp::SaturatingRoundingDoublingHighMul(a, b) for b >= 0.
static inline int32_t fast_srdhm_pos_b(int32_t a, int32_t b) {
  return static_cast<int32_t>(
      (static_cast<int64_t>(a) * static_cast<int64_t>(b) + (1ll << 30)) >> 31);
}

// Bit-exact match to gemmlowp::RoundingDivideByPOT(x, exponent) for 0 <= exponent <= 31.
static inline int32_t fast_rdbpot(int32_t x, int exponent) {
  if (exponent == 0) return x;
  const int32_t mask = static_cast<int32_t>((1u << exponent) - 1u);
  const int32_t remainder = x & mask;
  const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

static inline int32_t fast_lshift_i32(int32_t x, int shift) {
  return static_cast<int32_t>(static_cast<uint32_t>(x) << shift);
}

static inline int32_t fast_mul_quant_le1(int32_t x, int32_t mult, int shift) {
  return fast_rdbpot(fast_srdhm_pos_b(x, mult), -shift);
}

static inline int32_t fast_mul_quant(int32_t x, int32_t mult, int shift) {
  if (shift > 0) {
    return fast_srdhm_pos_b(
        static_cast<int32_t>(static_cast<uint32_t>(x) << shift), mult);
  }
  return fast_rdbpot(fast_srdhm_pos_b(x, mult), -shift);
}

static inline int8_t fast_clamp_i8(int32_t v, int32_t lo, int32_t hi) {
  if (v < lo) return static_cast<int8_t>(lo);
  if (v > hi) return static_cast<int8_t>(hi);
  return static_cast<int8_t>(v);
}

// 32-bit word-accelerated memcpy (avoids -fno-builtin newlib byte loop overhead)
static inline void fast_memcpy(void* dst, const void* src, size_t n) {
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* s = static_cast<const uint8_t*>(src);
  if (((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(s)) & 3u) == 0u) {
    uint32_t* dw = reinterpret_cast<uint32_t*>(d);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(s);
    size_t nw = n >> 2;
    while (nw >= 4) {
      dw[0] = sw[0];
      dw[1] = sw[1];
      dw[2] = sw[2];
      dw[3] = sw[3];
      dw += 4;
      sw += 4;
      nw -= 4;
    }
    while (nw > 0) {
      *dw++ = *sw++;
      --nw;
    }
    d = reinterpret_cast<uint8_t*>(dw);
    s = reinterpret_cast<const uint8_t*>(sw);
    n &= 3u;
  }
  while (n > 0) {
    *d++ = *s++;
    --n;
  }
}

// 32-bit word-accelerated memset
static inline void fast_memset(void* dst, uint8_t val, size_t n) {
  uint8_t* d = static_cast<uint8_t*>(dst);
  if (n >= 16) {
    while ((reinterpret_cast<uintptr_t>(d) & 3u) != 0u) {
      *d++ = val;
      --n;
    }
    const uint32_t w = static_cast<uint32_t>(val) * 0x01010101u;
    uint32_t* dw = reinterpret_cast<uint32_t*>(d);
    size_t nw = n >> 2;
    while (nw >= 4) {
      dw[0] = w;
      dw[1] = w;
      dw[2] = w;
      dw[3] = w;
      dw += 4;
      nw -= 4;
    }
    while (nw > 0) {
      *dw++ = w;
      --nw;
    }
    d = reinterpret_cast<uint8_t*>(dw);
    n &= 3u;
  }
  while (n > 0) {
    *d++ = val;
    --n;
  }
}

#endif  // PLATFORM_SW_PROJECT_FAST_QUANT_H_
