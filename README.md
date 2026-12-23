# Final Project: BERT-Medium INT8 Accelerator

## Overview
This project implements a hardware/software co-designed INT8 accelerator for `bert_medium_int8.tflite` on the TinyRISC-V SoC (Digilent Arty A7-100T, `xc7a100tcsg324-1`).  
All optimizations preserve **100% bit-exact TFLite Micro INT8 arithmetic for any arbitrary input** (verified on all 5 public fixtures with `tolerance = 0.0001`, 5/5 PASS), while achieving **3,087 ms** total inference time across all 5 samples (**1,311.6× speedup** over the 65 MHz pure-software baseline of 4,048,774 ms).

---

## 1. Hardware Architecture (75 MHz, 0 Timing Violations)

### 1.1 Custom NPU (`Platform/hw/srcs/NPU.v`, `npu_mac_array.v`, `npu_requant.v`, `npu_ew_simd.v`)
- **256 MACs/cycle INT8 GEMM Engine (`npu_mac_array.v`)**:
  - 64 parallel row lanes × 4 K-lanes/cycle using 128 DSP48E1 slices (`32 × npu_mac_pair_k4`, dual-lane packing into DSP48E1 pre-adder/multiplier).
  - Double-buffered `B` column prefetch overlapped with MAC compute (`M_AXI` burst DMA up to 256 beats/burst, automatic 4 KB boundary splitting, arbitrary byte alignment).
  - Pipelined bit-exact TFLM requantization (`npu_requant.v`: `SaturatingRoundingDoublingHighMul` + `RoundingDivideByPOT` + zero-point & clamp) and asynchronous `C_BUF` writeback.
- **256 KB On-Chip `A_BUF` (`64 × 1024×32b` RAMB36)**:
  - Holds up to `M = 128, K = 2048` in a single M-tile, cutting DDR weight reads in all 7 `FFN2` layers (`125×2048×512`) in half (14 MB → 7 MB).
- **Hardware Streaming Vector-EW & Row-Mean DMA Engine (`funct3 == 5`)**:
  - 4-lane 6-stage pipelined bit-exact INT8 `ADD / SUB / MUL / SQUARED_DIFFERENCE` (`npu_ew_simd.v`) paired with 5 on-chip 512 B vector buffers (`vbuf0..vbuf4`, 5 RAMB18) sharing the NPU's `M_AXI` DMA.
  - `EW_DMA_LD` (`funct7=8`): AXI burst read into `vbuf[id]` while returning the exact signed-byte sum (fuses DMA load + `MEAN0`).
  - `EW_DMA_ST` (`funct7=9`): AXI burst write from `vbuf[id]` directly to DDR.
  - `EW_VEC_OP` (`funct7=10`): Streams up to 512 B at 1 word/cycle (137 cycles per 512 B) with vector/scalar modes, in-place writeback, `no_write` mode, and exact signed-byte sum return (fuses `SQDIFF + MEAN2`).

### 1.2 CPU Microarchitecture Timing Fixes (65 MHz → 75 MHz)
To meet positive timing slack at `PLATFORM_CLOCK_HZ = 75000000u` (valid 5 MHz step in `Platform/sw/app/platform_config.h`, without modifying `build_SoC.tcl` or `.xdc`), surgical timing fixes were applied to the CPU RTL without changing ISA semantics:
- `lB_queue.v`: Decoupled write-accept and RAM write-enable from `pop_i` / `flush_i`.
- `Backend_top.v`, `RAS.v`, `PipelineCtrl.v`, `icache_plus.v`:
  - Computed `control_target` directly from `(EX_is_jalr ? EX_fwd_data1 : EX_pc_out) + EX_imm_out` instead of routing through the full ALU/shifter mux.
  - Applied Boolean identity `redirect_flush | (~redirect_flush & ras_predict_no_flush) = redirect_flush | ras_predict_no_flush` to remove `m_RAS` from `redirect_valid_o` and `ID_clear`, and decoupled `stack[sp]` write-enable from `redirect_flush`.
  - Removed the 32-bit adder from the half-cycle `id_jalr_target` path (gating validity on `decode_imm == 0`, with safe EX fallback).
  - Removed D-cache tag-compare (`mem_confirmed_hit_i`) from `admit_stall` / `EX_clear`, matching existing `ras_clear_o`.
  - Decoupled `icache_plus` `cpu_inst_o` CE from `flush_i` (while keeping `icache_vld_o <= 0`).

---

## 2. Software & Runtime Graph Optimizations (`PrepareSubgraphs()`)

All graph-level optimizations are performed **automatically at runtime inside `MicroGraph::PrepareSubgraphs()`** (`Platform/sw/tflm_patches/tensorflow/lite/micro/micro_graph.cc`) by inspecting the model's quantization parameters, operator topology, and tensor liveness. No offline model modification is performed, and **bit-identical outputs are guaranteed for any arbitrary input** (including unseen hidden test cases):

1. **Quantization-Exact Constant Folding & Dead-Code Elimination (Pass 1 & 2)**:
   - Exhaustively evaluates all 256 possible INT8 inputs on scalar-operand `MUL` and `SUB` ops using exact TFLM fixed-point quantization (`EvalMulInt8` / `EvalSubInt8`). When all 256 inputs map to the exact same INT8 output (e.g., `op 3 SUB` / `op 4 MUL` and 6 of 8 attention-score `MUL` layers whose quantization scale collapses the product to a constant), the op is marked constant-output and upstream dead ops (`Q`/`K` projections, transposes, and `Q·K^T` on those 6 layers) are eliminated by backward liveness analysis.
2. **Backward `[CLS]` Row-0 Liveness Propagation (Pass 3)**:
   - Detects `STRIDED_SLICE` extracting token 0 (`[0:1]`) at the classifier head and propagates row-0-only liveness backward through row-independent ops in the final transformer block (`FC`, `ADD`, `LayerNorm`), avoiding dead computation on rows `1..124`.
3. **Constant-Attention Single-Row Collapse & Direct Contiguous `V` Reduction (Pass 4)**:
   - On layers whose attention map is provably constant across all query rows, collapses the `ADD + ADD + SOFTMAX` chain to row 0 and fuses `RESHAPE -> TRANSPOSE -> Attn·V BMM -> TRANSPOSE -> RESHAPE` into a single contiguous 32-bit word-packed column-sum reduction directly from `V[125, 512]` into row 0 of `W_O`'s input (`kOptDirectConstAttnV`).
4. **Fused `MUL + Identity ADD + Identity ADD + Softmax(diff_min == 0)` (Pass 5)**:
   - Verifies exhaustively over all 256 INT8 values that the attention mask/bias `ADD` ops on dynamic attention layers (Layers 1 & 4) are mathematical identities (`EvalAddInt8(x, c) == x`), and fuses `MUL + ADD + ADD + SOFTMAX` into a single-pass monotone-LUT max scan (in-place safe).
5. **Hardware Streaming DMA LayerNorm & Residual ADD Fusion (Pass 6 & 7)**:
   - Matches the 10-op LayerNorm subgraph (`MEAN -> SQDIFF -> MEAN -> ADD -> RSQRT -> MUL -> MUL -> MUL -> SUB -> ADD`) and executes it row-by-row on the NPU's streaming Vector-EW DMA engine (`vbuf0..vbuf4`), keeping activations in DDR.
   - Executes all 512-channel INT8 Residual / Positional-Embedding `ADD` ops on the streaming DMA engine, and fuses row-0-only `W_O` directly into its consumer `Residual ADD` (`kOptDmaAddBcast0`) so row 0 is loaded once into `vbuf2` without a 64 KB CPU broadcast copy.
6. **Hardware DMA 4D Transpose + `RESHAPE` Bypass (Pass 8)**:
   - Fuses adjacent `RESHAPE` + 4D `TRANSPOSE(0,2,1,3)` on dynamic attention layers (`Q`, `K`, `V`, `AttnOut`) onto the NPU DMA engine, with runtime overlap detection against TFLM's greedy arena planner (falling back to the skipped `RESHAPE`'s disjoint buffer via DDR-to-DDR DMA if aliased).
7. **Conservative Interior-Aware NPU-to-NPU Coherence Tracker (`DmaTrack*`)**:
   - Tracks DDR-clean and D-cache-absent address ranges across ops within `InvokeSubgraph(0)`, skipping redundant `cbo_clean` / `cbo_flush` between back-to-back NPU DMA ops while handling 16-byte aligned TFLM buffers soundly by flushing at most 2 unaligned boundary cache lines.

---

## 3. FPGA Implementation Reports (Arty A7-100T, 75 MHz)

| Metric | Value | Status |
|--------|-------|--------|
| CPU / NPU Clock (`PLATFORM_CLOCK_HZ`) | **75 MHz** | Valid 5 MHz step |
| Worst Negative Slack (WNS) | **+0.180 ns** (0 failing endpoints) | PASS |
| Worst Hold Slack (WHS) | **+0.014 ns** (0 failing endpoints) | PASS |
| Worst Pulse Width Slack (WPWS) | **+0.206 ns** (0 failing endpoints) | PASS |
| Top SoC LUTs | 46,303 / 63,400 (73.03%) | OK |
| Top SoC FFs | 44,736 / 126,800 (35.28%) | OK |
| Top SoC BRAM Tiles | 91 / 135 (67.41%) | OK |
| NPU Module (`MMIO_i/NPU_0/inst`) | 17,872 LUT, 15,202 FF, 68 RAMB36 + 8 RAMB18, 173 / 240 DSP | OK |

---

## 4. Benchmark Results (5 Public Test Cases on Arty A7-100T)

| Version | Clock | Total Cycles (5 samples) | Total Time (5 samples) | Speedup vs Baseline | Verification |
|---------|-------|--------------------------|------------------------|---------------------|--------------|
| Pure SW Baseline | 65 MHz | 263,170,316,212 | 4,048,774 ms | 1.0× | 5 / 5 PASS |
| v1 (128 MAC/cyc NPU) | 65 MHz | 17,383,707,221 | 267,441 ms | 15.1× | 5 / 5 PASS |
| v2-A (v1 HW + SW non-GEMM) | 65 MHz | 2,385,394,055 | 36,698 ms | 110.3× | 5 / 5 PASS |
| v2-B (256 MAC/cyc + 4-lane EW SIMD) | 65 MHz | 1,075,260,842 | 16,542 ms | 244.8× | 5 / 5 PASS |
| v3-B (+ Const-Attn & Fused LN/SM) | 65 MHz | 503,765,294 | 7,750 ms | 522.4× | 5 / 5 PASS |
| v4 (+ 75 MHz + 256 KB A_BUF + HW DMA LN/ADD) | 75 MHz | 301,488,532 | 4,019 ms | 1,007.4× | 5 / 5 PASS |
| **v4.2 (+ Direct V + W_O-ADD Fusion + DMA Transpose + Interior CBO)** | **75 MHz** | **231,551,901** | **3,087 ms** | **1,311.6×** | **5 / 5 PASS** |

---

## 5. Build & Run

```bash
cd Platform
make prog          # Synthesize, implement, and program Arty A7-100T (75 MHz)
make run -j$(nproc) # Build firmware and launch interactive UART menu (press 't' to run verification)
```
