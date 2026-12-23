# BERT-Medium INT8 Accelerator (NYCU AAML 2026 Final Project)

Hardware-software co-designed INT8 accelerator for `bert_medium_int8.tflite` on the TinyRISC-V SoC (Digilent Arty A7-100T, `xc7a100tcsg324-1`, 75 MHz).

## Quick Start

```bash
cd Platform
make prog            # Synthesize, implement, and program Arty A7-100T (75 MHz)
make run -j$(nproc)  # Build firmware and open UART menu (press 't' to run verification)
```

## Architecture Overview

- **NPU GEMM Engine** (`Platform/hw/srcs/NPU.v`, `npu_mac_array.v`, `npu_requant.v`)
  - 256 MACs/cycle INT8 array (64 rows × 4 K-lanes) using 128 dual-row packed DSP48E1 slices.
  - 256 KiB 64-bank `A_BUF` with automatic contiguous DMA loading and 2-deep pipelined AXI4 reads.
  - Double-buffered `B_BUF` prefetch, 6-stage pipelined TFLM double-rounding requantizer, and double-buffered `C_OUT_BUF` (32 KiB, 8 BRAM36 equivalent) with 4-outstanding async AXI4 writeback.
- **NPU Elementwise SIMD & Streaming DMA** (`Platform/hw/srcs/NPU.v`, `npu_ew_simd.v`)
  - 7-stage pipelined 4-lane INT8 SIMD unit (`ADD`, `SUB`, `MUL`, `SQUARED_DIFFERENCE`).
  - Five 512 B on-chip vector buffers (`vbuf0..vbuf4`) with non-blocking `EW_DMA_ST_ASYNC` writeback.
  - Wire-speed 512-channel `EW_COL_SUM` reduction engine (`CSUM_RAM`).
- **75 MHz Timing Closure** (`Platform/sw/app/platform_config.h`, `Platform/hw/srcs/sources_1/imports/`)
  - `PLATFORM_CLOCK_HZ = 75000000u` (5 MHz step) with CPU pipeline and D-cache timing refinements (`Backend_top.v`, `MEM.v`, `PipelineCtrl.v`, `RAS.v`, `data_block32B.v`, `dcache_pro.v`, `icache_plus.v`, `lB_queue.v`).
- **Software Drivers & TFLM Patches** (`Platform/sw/project/`, `Platform/sw/tflm_patches/`)
  - NPU GEMM and EW drivers (`npu_gemm.cc`, `npu_gemm.h`, `npu_ew.h`, `fast_quant.h`) wired into `fully_connected.h`, `batch_matmul.h`, `batch_matmul.cc`, `add.h`, `sub.h`, `mul.h`, `reduce.h`, `softmax.h`, `transpose.h`, `elementwise.cc`, `reshape.cc`, `squared_difference.cc`, and `micro_graph.cc`.

## Runtime Optimizations in `PrepareSubgraphs()`

All graph-level analyses and lookup tables are built at runtime in `MicroGraph::PrepareSubgraphs()` (`Platform/sw/tflm_patches/tensorflow/lite/micro/micro_graph.cc`, `AnalyzeSubgraph0()`) by inspecting model topology and quantization parameters, with arena liveness verified once after `FinishModelAllocation()` (`VerifyArenaLivenessOnce()`):

1. **Constant-Output Detection & Dead-Code Elimination**: Exhaustively evaluates all 256 INT8 inputs on scalar-operand `MUL` and `SUB` ops, folding provably constant outputs and skipping dead upstream ops on constant-attention layers.
2. **`[CLS]` Row-0 Liveness Propagation**: Detects the constant-index `STRIDED_SLICE` extracting token 0 and restricts row-independent ops in the final Transformer block to row 0.
3. **Constant-Attention Row-0 Collapse & Direct `V` Reduction**: Collapses `ADD + ADD + SOFTMAX` to row 0 when upstream scores are constant and `ADD` operands broadcast across heads and query rows, and replaces the surrounding `RESHAPE/TRANSPOSE/BMM` chain with hardware `EW_COL_SUM` (`RunDirectConstAttnV`).
4. **Fused Attention Scaling + Softmax**: Verifies constant identity `ADD` ops on dynamic attention layers and precomputes `SmPrecomp` LUTs (`mul_lut`, `lo_for_val`, `val_for_cnt`) for a single-pass overlap-safe scan (`RunFusedAttnMulSoftmax`).
5. **Fused Hardware Streaming LayerNorm**: Fuses each 10-op LayerNorm block onto the NPU vector-DMA engine (`vbuf0..vbuf4`), precomputing exact 255-threshold integer tables for both `MEAN` ops and a domain-checked `var_to_inv_std[256]` table (`LnPrecomp`) to remove soft-float `MEAN` and `RSQRT` calls inside fused LayerNorm execution.
6. **Hardware Streaming DMA `ADD` & `W_O` Broadcast Fusion**: Offloads 512-channel INT8 `ADD` ops to NPU vector DMA (`RunDmaAdd`) and folds row-0 `W_O` outputs directly into their consumer residual `ADD`.
7. **DMA 4D Transpose & Single-Pass `V` Transpose Fusion**: Offloads `RESHAPE + TRANSPOSE(0,2,1,3)` to 4-bank ping-pong DMA (`RunDmaTrans4D`) and fuses the two-step `V` transpose on dynamic attention layers into a single pass in `batch_matmul.cc`.
8. **Hardware DMA Embedding `GATHER`**: Streams bounds-checked INT8 embedding rows DDR-to-DDR via 2-bank ping-pong DMA (`RunDmaGather`).
9. **DMA Coherence Tracker (`DmaCleanRange`)**: Tracks DDR-clean ranges and 32-byte-aligned D-cache-absent interiors across consecutive NPU DMA ops to avoid redundant cache maintenance.

## Evaluation Summary (Arty A7-100T, 75 MHz)

| Metric | Value |
| :--- | :--- |
| Clock Frequency (`PLATFORM_CLOCK_HZ`) | 75 MHz |
| On-Board Functional Verification | 5/5 PASS (tolerance `0.000100`) |
| Total Cycles (5 samples) | 165,772,148 cycles |
| Total Execution Time (`cycles / 75 MHz`) | 2,210 ms (`2,210.295 ms` exact) |
| Speedup vs 65 MHz Pure-SW Baseline (`4,048,774 ms`) | 1,831.8× (`cycles / freq`) |
| Overall Post-Route Timing (`75 MHz` design) | `WNS +0.080 ns`, `WHS +0.014 ns`, `WPWS +0.206 ns` (0 failing) |
| Top SoC Utilization | 46,700 LUT (73.66%), 45,363 FF (35.78%), 96/135 BRAM (71.11%), 178/240 DSP (74.17%) |
| NPU Utilization (`MMIO_i/NPU_0/inst`) | 18,285 LUT, 15,777 FF, 73 RAMB36 + 8 RAMB18 (57.04% BRAM), 174/240 DSP |
| x86 Differential Verification (vs upstream TFLM, UBSan) | 16/16 exact float32 bit match (5 public + 11 edge cases), 0 UBSan errors |
