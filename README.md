# Final Project: BERT-Medium INT8 Accelerator

Hardware-software co-designed INT8 accelerator for `bert_medium_int8.tflite` on the TinyRISC-V SoC (Digilent Arty A7-100T, `xc7a100tcsg324-1`). All optimizations preserve bit-exact TFLite Micro INT8 arithmetic for any arbitrary input, achieving **2,219 ms** across all 5 test samples at **75 MHz** (**1,824.6× speedup** over the 65 MHz pure-software baseline of 4,048,774 ms, **5/5 PASS**, 0 timing violations).

Detailed tutorial reports covering the full hardware architecture, software drivers, mathematical derivations, and timing closure are available in:
- Chinese report: [`docs/optimization_report_zh.md`](docs/optimization_report_zh.md)
- English report: [`docs/optimization_report_en.md`](docs/optimization_report_en.md)

## Quick Start

```bash
cd Platform
make prog            # Synthesize, implement, and program Arty A7-100T (75 MHz)
make run -j$(nproc)  # Build firmware and open the interactive UART menu (press 't' to run verification)
```

## Runtime Optimizations in `PrepareSubgraphs()`

Per course guidelines, all graph-level and precomputation optimizations executed inside `MicroGraph::PrepareSubgraphs()` (`Platform/sw/tflm_patches/tensorflow/lite/micro/micro_graph.cc`, `AnalyzeSubgraph0()`) are listed below. Every optimization inspects the model topology and quantization parameters at runtime and produces bit-identical outputs for any arbitrary input:

1. **Constant-Output Detection & Dead-Code Elimination (Pass 1 & 2)**: Exhaustively evaluates all 256 INT8 inputs on scalar-operand `MUL` and `SUB` ops with exact TFLM fixed-point math (`EvalMulInt8`, `EvalSubInt8`), folding provably constant outputs and eliminating dead upstream ops (`Q`, `K`, and `Q·K^T` on the 6 constant-attention layers).
2. **Backward `[CLS]` Row-0 Liveness Propagation (Pass 3)**: Detects the constant-index `STRIDED_SLICE` extracting token 0 (`[0:1]`) before the pooler and restricts row-independent ops in the final Transformer block to row 0.
3. **Constant-Attention Single-Row Collapse & Direct `V -> W_O` Reduction (Pass 4)**: Collapses `ADD + ADD + SOFTMAX` to row 0 on constant-attention layers and bypasses `RESHAPE -> TRANSPOSE -> BMM -> TRANSPOSE -> RESHAPE` via hardware wire-speed 512-channel `EW_COL_SUM` (`RunDirectConstAttnV`).
4. **Fused Attention Scaling + Softmax with Precomputed LUTs (Pass 5)**: Verifies identity `ADD` ops across all 256 INT8 inputs on dynamic attention layers (Layers 1 and 4), precomputes `SmPrecomp` (`mul_lut`, `lo_for_val`, `val_for_cnt`) in `PrepareSubgraphs()`, and runs an in-place-safe 4-byte word scan (`RunFusedAttnMulSoftmax`).
5. **Fused Hardware Streaming LayerNorm with Zero-Float Precomputed Tables (Pass 6)**: Fuses each 10-op LayerNorm block onto the NPU's streaming vector-DMA engine (`vbuf0..vbuf4`, `EW_DMA_ST_ASYNC`). Precomputes exact 255-threshold integer tables for both `MEAN` ops (`BuildMeanExactThr`) and a fused `var_to_inv_std[256]` lookup table (`LnPrecomp`) in `PrepareSubgraphs()` so `Invoke()` executes zero soft-float instructions.
6. **Hardware Streaming DMA Residual `ADD` & Fused `W_O` Broadcast (Pass 7)**: Runs 512-channel INT8 `ADD` ops on the NPU with ping-pong `vbuf0`/`vbuf4` async stores (`RunDmaAdd`), and folds row-0 `W_O` outputs directly into their consumer residual `ADD`.
7. **DMA 4D Transpose & Single-Pass `Attn·V` Transpose Fusion (Pass 8)**: Offloads `RESHAPE + TRANSPOSE(0,2,1,3)` to 4-bank ping-pong DMA (`RunDmaTrans4D`, overlap-safe via `mid_t`), and skips the redundant `V` transpose on Layers 1 and 4 so `batch_matmul.cc` performs a single word-tiled `[125, 512] -> [512, 125]` transpose.
8. **Hardware DMA Embedding `GATHER` (Pass 9)**: Streams the 125-row INT8 embedding lookup directly DDR-to-DDR via 2-bank ping-pong DMA (`RunDmaGather`) after bounds-checking all token indices.
9. **Interior-Aware DMA Coherence Tracker (`DmaCleanRange`)**: Tracks DDR-clean and 32-byte-aligned D-cache-absent interiors across ops in `InvokeSubgraph(0)` to avoid redundant `cbo.clean`/`cbo.invalidate` flushes between consecutive NPU DMA ops.

## Hardware Architecture Summary

- **NPU (`Platform/hw/srcs/NPU.v`, `npu_mac_array.v`, `npu_requant.v`, `npu_ew_simd.v`)**:
  - 256-MAC/cycle INT8 GEMM array (64 rows × 4 K-lanes using 128 dual-row packed DSP48E1 slices).
  - 256 KB 64-bank `A_BUF` with automatic Contiguous `LOAD_A` (`RMODE_A_CONTIG`) and 2-deep pipelined AXI4 read DMA (`AR`/`R` decoupled).
  - Double-buffered `B_BUF` prefetch, 6-stage pipelined bit-exact requantizer (`npu_requant.v`), and double-buffered `C_OUT_BUF` with 4-outstanding async AXI4 writeback (`RUN_ASYNC_STORE`).
  - 7-stage pipelined 4-lane elementwise SIMD (`npu_ew_simd.v`), 5 on-chip 512 B `vbuf` banks with non-blocking `EW_DMA_ST_ASYNC`, and a 512-channel wire-speed `EW_COL_SUM` engine (`CSUM_RAM`).
- **75 MHz Timing Closure (`PLATFORM_CLOCK_HZ = 75000000u`)**:
  - Registered `mem_slow_sel` D-cache muxing in `MEM.v`, `cpu_wr` fanout decoupling in `data_block32B.v`, fanout control in `dcache_pro.v` and `Backend_top.v`, and branch/frontend path shortening in `Backend_top.v`, `RAS.v`, `PipelineCtrl.v`, `icache_plus.v`, and `lB_queue.v`.

## Post-Route Reports & Benchmark Results (Arty A7-100T, 75 MHz)

| Metric | Value | Status |
| :--- | :--- | :--- |
| Clock Frequency (`PLATFORM_CLOCK_HZ`) | **75 MHz** | Valid 5 MHz step |
| Setup Slack (WNS) | **+0.080 ns** (`0 / 172,267` failing) | PASS |
| Hold Slack (WHS) | **+0.014 ns** (`0 / 172,111` failing) | PASS |
| Pulse Width Slack (WPWS) | **+0.206 ns** (`0 / 54,381` failing) | PASS |
| Top SoC Utilization | 46,700 LUT (73.66%), 45,363 FF (35.78%), 96/135 BRAM (71.11%) | OK |
| NPU Utilization | 18,285 LUT, 15,777 FF, 73 RAMB36 + 8 RAMB18, 174/240 DSP | OK |

| Version | Clock | Total Cycles (5 samples) | Total Time | Speedup | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Pure SW Baseline | 65 MHz | 263,170,316,212 | 4,048,774 ms | 1.0× | 5/5 PASS |
| v1 (128 MAC/cyc NPU) | 65 MHz | 17,383,707,221 | 267,441 ms | 15.1× | 5/5 PASS |
| v2-A (+ SW non-GEMM) | 65 MHz | 2,385,394,055 | 36,698 ms | 110.3× | 5/5 PASS |
| v2-B (256 MAC/cyc + 4-lane EW SIMD) | 65 MHz | 1,075,260,842 | 16,542 ms | 244.8× | 5/5 PASS |
| v3-B (+ Const-Attn & Fused LN/SM) | 65 MHz | 503,765,294 | 7,750 ms | 522.4× | 5/5 PASS |
| v4 (+ 75 MHz + 256 KB `A_BUF` + HW DMA LN/ADD) | 75 MHz | 301,488,532 | 4,019 ms | 1,007.4× | 5/5 PASS |
| v4.2 (+ Direct V + `W_O`-ADD + DMA Trans + Interior CBO) | 75 MHz | 231,551,901 | 3,087 ms | 1,311.6× | 5/5 PASS |
| v5 (+ Contiguous `LOAD_A` + Async WB + `EW_COL_SUM` + DMA `GATHER`) | 75 MHz | 189,921,982 | 2,532 ms | 1,599.0× | 5/5 PASS |
| **v5.1 (+ Zero-Float LN/SM LUTs + Single-Pass `V` Trans + 75 MHz Closure)** | **75 MHz** | **166,433,953** | **2,219 ms** | **1,824.6×** | **5/5 PASS** |
