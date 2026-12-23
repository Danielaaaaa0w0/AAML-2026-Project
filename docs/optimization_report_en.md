# BERT-Medium INT8 Hardware-Software Co-Design Optimization Report

This document is a self-contained technical tutorial explaining the hardware and software optimizations built for the BERT-Medium INT8 accelerator on the Digilent Arty A7-100T FPGA (TinyRISC-V SoC). Across five inference samples, total execution time drops from 4,048,774 ms (roughly 67.5 minutes) on the pure software baseline to 2,219 ms on real FPGA hardware with 5/5 passing outputs (1,824.6x speedup), while closing post-route timing at 75 MHz with WNS +0.080 ns and zero failing endpoints.

Everything in this report starts from first principles so that a reader with no prior exposure to the repository can follow each design choice, mathematical derivation, hardware pipeline, cache coherence invariant, graph optimization pass, and timing closure fix from start to finish.

---

## 1. System Background and Baseline Bottlenecks

### 1.1 Hardware Platform and Resource Constraints

The accelerator runs on a TinyRISC-V SoC implemented on a Xilinx Artix-7 `xc7a100tcsg324-1` FPGA. Four platform constraints shape every architectural choice in this design.

1. **FPGA Logic and Arithmetic Budget**
   - Slice LUTs: 63,400
   - Slice Registers (FFs): 126,800
   - Block RAM (BRAM36): 135 tiles (36 Kb each, about 607.5 KB total)
   - DSP48E1 slices: 240 (each supports a signed 25-bit by 18-bit multiply-accumulate)
2. **CPU Microarchitecture**
   - The host processor is a single-core in-order RV32IM CPU without a hardware floating-point unit (FPU). Every `float` operation executes through software emulation (soft-float), where a single `roundf`, `sqrtf`, or floating-point divide can cost hundreds to over a thousand clock cycles.
   - The CPU has a 2-way 32 KB write-back data cache (D-cache) with 32-byte cache lines and supports RISC-V Zicbom cache management instructions (`cbo.clean` and `cbo.invalidate`).
   - The CPU communicates with the NPU through a custom function unit (CFU) interface. Executing a custom instruction delivers `rs1_i`, `rs2_i`, `funct3_i`, and `funct7_i` into `NPU`, pulses `NPU_start`, and waits until `NPU_done` returns the 32-bit result `NPU_out`.
3. **Memory Hierarchy and Bus**
   - External 256 MB DDR3L memory sits behind a Xilinx MIG controller (128-bit interface at 81.25 MHz) and an AXI SmartConnect.
   - The NPU connects through a 32-bit AXI4 master interface (`M_AXI`). Each AXI4 burst transfers up to 256 beats (1,024 bytes) and must stay within a single 4 KB address boundary.
   - The CPU and NPU share one clock domain configured by `PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`, adjustable in 5 MHz steps.
4. **Evaluation Metric**
   - Ranking is determined by total execution time across five inference samples, calculated as accumulated cycles divided by CPU clock frequency (`total_cycles / PLATFORM_CLOCK_HZ`). Passing requires every public and hidden test output to match golden values within tolerance `0.0001`, along with clean post-route timing (`WNS >= 0`, `WHS >= 0`, and `WPWS >= 0`).

### 1.2 BERT-Medium INT8 Workload Analysis

The target model `bert_medium_int8.tflite` (about 42.3 MB) is an 8-layer Transformer encoder followed by a classifier head. Its input sequence length is fixed at `S = 125`, hidden size is `512`, multi-head attention uses `8` heads of dimension `64`, feed-forward intermediate width is `2,048`, and the TensorFlow Lite Micro (TFLM) tensor arena is 8 MB.

Pure CPU execution across 5 samples takes 263,170,316,212 cycles (4,048,774 ms at 65 MHz). Four primary bottlenecks dominate that runtime.

1. **Large INT8 Matrix Multiplications (GEMM).** The graph contains 50 `FULLY_CONNECTED` and 16 `BATCH_MATMUL` operators. Each full Transformer layer runs FFN1 of shape `(125 x 512) x (512 x 2048)` and FFN2 of shape `(125 x 2048) x (2048 x 512)`, requiring hundreds of millions of multiply-accumulates and nearly 20 MB of weight traffic per sample.
2. **Elementwise and Normalization Operators.** The model runs 17 LayerNorm blocks (170 individual TFLM ops), 67 `ADD`, 60 `MUL`, 18 `SUB`, 17 `SQUARED_DIFFERENCE`, and 17 `RSQRT` operators. Default TFLM loops stream every intermediate tensor through DDR, invoke double-rounding integer requantization on every byte, and execute thousands of soft-float `MEAN` and `RSQRT` evaluations on the FPU-less CPU.
3. **Memory Movement and Cache Maintenance Overhead.** Thirty-two 4D `TRANSPOSE`, 33 `RESHAPE`, and 1 `GATHER` operator copy megabytes of tensors between DDR and CPU D-cache. Switching back and forth between CPU and NPU DMA without tracking coherence forces thousands of `cbo.clean` and `cbo.invalidate` operations on every layer.
4. **Mathematically Redundant Computation Detectable at Runtime.** In the quantized BERT-Medium model, 6 of the 8 attention scaling `MUL` operators map all 256 possible INT8 inputs to a single constant value, making their upstream Q, K, and `Q * K^T` computations independent of the output. In addition, the final encoder layer feeds a constant-index `STRIDED_SLICE` that selects only row 0 (`[CLS]`), leaving rows 1 through 124 unused by any downstream operator.

---

## 2. NPU Hardware Architecture

The custom NPU in `Platform/hw/srcs/` combines a **256-MAC/cycle INT8 GEMM engine**, a **4-lane streaming elementwise SIMD unit**, and a **wire-speed 512-channel column-sum engine** across four Verilog modules.

- `Platform/hw/srcs/NPU.v`: Top-level control FSM, pipelined AXI4 read and writeback DMA engines, on-chip SRAM banks (`A_BUF`, `B_BUF`, `BIAS_BUF`, `C_OUT_BUF`, `VBUF`, `CSUM_RAM`), and custom instruction decoder.
- `Platform/hw/srcs/npu_mac_array.v`: BRAM36 activation banks (`npu_abuf_bank`), dual-row packed DSP48E1 units (`npu_mac_pair_k4`), and the 64-row by 4-K-lane MAC array (`npu_mac_array`).
- `Platform/hw/srcs/npu_requant.v`: 6-stage pipelined TFLM bit-exact requantizer producing one output byte per clock cycle.
- `Platform/hw/srcs/npu_ew_simd.v`: 7-stage pipelined 4-lane parallel `ADD4`, `SUB4`, `MUL4`, and `SQDIFF4` arithmetic unit (`npu_ew_lane` and `npu_ew_simd`).

### 2.1 Custom Instruction Set Reference

The CPU drives the NPU through inline CFU wrappers in `Platform/sw/project/npu_gemm.cc` and `Platform/sw/project/npu_ew.h`, organized under `funct3 == 6` (GEMM) and `funct3 == 5` (elementwise SIMD and vector DMA).

| `funct3` | `funct7` | Instruction | Description |
| :--- | :--- | :--- | :--- |
| `6` | `0` | `CFG_DIMS` | Configure tile dimensions `M` (1..128), `N` (1..256), `K` (1..2048) and validate buffer capacities |
| `6` | `1` | `CFG_ZP` | Configure `zpA`, `zpB`, `zpOut`, `act_min`, `act_max`, and precompute `zpA * zpB` |
| `6` | `2` | `CFG_QUANT` | Configure 32-bit fixed-point multiplier `quant_mult` and shift (split into `left_shift` and `right_shift`) |
| `6` | `3` | `CFG_STRIDES` | Configure byte row strides for matrix A and matrix B |
| `6` | `4` | `LOAD_A` | Load an `M x K` activation tile into `A_BUF` while accumulating exact `a_row_sum[0..M-1]` |
| `6` | `5` | `LOAD_BIAS` | Load up to 256 `int32` bias values into `BIAS_BUF` (address 0 disables bias) |
| `6` | `6` | `RUN_AND_STORE` | Run GEMM compute and block until `C_OUT_BUF` finishes AXI writeback and `BVALID` |
| `6` | `7` | `CFG_C_STRIDE` | Configure byte row stride for output matrix C (supports strided N-tile writeback) |
| `6` | `8` | `GET_STATUS` | Read the last hardware error code `last_err` |
| `6` | `9` | `RUN_ASYNC_STORE` | Run GEMM compute, launch background AXI writeback, and return immediately so the next N-tile overlaps |
| `6` | `10` | `GEMM_WAIT_WB` | Wait until all background GEMM writebacks and AXI `BVALID` responses complete |
| `5` | `0..3` | `EW_CFG_*` | Configure elementwise offsets, input/output multipliers, shifts, and clamp bounds |
| `5` | `4..7` | `EW_ADD4/SUB4/MUL4/SQDIFF4` | Execute a scalar 32-bit (4-byte) elementwise operation |
| `5` | `8` | `EW_DMA_LD` | Burst-load up to 128 words (512 bytes) into `vbuf[0..4]` and return the exact signed-byte sum |
| `5` | `9` | `EW_DMA_ST` | Blocking burst-store from `vbuf[0..4]` to a 4-byte aligned DDR address |
| `5` | `10` | `EW_VEC_OP` | Stream up to 128 words through `npu_ew_simd` at 1 word/cycle, returning the exact output byte sum (optional `no_write` mode) |
| `5` | `11` | `EW_COL_SUM` | Stream a 4-byte aligned `rows x (4 * words_per_row)` INT8 matrix at wire speed into 512-channel `int16` `CSUM_RAM` |
| `5` | `12` | `EW_CSUM_RD` | Read an adjacent pair of accumulated column sums `{sum[2p+1], sum[2p]}` from `CSUM_RAM` |
| `5` | `13` | `EW_DMA_ST_ASYNC` | Launch non-blocking AXI writeback from `vbuf[0..4]` so other banks can load or compute concurrently |
| `5` | `14` | `EW_WAIT_WB` | Wait until all background vector writebacks and AXI `BVALID` responses complete |

### 2.2 Zero-Point Decomposition and 256-MAC/cycle Dual-Row Packed DSP Array

#### Algebraic Zero-Point Decomposition

For each output element `C[i, j]`, TFLM quantized matrix multiplication computes:

$$
\text{acc}[i, j] = \text{bias}[j] + \sum_{k=0}^{K-1} (A[i, k] + \text{zp}_A)(B[j, k] + \text{zp}_B)
$$

Adding offsets inside the inner loop would widen every operand from 8 bits to 9 bits. Expanding the product yields four terms:

$$
\text{acc}[i, j] = \underbrace{\sum_{k=0}^{K-1} A[i, k] \cdot B[j, k]}_{\text{pure INT8 dot product}} + \text{zp}_B \underbrace{\sum_{k=0}^{K-1} A[i, k]}_{a\_row\_sum[i]} + \underbrace{\text{zp}_A \sum_{k=0}^{K-1} B[j, k] + K \cdot \text{zp}_A \cdot \text{zp}_B + \text{bias}[j]}_{\text{per-column constant col\_const}[j]}
$$

The hardware accumulates `a_row_sum[i]` during `LOAD_A` and `b_col_sum` during weight prefetch at zero extra cycles. Consequently, `col_const[j]` is computed once per output column, and the inner MAC array multiplies pure signed 8-bit integers.

#### Dual-Row Packing Inside DSP48E1 (`npu_mac_pair_k4`)

Each Artix-7 DSP48E1 performs a signed 25-bit by 18-bit multiplication. In `npu_mac_pair_k4`, two signed 8-bit activations from two different rows (`a_lo` and `a_hi`) are packed into a single 25-bit operand and multiplied by one shared signed 8-bit weight `b`:

$$
P = \left(a_{\text{hi}} \cdot 2^{16} + a_{\text{lo}}\right) \cdot b = (a_{\text{hi}} \cdot b) \cdot 2^{16} + (a_{\text{lo}} \cdot b)
$$

Consider a concrete example with negative numbers where `a_hi = 3`, `a_lo = -1`, and `b = 2`:
- The packed input is `3 * 65536 + (-1) = 196607`, and `P = 196607 * 2 = 393214`.
- The lower 16 bits `P[15:0]` equal `0xFFFE`, which is `-2` in signed 16-bit two's complement (matching `a_lo * b`).
- The upper bits `P[32:16]` equal `5`, which is 1 less than the exact `a_hi * b = 6` because negative `a_lo * b` borrowed 1 from bit 16.
- Because the product of two signed 8-bit values lies in `[-16256, +16384]`, it always fits inside signed 16 bits `[-32768, +32767]` without overflow. Bit `P[15]` is therefore the exact sign bit of `a_lo * b`.
- Adding `P[15]` back to the upper slice (`p_hi = P[32:16] + P[15]`) gives `5 + 1 = 6`, recovering both independent signed 16-bit products with zero error across every possible INT8 combination.

Instantiating 32 `npu_mac_pair_k4` modules (64 rows) across 4 K-lanes (one 32-bit word per cycle) uses `32 * 4 = 128` DSP48E1 slices to deliver **256 INT8 MACs per cycle**. For `M = 125`, the array executes two row groups (rows `0..63` and rows `64..124`).

### 2.3 256 KB Activation Buffer (`A_BUF`) and Contiguous `LOAD_A`

#### 256 KB 64-Bank `A_BUF`

To feed 64 rows with 4 bytes each (256 bytes per clock cycle), `A_BUF` consists of 64 independent `npu_abuf_bank` instances, each storing `1024 x 32-bit` words (1 BRAM36 per bank, 256 KB total). The largest activation matrix in BERT-Medium is the FFN2 input of shape `125 x 2048 = 256,000 bytes` (`512` words per row). Row group 0 (`0..63`) occupies words `0..511` of each bank and row group 1 (`64..124`) occupies words `512..1023`, so the entire `125 x 2048` matrix fits in a single M-tile with zero weight reloading.

#### Tutorial Explanation: What Is Contiguous `LOAD_A`?

To see why Contiguous `LOAD_A` matters, first trace how a standard row-by-row `LOAD_A` loads a `125 x 512` activation matrix (64 KB, 128 words per row):

1. The controller (`ST_LA_START`) issues an AXI4 read burst for row 0 at `base + 0` (128 beats) and waits in `ST_LA_WAIT` until DDR returns all 128 words (`RD_DONE`).
2. The controller increments `la_row` and advances `la_addr` by `cfg_a_stride`.
3. It issues a brand-new AXI4 read request for row 1, paying the full DDR read latency (roughly 30 to 40 idle cycles) all over again.
4. This repeats 125 times, accumulating 125 latency bubbles and FSM transitions.

Row-by-row loading is required for strided sub-matrices (`cfg_a_stride > cfg_K`) or unaligned widths such as `K = 125`. However, in almost every `FULLY_CONNECTED` layer in BERT-Medium, the activation matrix is stored contiguously in DDR (byte 0 of row `r+1` immediately follows the last byte of row `r`) with 4-byte aligned base addresses and row widths.

**Contiguous `LOAD_A` (`RMODE_A_CONTIG`) eliminates all 125 inter-row bubbles automatically.** When `LOAD_A` starts in `NPU.v`, the controller checks three conditions:
1. `cfg_a_stride == cfg_K` (no padding gap between adjacent rows).
2. `cfg_K[1:0] == 2'b00` (row width is a multiple of 4 bytes).
3. `rs1_i[1:0] == 2'b00` (starting DDR address is 4-byte aligned).

When all three conditions hold, `NPU.v` launches a single continuous DMA transfer of `cfg_M * cfg_K` bytes (up to 256 KB for FFN2) through the 2-deep pipelined AXI4 read engine:

- **Address Channel (`AR`)**: The engine continuously issues maximum-length 256-beat (1 KB) AXI4 bursts (splitting cleanly at 4 KB boundaries) and keeps a second `AR` request queued in DDR while the first burst is still returning data.
- **Data Channel (`R`)**: Each arriving 32-bit `M_AXI_RDATA` word writes directly into bank `rd_a_bank` at word address `rd_a_base_word + rd_out_word` while accumulating the signed sum of its 4 bytes into `rd_sum`.
- **Zero-Bubble Row and Group Switching**: On the exact cycle `rd_out_word + 1 == cfg_K_words` completes a row, the hardware commits `a_row_sum[rd_a_row_idx]`, clears `rd_sum` and `rd_out_word`, advances `rd_a_row_idx` and `rd_a_bank`, and whenever `rd_a_bank` wraps from 63 back to 0, increments `rd_a_base_word` by `cfg_K_words` to fill row group 1.

For FFN2 (`125 x 2048 = 65,536` words), Contiguous `LOAD_A` replaces 125 separate row transfers with one uninterrupted stream of pipelined 256-beat bursts and zero cycles lost between rows. Any strided or unaligned matrix automatically falls back to row-by-row `RMODE_A` transparently.

### 2.4 2-Deep Pipelined AXI4 Read DMA and Ping-Pong `B_BUF`

During GEMM execution, each column of weight matrix `B` is fetched from DDR (`512` bytes per column in FFN1, `2,048` bytes per column in FFN2). Two mechanisms hide this read latency.

1. **Ping-Pong `B_BUF` (`b_buf0` and `b_buf1`)**: While the MAC array reads `b_comp_buf` to compute column `j` across all row groups, `ST_RUN_COL_START` launches the read engine to prefetch column `j+1` into `~b_comp_buf`. Whenever MAC compute time (256 cycles per column for `M = 125, K = 512`) exceeds the AXI read time, weight fetch is completely hidden.
2. **Decoupled 2-Deep `AR`/`R` Pipeline**: A 2-entry burst-length queue (`rfifo_cnt`, `rfifo_len0`, `rfifo_len1`) lets the read engine issue the next `AR` burst while the previous burst is still streaming on `R`, removing round-trip bubbles on multi-burst transfers such as `K = 2048` (two 256-beat bursts) and 4 KB boundary splits.
3. **Unaligned Byte Packer**: For unaligned addresses or odd `K` (such as `K = 125` in `Attn * V`), `pk_combined` and `rd_carry` pack incoming bytes into aligned 32-bit words on the fly and zero-pad the final word.

### 2.5 6-Stage Pipelined Bit-Exact Requantizer and Concurrent Epilogue Drain

When the MAC array finishes one 64-row group for column `j`, all 64 32-bit dot products latch into `dot_latch[0..63]`. A background drain unit (`drain_active`) streams one row per cycle into `npu_requant` while the main FSM immediately begins MAC computation for the next row group or next column. Whenever `K_words >= 64`, the entire requantization drain overlaps with MAC execution.

`npu_requant.v` reproduces TFLM double-rounding bit-for-bit at 1 output element per cycle:
1. **Stage 1**: DSP multiply `zpB_i * a_row_sum_i`.
2. **Stage 2**: Add `dot + col_const + zpB * a_row_sum` and apply `left_shift`.
3. **Stage 3**: Split the signed 32x32 multiply into four 16-bit DSP48E1 partial products (`pp_hh3`, `pp_hl3`, `pp_lh3`, `pp_ll3`) for high clock frequency.
4. **Stage 4**: Recombine the exact 64-bit signed product and compute `SaturatingRoundingDoublingHighMul` (including the `INT32_MIN * INT32_MIN` saturation case).
5. **Stage 5**: Compute `RoundingDivideByPOT` with exact sign-dependent threshold `(mask >> 1) + sign`.
6. **Stage 6**: Add `zpOut`, clamp to `[act_min, act_max]`, and write the byte lane into `C_OUT_BUF`.

### 2.6 Double-Buffered `C_OUT_BUF` and 4-Outstanding Async Writeback Engine

With a single output buffer, finishing an N-tile (such as `125 x 128 = 16 KB`) stalls the MAC array until all 125 rows finish AXI writeback and `BVALID` acknowledgement. Two mechanisms eliminate that stall.

1. **Double-Buffered `C_OUT_BUF` (`2 x 16 KB = 4 BRAM36`)**: The output SRAM holds two independent 4,096-word banks selected by `c_comp_buf` (compute side) and `wb_c_buf` (writeback side). Under `RUN_ASYNC_STORE`, once `ST_RUN_DRAIN_ALL` confirms the prior writeback has finished and the requantizer has drained, it asserts `wb_kick`, toggles `c_comp_buf`, and immediately raises `NPU_done`. The CPU immediately loads bias for tile `t+1` and starts its weight fetch and MAC compute while tile `t` writes back to DDR concurrently.
2. **4-Outstanding Pipelined AXI4 Writeback FSM (`wb_state`)**: A counter `wb_b_pend` tracks in-flight AXI write transactions awaiting `BVALID`. As long as `wb_b_pend < 4`, after sending `WLAST` for row `r`, `wb_state` moves straight to `WB_ROW_INIT` and `WB_AW` for row `r+1` without waiting for `BVALID`. The driver (`npu_gemm.cc`) issues `npu_run_async_store` on every non-final N-tile and blocking `npu_run_store` on the final N-tile so DDR is guaranteed fully committed before `npu_gemm_int8` returns.

### 2.7 4-Lane Elementwise SIMD, Streaming Vector DMA, and Wire-Speed `EW_COL_SUM`

#### 4-Lane Elementwise SIMD (`npu_ew_simd.v`) and 5 On-Chip Vector Banks (`vbuf0..vbuf4`)

To accelerate LayerNorm, Residual `ADD`, 4D `TRANSPOSE`, and Embedding `GATHER` without touching CPU D-cache, `NPU.v` includes five `128 x 32-bit` (512-byte) SRAM banks (`vbuf0..vbuf4`) coupled to the 4-lane `npu_ew_simd` pipeline (`ADD`, `SUB`, `MUL`, `SQDIFF`, 4 bytes/cycle bit-exact with TFLM):

- **`EW_DMA_LD` with On-the-Fly Sum**: Loading a 512-byte row into a `vbuf` bank simultaneously accumulates and returns the exact signed sum of all 512 bytes (`sum_x`), eliminating a separate pass for LayerNorm mean.
- **`EW_VEC_OP` with `no_write` Mode**: Computing `SQUARED_DIFFERENCE(X[r], mean_v)` runs with `no_write = true`, streaming the squared differences directly into `vec_sum` to return `sum_sq` without overwriting any buffer. The remaining LayerNorm ops (`MUL5`, `MUL6`, `MUL7`, `SUB8`, `ADD9`) execute entirely inside `vbuf0..vbuf4`.
- **Non-Blocking `EW_DMA_ST_ASYNC` and Per-Bank Read Mux**: Each of `vbuf0..vbuf4` has an independent read-address mux. While `wb_state` writes one bank (for example `vbuf3`) to DDR in the background, `EW_DMA_LD` and `EW_VEC_OP` execute concurrently on other banks. If an instruction touches the bank currently being written back, `ST_VLD_WAIT_WB` or `ST_VEC_WAIT_WB` automatically stalls until writeback finishes.

#### Wire-Speed 512-Channel Column-Sum Engine (`EW_COL_SUM` / `EW_CSUM_RD`)

Across the 6 constant-attention layers, collapsing `V[125, 512]` (64 KB) sums all 125 rows down each of the 512 columns. `NPU.v` adds a `128 x 64-bit` `CSUM_RAM` (1 BRAM36), where each 64-bit word holds four signed `int16` column accumulators (the exact range of 125 signed INT8 bytes is `[-16000, +15875]`, well inside `int16`).

- `EW_COL_SUM` streams all 64 KB through the 2-deep pipelined AXI read engine in 256-beat bursts.
- Row 0 (`cs_row_idx == 0`) overwrites `CSUM_RAM` directly with sign-extended input bytes (zero clear cycles). Rows `1..124` pre-read `csum_q`, perform four parallel `int16` additions per cycle, and write back at full wire speed.
- The CPU then executes 256 `EW_CSUM_RD` instructions to retrieve two column sums per call and requantize the 512 output bytes, never reading a single byte of the 64 KB `V` matrix into CPU D-cache.

---

## 3. CPU Microarchitecture Timing Closure at 75 MHz

Because final ranking uses `total_cycles / PLATFORM_CLOCK_HZ`, raising the shared SoC clock from 65 MHz to **75 MHz** (`PLATFORM_CLOCK_HZ = 75000000u` in `Platform/sw/app/platform_config.h`, a legal 5 MHz step) directly delivers a 15.4% wall-clock speedup on top of cycle reductions.

Closing timing across 172,169 endpoints at 75 MHz (13.333 ns period) required targeted RTL fixes on the critical paths reported by Vivado post-route timing analysis.

1. **Decoupling D-Cache Fast-Path Address Muxing (`Platform/hw/srcs/sources_1/imports/MEM.v`)**
   - Selecting `dcache_daddr_o`, `dcache_data_o`, and `dcache_mask_o` through combinational `dispatch_is_fast | mem_fast_active` placed `r_mem_ctrl` misalignment decoding and a >100-fanout mux ahead of `dcache_pro`'s tag lookup, tag comparison, and `RAMB18E1/WEA` setup path.
   - Because `u_lsu` and `u_mmu` are registered, slow-path accesses never drive `dcache_pro` on the dispatch cycle (`req_p`). Adding a 1-bit flip-flop `mem_slow_active` (set on slow dispatch, cleared on `lsu_writeback_valid`) combined with `u_mmu`'s three registered CBO outputs into `mem_slow_sel = mem_slow_active | dcache_flush_o | dcache_invalidate_o | dcache_writeback_o` switches `dcache_daddr_o`, `dcache_data_o`, and `dcache_mask_o` off direct flip-flop outputs while preserving exact CBO behavior through `u_mmu`'s trailing registered pulse.
2. **Cutting `cpu_wr` Fanout and Controlling High-Fanout Nets (`data_block32B.v`, `dcache_pro.v`, `Backend_top.v`)**
   - In `data_block32B.v`, gating all 256 bits of `data_i[0..7]` on `cpu_wr` inflated `cpu_wr` fanout to roughly 320 loads. Because BRAM ignores `data_i[i]` whenever `wea[i] == 4'b0000`, driving `data_i[i] = mem_wr ? mem_data_i[...] : cpu_data_i` removes all 256 data bits from the critical `cpu_wr` path and reduces fanout to 32.
   - Synthesis `max_fanout` attributes on `cs` (32) and `cache_idx_i` (48) in `dcache_pro.v` and on `redirect_flush` (32) in `Backend_top.v` instruct Vivado to replicate high-fanout drivers and shorten routing delay.
3. **Pipelining Elementwise SIMD Stage 2 (`Platform/hw/srcs/npu_ew_simd.v`)**
   - Splitting `npu_ew_lane` Stage 2 into Stage 2a (left-shift plus SRDHM) and Stage 2b (`RoundingDivideByPOT`) broke the tightest path inside the NPU while keeping 1 word/cycle streaming throughput.
4. **MAC Array and CPU Frontend/Branch Path Shortening (`npu_mac_array.v`, `Backend_top.v`, `RAS.v`, `PipelineCtrl.v`, `icache_plus.v`, `lB_queue.v`)**
   - Removed high-fanout `valid_i` clock-enable gating on MAC array input registers in `npu_mac_array.v`.
   - Shortened half-cycle `id_jalr_target` and `control_target` paths in `Backend_top.v`, decoupled `RAS.v` stack writes from `redirect_flush`, removed `mem_confirmed_hit_i` from long combinational `EX_clear`/`admit_stall` cones in `PipelineCtrl.v`, and simplified output register enables in `icache_plus.v`.

With these fixes, the routed 75 MHz bitstream meets every timing constraint (`WNS = +0.080 ns`, `WHS = +0.014 ns`, `WPWS = +0.206 ns`, zero failing endpoints).

---

## 4. Software Co-Design, Cache Coherence, and Runtime Graph Optimizations

All software optimizations live inside `Platform/sw/project/` and `Platform/sw/tflm_patches/`.

### 4.1 GEMM Tiling Driver and Interior-Aware Coherence Tracking

#### `npu_gemm_int8` Tiling (`Platform/sw/project/npu_gemm.cc`)

Given arbitrary dimensions `(M, N, K)`:
- `k_words = (K + 3) >> 2` determines `max_groups = clamp(1024 / k_words, 1, 2)` and `m_tile_max = max_groups * 64`. Every BERT-Medium GEMM with `M = 125` and `K <= 2048` fits in a single M-tile.
- `n_tile_max = clamp(4096 / mt, 1, 64) * 4` fits `C_OUT_BUF`. For `M = 125`, `n_tile_max = 128`, yielding 4 N-tiles for `N = 512` and 16 N-tiles for `N = 2048`.
- After one `npu_load_a`, tiles with `n0 + n_tile_max < N` call `npu_run_async_store`, and the final N-tile calls blocking `npu_run_store`.

#### Interior-Aware Address-Range Coherence Tracker (`DmaCleanRange` in `micro_graph.cc`)

Because the CPU uses a 32-byte-line write-back D-cache while the NPU accesses DDR directly via AXI4, cleaning or flushing entire 256 KB tensors on every layer would execute thousands of `cbo` instructions. TFLM aligns tensor arena buffers to 16 bytes, which can straddle a 32-byte cache line at the start or end.

`DmaCleanRange` tracks both the full DDR-clean byte span `[start, end)` and the strictly 32-byte-aligned interior `[nodc_start, nodc_end)` guaranteed absent from CPU D-cache:
- **NPU Write to NPU Read**: Downstream `FULLY_CONNECTED`, `LayerNorm`, `ADD`, `Trans4D`, and `EW_COL_SUM` check `DmaTrackIsCleanInDdr` and skip `cbo.clean` entirely.
- **Arena Buffer Reuse (NPU Write to NPU Write)**: `DmaTrackPrepareDmaOut` checks whether `[nodc_start, nodc_end)` is already absent from D-cache and flushes at most the 2 unaligned boundary cache lines via `npu_dcache_flush_line`, turning 8,000 flushes into at most 2.
- **Conservative CPU Invalidation**: Any CPU read expands outward to 32-byte cache-line boundaries in `DmaTrackOnCpuRead` and clears `nodc` on overlapping ranges. Any CPU write removes overlapping clean ranges in `DmaTrackOnCpuWrite`.

### 4.2 Runtime Mathematically-Equivalent Optimizations in `PrepareSubgraphs()`

Once all TFLM nodes finish `prepare()`, `AnalyzeSubgraph0()` in `Platform/sw/tflm_patches/tensorflow/lite/micro/micro_graph.cc` inspects the model topology and quantization parameters and builds the execution plan `g_opt_mode[]`. Every optimization is mathematically derived at runtime and produces **bit-identical results for any arbitrary input**.

#### Pass 1 and Pass 2: Forward Constant-Output Detection and Backward Dead-Code Elimination
- Inspects every 2-input INT8 `MUL` and `SUB` with a constant scalar operand by exhaustively evaluating all 256 possible INT8 values (`-128..127`). When all 256 inputs map to the same constant `c`, the node is marked `kOptConstFill`.
- In BERT-Medium, 6 of the 8 attention scaling `MUL` ops are constant. Pass 2 traces liveness backward from subgraph outputs and marks their dead upstream `FC(Q)`, `FC(K)`, `RESHAPE`, `TRANSPOSE`, and `Q * K^T` `BATCH_MATMUL` nodes as `kOptSkip`.

#### Pass 3: Backward `[CLS]` Row-0 Propagation
- Detects the final constant-index `STRIDED_SLICE` extracting `[0:1]` along the sequence dimension and propagates `row0_live` backward through row-independent operators (`FULLY_CONNECTED`, `ADD`, `SUB`, `MUL`, `SQUARED_DIFFERENCE`, `RSQRT`, and last-axis `MEAN`).
- Operators whose outputs only serve row 0 run with `g_npu_active_rows = 1`, cutting final-layer FFN, LayerNorm, and ADD work by 125x.

#### Pass 4: Constant-Attention Single-Row Collapse and Direct `V -> W_O` (`kOptDirectConstAttnV`)
- For the 6 constant-attention layers, all 8 heads and 125 query rows share identical Softmax inputs, so `ADD + ADD + SOFTMAX` computes only row 0 (`S` bytes).
- Furthermore, `Attn * V` reduces to a weighted sum of `V[S, 512]` down the sequence dimension. Pass 4 marks `RESHAPE + TRANSPOSE(0,2,1,3)` before `BMM` and `TRANSPOSE(0,2,1,3) + RESHAPE` after `BMM` as `kOptSkip` and dispatches `RunDirectConstAttnV`.
- At runtime, if all `S` attention weights are uniform (`uniform_w`) and non-zero, `RunDirectConstAttnV` calls hardware `npu_ew_col_sum` directly on DDR-resident `V[S, 512]`, reads 256 pairs via `npu_ew_csum_rd`, and requantizes the 512-byte `W_O` input. Non-uniform masks automatically fall back to exact weighted accumulation.

#### Pass 5: Fused Attention Scaling + Softmax (`RunFusedAttnMulSoftmax`)
- Matches `MUL(scalar) -> ADD(c1) -> ADD(c2) -> SOFTMAX(diff_min == 0, out_zp == -128)` on dynamic attention layers (Layers 1 and 4) after verifying across all 256 INT8 inputs that both `ADD` nodes are identity maps.
- Precomputes `SmPrecomp` tables (`mul_lut[256]`, `lo_for_val[256]`, and `val_for_cnt[0..125]`) once in `PrepareSubgraphs()`.
- At runtime, scans each row using 4-byte aligned `uint32_t` loads with a single-branch fast filter `if (v > raw_sec)` tracking both maximum (`raw_max`) and second maximum (`raw_sec`). Unique-max rows fill `-128` via 32-bit `fast_memset` and write one peak byte, while tie rows use an in-place safe loop to handle TFLM greedy memory planner aliasing.

#### Pass 6: Fused Hardware Streaming LayerNorm with Zero-Float Precomputed Tables (`RunFusedLayerNorm`)
- Fuses each 10-op LayerNorm subgraph (`MEAN -> SQUARED_DIFFERENCE -> MEAN -> ADD -> RSQRT -> MUL -> MUL -> MUL -> SUB -> ADD`) into a single row-by-row on-chip `vbuf` pipeline, eliminating 576 KB of intermediate DDR traffic per LayerNorm.
- **Zero Soft-Float in `Invoke()` (`LnPrecomp`)**: Because all 34 `MEAN` ops in BERT-Medium have distinct input and output scales, running `TfLiteRound` in software float costs thousands of cycles per LayerNorm. Since `EvalMeanFloatExact(sum)` is monotonically non-decreasing in integer `sum`, `BuildMeanExactThr()` uses binary search once in `PrepareSubgraphs()` to precompute the 255 exact integer thresholds `thr[1..255]`, and fuses `ADD(eps)` + `EvalRsqrtInt8Fast` into a single 256-byte `var_to_inv_std[256]` lookup table.
- During `Invoke()`, an unrolled 8-step integer comparison `EvalMeanFromThr` recovers the bit-exact IEEE-754 float-rounded `mean_v` and `var_v` with zero floating-point instructions, and `npu_ew_dma_st_async(3, Y[r])` overlaps storing row `r` with loading `X[r+1]` and computing `SQDIFF`.

#### Pass 7: Hardware Streaming DMA `ADD` and Fused `W_O` Row-0 Broadcast (`RunDmaAdd`)
- Offloads trailing-dim-512 INT8 residual and embedding `ADD` ops to `vbuf2`/`vbuf3` inputs with ping-pong `vbuf0`/`vbuf4` outputs driven by `EW_DMA_ST_ASYNC`.
- When a constant-attention `W_O` (`kOptBroadcastRow0`) feeds only a residual `ADD`, Pass 7 downgrades `W_O` to `kOptRow0Only` and loads that single 512-byte row once into `vbuf2` (or `vbuf3`), reusing it across all 125 rows.

#### Pass 8: 4-Bank Ping-Pong DMA 4D Transpose and Single-Pass `Attn * V` Transpose Fusion
- Fuses adjacent `RESHAPE + TRANSPOSE(0,2,1,3)` into `RunDmaTrans4D`, cycling `vbuf0..vbuf3` with `EW_DMA_LD` + `EW_DMA_ST_ASYNC`. When TFLM's greedy arena planner aliases `src` and `dst`, `RunDmaTrans4D` detects overlap at runtime and bounces safely through the skipped `RESHAPE`'s disjoint buffer `mid_t`.
- On dynamic attention layers (Layers 1 and 4), `V_raw[125, 8, 64]` previously transposed once to `[8, 125, 64]` and immediately transposed again inside `batch_matmul.cc` to `[8, 64, 125]`. Because `[8, 64, 125]` has the exact memory layout of `[512, 125]`, Pass 8 skips the intermediate `RESHAPE + TRANSPOSE` and passes `V_raw` via `g_npu_bmm_rhs_vraw` so `batch_matmul.cc` performs one tiled 32-bit-word-read transpose `[125, 512] -> [512, 125]`.

#### Pass 9: Hardware DMA Embedding `GATHER` (`RunDmaGather`)
- Offloads the `[30522, 512]` INT8 embedding lookup (`axis == 0, batch_dims == 0`) to a 2-bank ping-pong (`vbuf0`/`vbuf1`) `EW_DMA_LD` + `EW_DMA_ST_ASYNC` stream after validating all 125 token indices. Marking the output with `DmaTrackOnDmaWrite` avoids both 2,000 random CPU D-cache misses and 2,000 `cbo.clean` calls in the subsequent positional-embedding `ADD`.

### 4.3 Fast Integer Helpers (`fast_quant.h` and Patched Reference Kernels)

`Platform/sw/project/fast_quant.h` provides RV32IM-optimized inline fixed-point helpers (`fast_srdhm`, `fast_rdbpot`, `fast_mul_quant`, `fast_clamp_i8`, `fast_memcpy`, `fast_memset`) used across the patched TFLM kernels (`fully_connected.h`, `batch_matmul.h`, `add.h`, `sub.h`, `mul.h`, `reduce.h`, `softmax.h`, `transpose.h`, `elementwise.cc`, `squared_difference.cc`, and `reshape.cc`) for remaining host-side operators.

---

## 5. Verification, Utilization, Timing, and Benchmark Results

### 5.1 Verification Methodology

1. **Cycle-Accurate Verilator NPU Verification**: Verified `NPU.v`, `npu_mac_array.v`, `npu_requant.v`, and `npu_ew_simd.v` against a multi-outstanding AXI4 slave model (4-deep read/write queues, random stalls, 4 KB boundary checks, and `WLAST` assertions). All 17 test suites pass 100% bit-exact, covering odd unaligned GEMMs, BERT tile shapes (`125x125x64`, `125x64x125`, `125x128x512`, `125x64x2048`, `1x2x512`), 4-lane EW SIMD, streaming LayerNorm, 4-tile async GEMM, 512-channel `EW_COL_SUM`, and ping-pong async ADD.
2. **Arty A7-100T Full-Model Verification**: Ran the platform `t` menu executing `bert_medium_int8.tflite` across all 5 public test cases against golden outputs with tolerance `0.000100`.

### 5.2 Arty A7-100T Post-Route Utilization and 75 MHz Timing Summary

Measured from Vivado 2024.1 post-route reports (`Platform/build/reports/post_route_timing_summary.rpt`, `post_route_utilization_top.rpt`, and `post_route_utilization_npu.rpt`):

| Metric | Used | Available | Utilization |
| :--- | :--- | :--- | :--- |
| Top SoC Slice LUTs | 46,700 | 63,400 | 73.66% |
| Top SoC Slice Registers (FFs) | 45,363 | 126,800 | 35.78% |
| Top SoC Block RAM Tile | 96 | 135 | 71.11% |
| NPU Module LUTs | 18,285 | 63,400 | 28.84% |
| NPU Module FFs | 15,777 | 126,800 | 12.44% |
| NPU Module BRAM | 73 RAMB36 + 8 RAMB18 | 135 | 57.04% |
| NPU Module DSP48E1 | 174 | 240 | 72.50% |

| Timing Check (75 MHz / 13.333 ns) | Worst Slack | Total Violation (TNS / THS / TPWS) | Failing Endpoints |
| :--- | :--- | :--- | :--- |
| Setup (WNS) | `+0.080 ns` | `0.000 ns` | `0 / 172,267` |
| Hold (WHS) | `+0.014 ns` | `0.000 ns` | `0 / 172,111` |
| Pulse Width (WPWS) | `+0.206 ns` | `0.000 ns` | `0 / 54,381` |

### 5.3 On-Board Arty A7-100T Benchmark Progression (Total for 5 Samples)

| Milestone | Key Optimizations | Clock | Total Cycles (5 Samples) | Total Time | Speedup vs. SW | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pure SW Baseline | Unmodified CPU TFLM execution | 65 MHz | 263,170,316,212 | 4,048,774 ms | 1.0x | 5/5 PASS |
| v1 | 128-MAC/cycle NPU for GEMM | 65 MHz | 17,383,707,221 | 267,441 ms | 15.1x | 5/5 PASS |
| v2-A | Software non-GEMM acceleration and cache tuning | 65 MHz | 2,385,394,055 | 36,698 ms | 110.3x | 5/5 PASS |
| v2-B | 256-MAC/cycle dual-row packed DSP + 4-lane EW SIMD | 65 MHz | 1,075,260,842 | 16,542 ms | 244.8x | 5/5 PASS |
| v3-B | 6-layer const-attn collapse, `[CLS]` row-0 slicing, fused LN/SM | 65 MHz | 503,765,294 | 7,750 ms | 522.4x | 5/5 PASS |
| v4 | 75 MHz clock, 256 KB `A_BUF`, hardware streaming DMA LN/ADD | 75 MHz | 301,488,532 | 4,019 ms | 1,007.4x | 5/5 PASS |
| v4.2 | Direct `V -> W_O`, fused `W_O` broadcast, DMA 4D transpose, interior coherence tracking | 75 MHz | 231,551,901 | 3,087 ms | 1,311.6x | 5/5 PASS |
| v5 | Contiguous `LOAD_A`, 2-deep AR/R, double-buffered async writeback, wire-speed `EW_COL_SUM`, ping-pong async vector store, DMA `GATHER` | 75 MHz | 189,921,982 | 2,532 ms | 1,599.0x | 5/5 PASS |
| **v5.1 (Final)** | **Zero-float precomputed LN/SM LUTs, single-pass `Attn * V` transpose, clean 75 MHz timing closure (`WNS +0.080 ns`, 0 failing endpoints)** | **75 MHz** | **166,433,953** | **2,219 ms** | **1,824.6x** | **5/5 PASS** |
