# BERT-Medium INT8 軟硬體協同加速器完整優化技術報告

本文件是一份從零開始的完整技術教學報告，說明我們如何在 Digilent Arty A7-100T FPGA 平台（TinyRISC-V SoC）上設計並實作 BERT-Medium INT8 加速器，將 5 筆測試樣本的總推論時間從純軟體基準的 4,048,774 ms（約 67.5 分鐘）壓縮至 2,219 ms（實測 5/5 PASS，加速 1,824.6 倍），並在 75 MHz 系統時脈下完全收斂時序（WNS +0.080 ns、0 個違規端點）。

閱讀本報告不需要事先熟悉專案歷史紀錄，所有硬體架構、數學推導、記憶體一致性機制、編譯期與執行期圖優化及時序收斂細節都會從背景概念一步步展開。

---

## 1. 系統背景與原始效能瓶頸

### 1.1 硬體平台與資源限制

本專案執行於 Xilinx Artix-7 `xc7a100tcsg324-1` FPGA 上的 TinyRISC-V SoC 平台。了解以下四項硬體邊界，就能理解我們每一個設計決策背後的原因：

1. **FPGA 邏輯與運算資源**
   - Slice LUTs：63,400 個
   - Slice Registers (FFs)：126,800 個
   - Block RAM (BRAM36)：135 個（每個 36 Kb，總計約 607.5 KB）
   - DSP48E1 乘加單元：240 個（每個支援 25-bit × 18-bit 有號乘法）
2. **處理器微架構**
   - 單核心循序執行（in-order）RV32IM 處理器，無硬體浮點運算單元（FPU），所有 `float` 運算都需透過軟體模擬（soft-float），單次 `roundf`、`sqrtf` 或浮點除法可能耗費數百至上千個時脈週期。
   - 內建 2-way 32 KB 資料快取（D-cache，每條 cache line 32 bytes），支援 RISC-V Zicbom 快取維護指令（`cbo.clean` 與 `cbo.invalidate`）。
   - 透過自訂指令介面（CFU）與 NPU 連接。CPU 執行自訂指令時，會將 `rs1_i`、`rs2_i`、`funct3_i`、`funct7_i` 送入 `NPU` 模組並拉高 `NPU_start`，待 `NPU_done` 拉高後取回 32-bit 回傳值 `NPU_out`。
3. **記憶體系統與匯流排**
   - 外部 256 MB DDR3L 記憶體透過 MIG（128-bit 介面、81.25 MHz）與 AXI SmartConnect 連接至各個 Master。
   - NPU 擁有一條 32-bit 寬度的 AXI4 Master 介面（`M_AXI`），每次傳輸最多 256 beats（即 `256 × 4 = 1,024 bytes`），且單筆 burst 不可跨越 4 KB 位址邊界。
   - NPU 與 CPU 共用同一個系統時脈 `PLATFORM_CLOCK_HZ`（定義於 `Platform/sw/app/platform_config.h`，每次調整幅度為 5 MHz）。
4. **評分指標**
   - 評比標準為 5 筆推論的累積週期數除以 CPU 時脈頻率（即 `total_cycles / PLATFORM_CLOCK_HZ`），前提為所有公開與隱藏測資皆須通過誤差容忍度 `0.0001` 的驗證，且 Vivado 繞線後的時序報告須滿足 `WNS >= 0`、`WHS >= 0`、`WPWS >= 0`。

### 1.2 BERT-Medium INT8 模型工作負載與瓶頸分析

目標模型 `bert_medium_int8.tflite`（約 42.3 MB）為 8 層 Transformer 編碼器接上分類頭，輸入序列長度固定為 `S = 125`，隱藏層維度 `H_dim = 512`，多頭注意力為 `8` 個頭（每頭維度 `D = 64`），前饋網路（FFN）中間維度為 `2,048`，Tensor Arena 大小為 8 MB。

若完全使用 CPU 執行 5 筆推論，會花費約 2,631.7 億個時脈週期（65 MHz 下為 4,048.8 秒），主要瓶頸分為四大類：

1. **巨量 INT8 矩陣乘法（GEMM）**：包含 50 個 `FULLY_CONNECTED` 與 16 個 `BATCH_MATMUL`。以單層 FFN 為例，FFN1 為 `(125 × 512) × (512 × 2048)`，FFN2 為 `(125 × 2048) × (2048 × 512)`，單次樣本需要數億次乘加運算與近 20 MB 的權重讀取。
2. **逐元素與正規化運算（LayerNorm、Residual ADD、Softmax）**：模型包含 17 個 LayerNorm（展開為 170 個獨立 TFLM 算子）、67 個 ADD、60 個 MUL、18 個 SUB、17 個 SQUARED_DIFFERENCE 與 17 個 RSQRT。這些算子在 TFLM 預設實作中會反覆讀寫 DDR、對每個 byte 呼叫複雜的雙重四捨五入量化函式，並在無 FPU 的 CPU 上執行大量軟體浮點 `MEAN` 與 `RSQRT`。
3. **高昂的記憶體搬移與 D-cache 維護成本**：32 個 4D `TRANSPOSE`、33 個 `RESHAPE` 與 `GATHER` 會在 DDR 與 CPU D-cache 之間反覆搬運數 MB 資料。當 CPU 與 NPU 交替存取同塊張量時，若未妥善追蹤快取一致性，每次 GEMM 前後都要執行數千次 `cbo.clean` 與 `cbo.invalidate`。
4. **模型結構中可於執行期推導的數學冗餘**：在量化後的 BERT-Medium 中，有 6 層注意力的縮放乘法對所有 256 種 INT8 輸入皆映射為單一常數，導致整層 Q、K 與 `Q·K^T` 計算與輸出無關；此外，最後一層在進入 Pooler 前透過常數索引 `STRIDED_SLICE` 僅取第 0 列（`[CLS]` token），其餘 124 列永遠不會影響最終輸出。

---

## 2. NPU 硬體架構設計

我們在 `Platform/hw/srcs/` 實作了一顆結合 **256-MAC/cycle INT8 GEMM 引擎**、**4-lane 逐元素 SIMD 串流引擎**與**線速 512 通道行加總引擎**的 NPU，由四個 Verilog 檔案組成：

- `Platform/hw/srcs/NPU.v`：頂層控制狀態機、AXI4 讀寫 DMA 引擎、片上緩衝區（`A_BUF`、`B_BUF`、`BIAS_BUF`、`C_OUT_BUF`、`VBUF`、`CSUM_RAM`）與指令解碼。
- `Platform/hw/srcs/npu_mac_array.v`：`npu_abuf_bank`（BRAM36 儲存體）、`npu_mac_pair_k4`（雙列打包 DSP48E1 乘加單元）與 `npu_mac_array`（64 列 × 4 K-lane 陣列）。
- `Platform/hw/srcs/npu_requant.v`：6 級管線、每週期輸出 1 筆結果的 TFLM bit-exact 雙重四捨五入重新量化器。
- `Platform/hw/srcs/npu_ew_simd.v`：7 級管線、4 通道並行的 `ADD4`、`SUB4`、`MUL4`、`SQDIFF4` 逐元素向量運算單元。

### 2.1 NPU 自訂指令集總覽

CPU 透過 `Platform/sw/project/npu_gemm.cc` 與 `Platform/sw/project/npu_ew.h` 中的 inline CFU 函式驅動 NPU，指令依 `funct3` 分成兩大類：

| `funct3` | `funct7` | 指令名稱 | 功能說明 |
| :--- | :--- | :--- | :--- |
| `6` | `0` | `CFG_DIMS` | 設定單塊 GEMM 維度 `M`（1..128）、`N`（1..256）、`K`（1..2048）並驗證緩衝區上限 |
| `6` | `1` | `CFG_ZP` | 設定 `zpA`、`zpB`、`zpOut`、`act_min`、`act_max`，並預先計算 `zpA * zpB` |
| `6` | `2` | `CFG_QUANT` | 設定 32-bit 定點乘數 `quant_mult` 與位移量（拆為 `left_shift` 與 `right_shift`） |
| `6` | `3` | `CFG_STRIDES` | 設定輸入矩陣 A 與權重矩陣 B 的列跨距（byte stride） |
| `6` | `4` | `LOAD_A` | 將 `M × K` 啟動矩陣載入 `A_BUF` 並同步計算每列元素和 `a_row_sum[0..M-1]` |
| `6` | `5` | `LOAD_BIAS` | 載入最多 256 個 `int32` bias 至 `BIAS_BUF`（傳入位址 0 則關閉 bias） |
| `6` | `6` | `RUN_AND_STORE` | 執行 GEMM 運算並阻塞等待 `C_OUT_BUF` 透過 AXI 完整寫回 DDR |
| `6` | `7` | `CFG_C_STRIDE` | 設定輸出矩陣 C 的列跨距（支援對大矩陣進行 N-tile 局部寫回） |
| `6` | `8` | `GET_STATUS` | 讀取最近一次錯誤碼 `last_err` |
| `6` | `9` | `RUN_ASYNC_STORE` | 執行 GEMM 運算後啟動背景 AXI 寫回並立刻返回，讓下一塊 N-tile 重疊運算 |
| `6` | `10` | `GEMM_WAIT_WB` | 等待所有背景 GEMM 寫回與 AXI `BVALID` 回應完成 |
| `5` | `0..3` | `EW_CFG_*` | 設定逐元素運算的偏移量、輸入/輸出乘數、位移量與飽和上下限 |
| `5` | `4..7` | `EW_ADD4/SUB4/MUL4/SQDIFF4` | 對 1 組 32-bit 字組（4 個 INT8）執行標量模式逐元素運算 |
| `5` | `8` | `EW_DMA_LD` | 透過 AXI burst 載入最多 128 個字組（512 bytes）進 `vbuf[0..4]`，同時回傳精確有號總和 |
| `5` | `9` | `EW_DMA_ST` | 將 `vbuf[0..4]` 阻塞寫回 4-byte 對齊的 DDR 位址 |
| `5` | `10` | `EW_VEC_OP` | 以每週期 1 字組（4 bytes）串流驅動 `npu_ew_simd`，同時回傳輸出總和（可選 `no_write` 模式） |
| `5` | `11` | `EW_COL_SUM` | 以線速將 `rows × (4 * words_per_row)` 的 INT8 矩陣逐欄累加進 512 通道 `int16` `CSUM_RAM` |
| `5` | `12` | `EW_CSUM_RD` | 讀取 `CSUM_RAM` 中指定的一對相鄰欄位總和 `{sum[2p+1], sum[2p]}` |
| `5` | `13` | `EW_DMA_ST_ASYNC` | 啟動 `vbuf[0..4]` 背景 AXI 寫回並立刻返回，讓其他 bank 同時進行載入或運算 |
| `5` | `14` | `EW_WAIT_WB` | 等待所有背景向量寫回與 AXI `BVALID` 完成 |

### 2.2 零點展開與 256-MAC/cycle 雙列打包 DSP 陣列

#### 零點展開代數推導

TFLM 的量化矩陣乘法對輸出元素 `C[i, j]` 計算以下內積：

$$
\text{acc}[i, j] = \text{bias}[j] + \sum_{k=0}^{K-1} (A[i, k] + \text{zp}_A)(B[j, k] + \text{zp}_B)
$$

若在乘加陣列內直接做加法再相乘，每個運算元會從 8-bit 膨脹為 9-bit，且會消耗額外加法器。我們將括號展開為四項：

$$
\text{acc}[i, j] = \underbrace{\sum_{k=0}^{K-1} A[i, k] \cdot B[j, k]}_{\text{純 INT8 內積}} + \text{zp}_B \underbrace{\sum_{k=0}^{K-1} A[i, k]}_{a\_row\_sum[i]} + \underbrace{\text{zp}_A \sum_{k=0}^{K-1} B[j, k] + K \cdot \text{zp}_A \cdot \text{zp}_B + \text{bias}[j]}_{\text{每欄僅算一次的 col\_const}[j]}
$$

這個展開帶來兩個關鍵好處：
1. `a_row_sum[i]` 在 `LOAD_A` 載入 A 矩陣時順手累加，完成後直接存於暫存器陣列，不花費額外運算週期。
2. `b_col_sum` 在載入權重欄位 B 時順手累加，每算完一整欄只需計算一次 `col_const[j]`。乘加陣列核心只需要做最純粹的 8-bit × 8-bit 乘法。

#### 雙列打包 DSP48E1 原理（`npu_mac_pair_k4`）

Artix-7 的每個 DSP48E1 支援 25-bit × 18-bit 有號乘法。若一顆 DSP 只算一個 8-bit × 8-bit 乘法，會嚴重浪費硬體位寬。我們在 `npu_mac_pair_k4` 中將兩個不同列（`a_lo` 與 `a_hi`）的 8-bit 啟動值打包進同一個 25-bit 輸入，與同一個 8-bit 權重 `b` 相乘：

$$
P = \left(a_{\text{hi}} \cdot 2^{16} + a_{\text{lo}}\right) \cdot b = (a_{\text{hi}} \cdot b) \cdot 2^{16} + (a_{\text{lo}} \cdot b)
$$

舉一個具體的負數邊界例子，假設 `a_hi = 3`、`a_lo = -1`、`b = 2`：
- 打包值為 `3 × 65536 + (-1) = 196607`，乘以 `b = 2` 得 `P = 393214`。
- 以 16-bit 二補數拆開看，低 16 位元 `P[15:0]` 是 `0xFFFE`（即 `-2`，正好是 `a_lo * b`）。
- 高 17 位元 `P[32:16]` 是 `5`，比正確答案 `a_hi * b = 6` 少了 `1`。原因在於 `a_lo * b = -2` 是負數，向高位元借了 1。
- 由於兩個 8-bit 有號數相乘的範圍是 `[-16256, +16384]`，必定完全落於 16-bit 有號數 `[-32768, +32767]` 內且絕不溢位，因此 `P[15]` 恰好就是 `a_lo * b` 是否為負數的符號位。
- 只要將高位元加上 `P[15]`（即 `p_hi = P[32:16] + P[15]`），上例中 `5 + 1 = 6`，即可精準還原兩個獨立的 16-bit 有號乘積，且對所有 8-bit 組合 100% 無誤差。

陣列中共有 32 組 `npu_mac_pair_k4`（對應 64 列），每組同時處理 4 個連續的 K 通道（對應 1 個 32-bit 字組），因此只需 `32 × 4 = 128` 顆 DSP48E1 就能達成每週期 **256 次 INT8 MAC**（`64 × 4`）。當 `M = 125` 時，陣列分 2 個群組執行（第 0 群組算列 `0..63`，第 1 群組算列 `64..124`）。

### 2.3 256 KB 啟動緩衝區（`A_BUF`）與什麼是 Contiguous `LOAD_A`

#### 256 KB 64-Bank `A_BUF` 設計

為了讓 64 列的乘加陣列在每個時脈週期都能同時讀到 64 個 32-bit 字組（256 bytes），`A_BUF` 由 64 個獨立的 `npu_abuf_bank` 組成，每個 bank 容量為 `1024 × 32-bit`（1 顆 BRAM36），總容量達 `64 × 4 KB = 256 KB`（64 顆 BRAM36）。

在 BERT-Medium 中，最大的輸入啟動矩陣是 FFN2 的輸入，形狀為 `125 × 2048 = 256,000 bytes`（`K = 2048` 即每列 512 個字組）。因為第 0 群組（列 `0..63`）佔用每個 bank 的位址 `0..511`，第 1 群組（列 `64..124`）佔用位址 `512..1023`，整個 `125 × 2048` 矩陣可以**一次全部放進 `A_BUF`**，不需切割 `M` 維度，也不必重複從 DDR 讀取同一份權重。

#### 深入圖解：什麼是 Contiguous `LOAD_A`（連續串流載入 A）？

要理解 Contiguous `LOAD_A`，我們先看「傳統逐列載入（Row-by-Row `LOAD_A`）」是如何運作的：

假設我們要載入 `M = 125` 列、`K = 512` bytes（128 字組）的矩陣 A（總計 64 KB）。在逐列載入模式中，控制器狀態機（`ST_LA_START` 與 `ST_LA_WAIT`）會這樣跑：
1. 發出第 0 列的 AXI 讀取請求（位址 `base + 0`，長度 128 beats），等待 DDR 回應與全部 128 筆資料收完（`RD_DONE`）。
2. 狀態機切換回 `ST_LA_START`，把列號加 1、位址加上 `cfg_a_stride`。
3. 發出第 1 列的 AXI 讀取請求，再等一次完整的 DDR 讀取延遲（約 30 到 40 個時脈週期的 latency bubble）。
4. 重複 125 次。

這在通用矩陣（例如 `cfg_a_stride > cfg_K` 讀取子矩陣，或 `cfg_K` 不是 4 的倍數時）是必要的，但在 BERT-Medium 裡絕大多數 `FULLY_CONNECTED` 的輸入矩陣在 DDR 中都是**緊密連續排列**的（第 `r` 列結束的最後一個 byte，緊接著就是第 `r+1` 列的第 0 個 byte），而且 `a_ptr` 與 `K` 都是 4-byte 對齊。逐列發送會白白承受 125 次 DDR 啟動延遲與狀態機切換空泡。

**Contiguous `LOAD_A`（`RMODE_A_CONTIG`）就是為了解決這個問題。**當 `LOAD_A` 指令啟動時，`NPU.v` 會自動檢查三個條件：
1. `cfg_a_stride == cfg_K`（列與列之間沒有間隙，整塊矩陣在記憶體中完全連續）。
2. `cfg_K[1:0] == 2'b00`（列寬為 4 的倍數）。
3. `rs1_i[1:0] == 2'b00`（起始位址為 4-byte 對齊）。

只要三個條件同時成立，硬體會自動進入 `RMODE_A_CONTIG` 模式，不再分 125 次呼叫 DMA，而是**一次性將 `cfg_M * cfg_K` 整個總位元組數（例如 64 KB 或 FFN2 的 256 KB）交給 2-deep 管線化 AXI 讀取引擎**：

- **匯流排端（AR 通道）**：只要不跨越 4 KB 邊界，就連續送出最大長度 256 beats（1 KB）的 AXI4 burst，而且在第一筆 burst 還在接收資料時，就已經提前把第二筆 burst 的 `AR` 位址排進 DDR 控制器排隊（2-deep pipelined AR），將 DDR 延遲完全隱藏在資料傳輸背後。
- **資料端（R 通道）**：每收到一個 32-bit `M_AXI_RDATA`，硬體立刻將它寫入目前對應的 `A_BUF` bank（`rd_a_bank`）與偏移量（`rd_a_base_word + rd_out_word`），同時把這 4 個 signed bytes 累加進 `rd_sum`。
- **自動換列與換群組**：每當 `rd_out_word + 1 == cfg_K_words`（代表當前這一列剛好收完），硬體在**同一個時脈週期內零停頓地**：
  1. 把累積好的總和存進 `a_row_sum[rd_a_row_idx]` 並歸零 `rd_sum`。
  2. 把 `rd_out_word` 歸零，列號 `rd_a_row_idx` 加 1，bank 編號 `rd_a_bank` 加 1。
  3. 當 `rd_a_bank` 剛滿 63（第 0 群組 64 列寫完）時，自動把 `rd_a_base_word` 加上 `cfg_K_words`，接著從 bank 0 的後半段繼續寫第 1 群組（列 `64..124`）。

舉個具體數字比較：對 FFN2 的 `125 × 2048`（256 KB = 65,536 words），原本需要 125 次獨立列啟動，現在變成一條無縫接軌的 256-beat 連續管線串流，列與列之間是 **0 個氣泡週期**，且如果遇到非連續子矩陣或奇數寬度（例如 `K = 125` 的 `Attn × V`），硬體會自動退回原本的逐列模式，軟體端完全不需要額外判斷。

### 2.4 2-Deep 管線化 AXI 讀取引擎與 Ping-Pong `B_BUF`

在 GEMM 運算期間，權重矩陣 `B` 的每一欄都需從 DDR 讀入（例如 FFN1 每欄 512 bytes、FFN2 每欄 2,048 bytes）。我們結合了兩層重疊機制：

1. **雙緩衝 `B_BUF`（`b_buf0` 與 `b_buf1`）**：當乘加陣列正在讀取 `b_comp_buf` 運算第 `j` 欄與所有列群組的內積時，`ST_RUN_COL_START` 會同步啟動 AXI 讀取引擎，將第 `j+1` 欄預取至另一個緩衝區 `~b_comp_buf`。只要單欄的 MAC 運算時間（例如 `M = 125, K = 512` 需 256 週期）長於 128-beat AXI 讀取時間，權重讀取延遲就被完全遮蔽。
2. **2-Deep 管線化 `AR`/`R` 分離**：讀取引擎維護一個深度為 2 的在途長度佇列（`rfifo_cnt`、`rfifo_len0`、`rfifo_len1`）。當一筆資料需要拆成多個 AXI burst（例如 `K = 2048` 需拆為兩筆 256-beat burst，或跨 4 KB 邊界拆為兩筆）時，第二筆 `AR` 在第一筆 `R` 還沒結束前就已送出，省去中間整段 DDR 回應等待時間。
3. **非對齊 Byte Packer**：對於起始位址非 4-byte 對齊或長度非 4 倍數的讀取（如 `Attn × V` 的 `K = 125`），`pk_combined` 與 `rd_carry` 會在串流中即時拼接出 32-bit 字組，並在尾端自動補零，讓乘加陣列永遠看到對齊的 4-lane 資料。

### 2.5 6 級管線 TFLM Bit-Exact 重新量化器與背景排空

每當乘加陣列完成一個列群組（64 列）對第 `j` 欄的 32-bit 內積後，硬體將 64 個 32-bit 結果鎖存進 `dot_latch[0..63]`，隨後 `drain_active` 背景排空機就會以每週期 1 列的速度送入 `npu_requant`，同時主狀態機**立刻開始計算下一個列群組或下一欄的 MAC**。只要 `K_words >= 64`，排空過程會與下一次 MAC 運算完全重疊。

`npu_requant` 精確重現 TFLM 的雙重四捨五入邏輯：
1. **Stage 1**：以 DSP 計算 `zpB * a_row_sum[row]`。
2. **Stage 2**：加總 `dot + col_const + zpB * a_row_sum` 並執行 `left_shift`。
3. **Stage 3**：將 32-bit 有號數 `x` 與 32-bit 乘數 `quant_mult` 拆成四個 16-bit 部分積（`pp_hh`、`pp_hl`、`pp_lh`、`pp_ll`）在 DSP48E1 中平行相乘，確保高頻時序充裕。
4. **Stage 4**：重組精確 64-bit 有號積並執行 `SaturatingRoundingDoublingHighMul`（含 `INT32_MIN * INT32_MIN` 飽和特例）。
5. **Stage 5**：執行 `RoundingDivideByPOT`（依正負號精確處理四捨五入門檻 `threshold = (mask >> 1) + (x < 0 ? 1 : 0)`）。
6. **Stage 6**：加上 `zpOut` 並鉗制於 `[act_min, act_max]`，最後寫入 `C_OUT_BUF` 對應的 byte lane。

### 2.6 雙緩衝 `C_OUT_BUF` 與 4-Outstanding 非同步寫回引擎

在單緩衝設計中，NPU 算完一塊 N-tile（例如 `125 × 128 = 16 KB`）後，必須停下整個乘加陣列等待 125 列的 AXI 寫回與每一列的 `BVALID` 全部完成，才能開始算下一塊 N-tile。

為徹底消除這段閒置時間，我們實作了兩個協同機制：

1. **雙緩衝 `C_OUT_BUF`（`2 × 16 KB = 4 顆 BRAM36`）**：將原本 4,096 字組的輸出緩衝區倍增為兩塊 4,096 字組空間（透過高位位址 `c_comp_buf` 與 `wb_c_buf` 切換）。當指令為 `RUN_ASYNC_STORE` 時，主控制機在 `ST_RUN_DRAIN_ALL` 確認前一次寫回已完成且管線已排空後，發送 `wb_kick` 將當前算好的 `c_comp_buf` 交給獨立的寫回狀態機 `wb_state`，接著翻轉 `c_comp_buf <= ~c_comp_buf` 並**立刻拉高 `NPU_done` 返回 CPU**。此時 CPU 可以馬上載入下一塊 N-tile 的 bias 並啟動下一次 GEMM，讓第 `t` 塊的 DDR 寫回與第 `t+1` 塊的權重讀取＋MAC 運算完全並發。
2. **4-Outstanding 管線化 AXI4 寫回狀態機（`wb_state`）**：寫回引擎使用 `wb_b_pend` 計數器追蹤已發送但尚未收到 `BVALID` 的寫入交易數量。只要 `wb_b_pend < 4`，引擎送完一列的 `WLAST` 後無需等待 `BVALID`，立刻進入下一列的 `WB_AW` 發送下一筆位址與資料。以 FFN1 為例，每個 N-tile 寫回 125 列（每列 32 beats），最多可有 4 列同時在 SmartConnect 與 MIG 中排隊寫入。軟體驅動在非最後一塊 N-tile 呼叫 `npu_run_async_store`，在最後一塊 N-tile 呼叫阻塞式 `npu_run_store`，確保函式返回時所有資料均已 100% 寫入 DDR。

### 2.7 4-Lane 逐元素 SIMD、串流向量 DMA 與 512 通道線速 `EW_COL_SUM`

#### 4-Lane 逐元素 SIMD（`npu_ew_simd.v`）與 5 個片上向量庫（`vbuf0..vbuf4`）

為加速 LayerNorm、Residual ADD、4D Transpose 與 Embedding `GATHER`，我們在 NPU 內建了 5 個 `128 × 32-bit`（各 512 bytes，剛好容納 BERT 的 1 列 512 維向量）的片上儲存體 `vbuf0..vbuf4`，搭配 4 通道並行的 `npu_ew_simd` 管線（支援 `ADD`、`SUB`、`MUL`、`SQDIFF`，每週期吞吐 1 字組 = 4 個 INT8，與 TFLM 逐位元一致）：

- **`EW_DMA_LD` 同步求總和**：載入一整列 512 bytes 進指定 `vbuf` 的同時，硬體即時累加 512 個有號 byte 並回傳精確總和 `sum_x`。LayerNorm 載入 `X[r]` 後，無需再掃描一次就能直接算 `MEAN`。
- **`EW_VEC_OP` 支援 `no_write` 模式與即時總和**：計算 `SQUARED_DIFFERENCE(X[r], mean_v)` 時開啟 `no_write = true`，結果直接累加進 `vec_sum` 回傳 `sum_sq` 而不浪費儲存空間，其餘 `MUL5`、`MUL6`、`MUL7`、`SUB8`、`ADD9` 全數在 `vbuf0..vbuf4` 之間以每週期 4 bytes 串流完成，不觸碰 DDR。
- **非阻塞寫回 `EW_DMA_ST_ASYNC` 與 Per-Bank 讀取多工器**：`vbuf0..vbuf4` 的讀取埠各自獨立受多工器控制，當 `wb_state` 正在背景寫回某個 bank（例如 `vbuf3`）至 DDR 時，主狀態機可以同時對其他 bank（例如載入下一列至 `vbuf2` 或對 `vbuf2` 做 `SQDIFF`）執行 DMA 載入與向量運算；只有當指令存取到正在寫回中的同一個 bank 時，硬體狀態機（`ST_VLD_WAIT_WB` 或 `ST_VEC_WAIT_WB`）才會自動暫停等待寫回完成，確保零資料競爭。

#### 512 通道線速行加總引擎（`EW_COL_SUM` / `EW_CSUM_RD`）

在 6 層常數注意力層中，需要把 `V[125, 512]`（64 KB）的 125 列對每個通道 `c = 0..511` 垂直加總。若由 CPU 執行，會從 DDR 觸發 2,000 次 cold D-cache miss 並執行數萬次迴圈。

我們在 `NPU.v` 新增了一塊 `128 × 64-bit`（僅佔用 1 顆 BRAM36）的 `CSUM_RAM`，每個位址存放 4 個相鄰欄位的 `int16` 總和（`125 × [-128, 127]` 範圍為 `[-16000, +15875]`，完全不會超過 16-bit 有號數上限 `[-32768, +32767]`）：
- 執行 `EW_COL_SUM(v_addr, rows=125, words_per_row=128)` 時，2-deep 管線化 AXI 讀取引擎直接以 256-beat burst 串流讀取整個 64 KB 矩陣。
- 第 0 列（`cs_row_idx == 0`）直接寫入四個符號擴展的 byte，達成 **0 個初始化清除週期**；第 `1..124` 列在每個時脈週期利用預讀的 `csum_q` 同步完成 4 個 `int16` 加法並寫回。
- 結束後 CPU 只需透過 `EW_CSUM_RD` 讀取 256 次（每次取回 2 個欄位總和）並執行重新量化，CPU 從頭到尾不需讀取 `V` 的任何一個 byte，將單層 64 KB 加總壓縮至約 2 萬週期。

---

## 3. CPU 微架構時序最佳化與 75 MHz 收斂

因為最終評比為 `total_cycles / PLATFORM_CLOCK_HZ`，在符合 Spec（以 5 MHz 為步進、繞線後 `WNS/WHS/WPWS >= 0`）的前提下，將系統時脈從預設的 65 MHz 提升至 **75 MHz**（`Platform/sw/app/platform_config.h` 中設定 `PLATFORM_CLOCK_HZ = 75000000u`）即可直接帶來 **15.4% 的真實牆鐘加速**。

在 75 MHz（週期 13.333 ns）下，我們根據 Vivado 繞線後時序報告逐一定位並消除了系統中所有關鍵路徑瓶頸：

1. **D-cache 快速路徑位址多工解耦（`Platform/hw/srcs/sources_1/imports/MEM.v`）**
   - 原本 `dcache_daddr_o`、`dcache_data_o`、`dcache_mask_o` 由組合邏輯 `dispatch_is_fast | mem_fast_active` 切換。由於 `dispatch_is_fast` 依賴 `r_mem_ctrl` 的非對齊判斷，會先經過多級 LUT 與超過 100 的高扇出繞線，才送進 `dcache_pro` 的 tag/data RAM，再串接 tag 比對一路走到 `RAMB18E1/WEA`，形成全晶片最長路徑。
   - 因為慢速路徑的 `u_lsu` 與 `u_mmu` 皆為暫存器輸入，慢速請求在 `req_p` 當拍絕不會驅動 `dcache_pro`。我們新增 1-bit 暫存器 `mem_slow_active`（在慢速派發拍設 1、`lsu_writeback_valid` 清 0），並與 `u_mmu` 的三個暫存器輸出 `dcache_flush_o`、`dcache_invalidate_o`、`dcache_writeback_o` 合併為 `mem_slow_sel`（涵蓋 `u_mmu` 在 CBO 完成後額外維持 1 拍的暫存器輸出），使 `dcache_daddr_o` 直接由暫存器切出，大幅降低延遲同時維持 100% 週期精確的 CBO 行為。
2. **D-cache 寫入資料解耦與高扇出控制（`data_block32B.v`、`dcache_pro.v`、`Backend_top.v`）**
   - 在 `data_block32B.v` 中，原本 8 個 BRAM bank 的寫入資料 `data_i[0..7]`（共 256 bits）依賴 `cpu_wr` 選擇是否歸零，導致來自 tag 比對的關鍵訊號 `cpu_wr` 扇出高達約 320。因為當 `wea[i] == 4'b0000` 時 BRAM 不會寫入任何資料，改為 `data_i[i] = mem_wr ? mem_data_i[...] : cpu_data_i` 後將 `cpu_wr` 扇出降至 32。
   - 在 `dcache_pro.v` 中對 `cs`（`max_fanout = 32`）與 `cache_idx_i`（`max_fanout = 48`），以及在 `Backend_top.v` 中對 `redirect_flush`（`max_fanout = 32`）加上合成扇出上限屬性，驅動 Vivado 自動複製高扇出邏輯節點，縮短繞線延遲。
3. **NPU 逐元素 SIMD 管線切分（`Platform/hw/srcs/npu_ew_simd.v`）**
   - `npu_ew_lane` 原本將 42-bit 乘積左移、SRDHM 捨入與 `RoundingDivideByPOT` 放在同一個 Stage 2，成為 NPU 內部最緊路徑。將其拆分為 Stage 2a（左移 + SRDHM）與 Stage 2b（`RoundingDivideByPOT`）後，多出 1 級暫存器延遲但仍維持每週期 4 bytes 全速吞吐，大幅提升 NPU 時脈上限。
4. **NPU MAC 陣列與 CPU 前端/分支路徑收斂（`npu_mac_array.v`、`Backend_top.v`、`RAS.v`、`PipelineCtrl.v`、`icache_plus.v`、`lB_queue.v`）**
   - 移除 `npu_mac_array.v` 高扇出輸入暫存器上的 `valid_i` clock-enable，降低控制集合擁塞。
   - 簡化 `Backend_top.v` 中 `id_jalr_target` 的半週期路徑與 `control_target` 加法器、解耦 `RAS.v` 的 `stack[sp]` 寫入與 `redirect_flush`、移除 `PipelineCtrl.v` 中 `EX_clear` 與 `admit_stall` 對 `mem_confirmed_hit_i` 的長組合相依，並簡化 `icache_plus.v` 的輸出暫存器致能。

上述修改讓整體 75 MHz SoC 在 172,267 個時序端點上全部收斂，達成 **`WNS = +0.080 ns`、`WHS = +0.014 ns`、`WPWS = +0.206 ns`（0 違規）**。

---

## 4. 軟體協同設計、快取一致性與執行期圖優化

所有軟體修改均位於 `Platform/sw/project/` 與 `Platform/sw/tflm_patches/`，確保 TFLM 原生核心與評測介面維持一致。

### 4.1 GEMM 分塊排程與保守式區間快取一致性追蹤

#### `npu_gemm_int8` 分塊策略（`Platform/sw/project/npu_gemm.cc`）

對於任意維度 `(M, N, K)` 的 INT8 矩陣乘法：
- 計算 `k_words = ceil(K / 4)`，決定 `A_BUF` 每個 bank（1,024 字組）可容納的 64 列群組數 `max_groups = clamp(1024 / k_words, 1, 2)`，得到 `m_tile_max = max_groups * 64`。對 BERT-Medium 的所有 `K <= 2048` 與 `M = 125`，整個 `M` 維度都只需 1 個 M-tile 即可裝完。
- 依 `mt` 計算 `C_OUT_BUF`（4,096 字組）可容納的欄寬 `n_tile_max = clamp(4096 / mt, 1, 64) * 4`。當 `M = 125` 時 `n_tile_max = 128`，因此 `N = 512` 切為 4 塊 N-tile，`N = 2048` 切為 16 塊 N-tile。
- 載入一次 `A` 後，對前 `N-1` 塊 N-tile 呼叫 `npu_run_async_store`，對最後一塊呼叫阻塞式 `npu_run_store`，最大化重疊寫回與下一塊計算。

#### 內部區間感知快取一致性追蹤器（`DmaCleanRange` in `micro_graph.cc`）

CPU 透過 write-back D-cache 存取 DDR，而 NPU 透過 AXI DMA 直接讀寫 DDR。若 CPU 寫了某張量後未執行 `cbo.clean`，NPU 會讀到舊資料；若 NPU 寫了某輸出張量後未先執行 `cbo.clean + cbo.invalidate`，CPU 之後可能讀到 D-cache 中的過期資料，或稍後將過期 dirty line 驅逐回 DDR 覆蓋 NPU 剛寫好的結果。

若每個算子前後都盲目刷新整個 256 KB 張量，單次就會耗掉 8,000 條 `cbo` 指令。由於 TFLM 的 Tensor Arena 採用 16-byte 對齊，而本平台 cache line 為 32 bytes，我們設計了保守的 `DmaCleanRange` 追蹤表：
- 每個已由 NPU DMA 寫入的區間 `[start, end)` 除了記錄該區間在 DDR 中已是最新資料外，還精確計算 32-byte 內縮對齊區間 `[nodc_start, nodc_end)`，保證這段內部 cache line 完全不在 CPU D-cache 中。
- **NPU 寫 -> NPU 讀**：下游 `FULLY_CONNECTED`、`LayerNorm`、`ADD`、`Trans4D`、`EW_COL_SUM` 查詢 `DmaTrackIsCleanInDdr` 為真時，跳過全部 `cbo.clean`。
- **Arena 緩衝區重用（NPU 寫 -> NPU 再寫）**：`DmaTrackPrepareDmaOut` 發現 `[nodc_start, nodc_end)` 已不在 D-cache 時，只需對前後最多 2 條未對齊 32-byte 的邊界 cache line 呼叫 `npu_dcache_flush_line`，將原本 8,000 次 flush 壓縮為最多 2 次。
- **CPU 介入時保守撤銷**：只要任何 CPU 算子讀取該區間（對外擴展至 32-byte cache line 邊界檢查重疊），`DmaTrackOnCpuRead` 立刻清除 `nodc` 標記；只要 CPU 寫入該區間，`DmaTrackOnCpuWrite` 立刻移除整個 clean 紀錄，100% 杜絕任何快取一致性錯誤。

### 4.2 `PrepareSubgraphs()` 執行期數學等價圖優化（9 道 Pass）

在 `MicroGraph::PrepareSubgraphs()` 完成所有節點的 `prepare()` 之後，`AnalyzeSubgraph0()` 會對 Subgraph 0 執行一次靜態/量化參數分析，建立 `g_opt_mode[]` 執行計畫表。所有判斷皆於執行期動態依據模型拓樸與量化參數推導，**對任意輸入（包含所有未知隱藏測資）皆 100% 維持逐位元完全等價**。

#### Pass 1 與 Pass 2：前向常數輸出偵測與後向死碼消除（DCE）
- 掃描所有雙輸入 INT8 `MUL` 與 `SUB` 節點。若其中一個輸入為常數標量，則窮舉另一個輸入全部 256 種可能值（`-128..127`），用與 TFLM 完全一致的定點運算驗證輸出是否恆為同一個常數 `c`。若成立，標記為 `kOptConstFill` 並標記輸出張量為常數。
- 在 BERT-Medium 中，有 6 層 Transformer 的注意力縮放 `MUL` 對所有 256 種 INT8 輸入皆輸出同一常數。
- 接著從子圖輸出反向追蹤資料相依性（Pass 2）。因為上述 6 層的 `MUL` 輸出不依賴上游輸入，其專屬上游 `FC(Q)`、`FC(K)`、對應的 `RESHAPE`/`TRANSPOSE` 以及 `Q·K^T` `BATCH_MATMUL` 全部沒有任何存活消費者，直接標記為 `kOptSkip` 安全跳過。

#### Pass 3：最後一層 `[CLS]` 第 0 列反向傳播
- 偵測模型尾端的 `STRIDED_SLICE`（檢查其常數 `begin`/`end`/`stride` 與 mask，確認僅沿序列軸擷取 index 0，即 `[0:1]`）。
- 從該節點反向傳播「僅需第 0 列（`row0_live`）」標記至相容的列獨立算子（`FULLY_CONNECTED`、`ADD`、`SUB`、`MUL`、`SQUARED_DIFFERENCE`、`RSQRT` 及對最後一軸取平均的 `MEAN`）。
- 凡是輸出僅供第 0 列使用且無人讀取其餘 124 列的算子，標記為 `kOptRow0Only`，透過 `g_npu_active_rows = 1` 僅計算第 0 列（如第 7 層的 FFN1、FFN2、LayerNorm 與 ADD 計算量直接降為原本的 1/125）。

#### Pass 4：6 層常數注意力單列折疊與直通 `V -> W_O`（`kOptDirectConstAttnV`）
- 對於 Pass 1 標記為常數輸出的 6 層注意力，由於 `MUL` 輸出為全常數，加上沿最後一軸廣播的 `attention_mask` 與常數後送入 `SOFTMAX`，其 8 個頭與 125 個 query 列在數學上必定完全相同。
- 因此 `ADD + ADD + SOFTMAX` 只需計算 1 列（125 bytes）。
- 更進一步，這 6 層的 `Attn × V` 本質上是將同一組 125 個權重對 `V[125, 512]` 做跨列加權總和。我們將 `V` 後方的 `RESHAPE + TRANSPOSE(0,2,1,3)` 以及 `BMM` 後方的 `TRANSPOSE(0,2,1,3) + RESHAPE` 四個搬移算子全部標記為 `kOptSkip`，並將 `BMM` 改派至 `RunDirectConstAttnV`：
  - 執行期檢查 125 個 softmax 權重是否一致（`uniform_w`）。
  - 若一致且有效權重 `aw != 0`，直接對留在 DDR 中的 `V[125, 512]` 呼叫硬體 `npu_ew_col_sum`，透過 `npu_ew_csum_rd` 讀出 512 個精確欄位和並直接重新量化出 `W_O` 的單列 512 bytes 輸入。
  - 若權重非全相同（例如含 padding 的輸入），自動執行完整加權總和，對任意 `attention_mask` 皆 100% 精準。

#### Pass 5：動態注意力融合縮放＋Softmax（`RunFusedAttnMulSoftmax`）
- 對其餘 2 層動態注意力（第 1 層與第 4 層），檢查 `MUL(scalar) -> ADD(c1) -> ADD(c2) -> SOFTMAX(diff_min == 0, out_zp == -128)` 模式，並窮舉 256 種輸入驗證兩個 `ADD` 均為恆等映射（`EvalAddInt8(x, c) == x`）。
- 在 `PrepareSubgraphs()` 中預先建好 `SmPrecomp` 查表結構（包含 `mul_lut[256]`、單調遞增下界表 `lo_for_val[256]`，以及 125 筆 `GetReciprocal` 結果 `val_for_cnt[0..125]`），避免執行期重算任何倒數或乘法查表。
- 由於 `diff_min == 0`，只有等於列最大值 `max_v` 的位置會有非零機率，其餘全為 `-128`。執行時先對齊 4-byte 邊界，以 32-bit 字組一次讀入 4 個 byte，利用單分支快速過濾器 `if (v > raw_sec)`（95% 以上元素直接略過）同時追蹤最大值 `raw_max` 與次大值 `raw_sec`。若唯一最大（`raw_sec < raw_lo`），直接用 32-bit `fast_memset` 填滿 `-128` 再寫入單一峰值；若出現平手，採原地安全迴圈覆寫（避免 TFLM 記憶體規劃器將輸出與輸入位址重疊時誤清輸入）。

#### Pass 6：硬體串流融合 LayerNorm 與零浮點預建門檻表（`RunFusedLayerNorm`）
- 辨識完整的 10 算子 LayerNorm 子圖（`MEAN -> SQUARED_DIFFERENCE -> MEAN -> ADD -> RSQRT -> MUL -> MUL -> MUL -> SUB -> ADD`），將 10 個算子融合為單一逐列管線，省去 9 份共 `9 × 64 KB = 576 KB` 的 DDR 中間張量讀寫。
- **消除所有執行期軟體浮點運算（`LnPrecomp`）**：經檢查模型中全部 34 個 `MEAN` 的輸入輸出量化尺度皆不同，原本每列需執行 2 次軟體浮點 `TfLiteRound`（全模型共 4,002 次/樣本）與多次浮點 `RSQRT`。因為 `sum_x` 與 `sum_sq` 皆為整數且 `EvalMeanFloatExact(sum)` 對 `sum` 嚴格單調不減，我們在 `PrepareSubgraphs()` 透過二分搜尋預先為每個 `MEAN` 建好 255 個精確整數切換門檻 `thr[1..255]`，同時將 `ADD(eps)` 與 `EvalRsqrtInt8Fast` 合併預建為 256 bytes 的 `var_to_inv_std[256]`。
- 執行期透過 8 步展開的整數比較 `EvalMeanFromThr`（約 25 週期、0 浮點指令）與 1 次陣列查表即可取得 100% IEEE-754 位元等價的 `mean_v`、`var_v` 與 `inv_std`。
- 每層 LayerNorm 僅在開頭載入一次 `gamma -> vbuf0` 與 `beta -> vbuf1`，接著逐列執行 `EW_DMA_LD(2, X[r])`、`SQDIFF(no_write)`、`MUL5/6/7`、`SUB8`、`ADD9`，最後以 `npu_ew_dma_st_async(3, Y[r])` 非阻塞寫回，讓第 `r` 列的 DDR 寫回與第 `r+1` 列的 `X[r+1]` 載入及 `SQDIFF` 完全重疊。

#### Pass 7：硬體串流 DMA Residual ADD 與 `W_O` 第 0 列廣播融合（`RunDmaAdd`）
- 辨識最後一維為 512 的等尺寸 INT8 `ADD`，改以 `vbuf2`、`vbuf3` 讀入兩路輸入，並以 `vbuf0` 與 `vbuf4` 交錯（ping-pong）承接 `EW_VEC_OP(ADD)` 的輸出與 `EW_DMA_ST_ASYNC` 非阻塞寫回。
- 對於常數注意力層中由 `W_O` 輸出的同列廣播張量（`kOptBroadcastRow0`），若其唯一消費者是 Residual `ADD`，直接將 `W_O` 降回 `kOptRow0Only`（免除 64 KB 複製），並由 `RunDmaAdd` 僅在開頭載入該單列 512 bytes 一次至 `vbuf2`（或 `vbuf3`），後續 125 列直接重複取用。

#### Pass 8：4-Bank Ping-Pong 硬體 DMA 4D 轉置與 `Attn × V` 單次轉置融合
- 將動態注意力層中相鄰的 `RESHAPE + TRANSPOSE(0,2,1,3)` 融合為 `RunDmaTrans4D`，以 `vbuf0..vbuf3` 四庫輪替呼叫 `EW_DMA_LD` 與 `EW_DMA_ST_ASYNC`，讓張量全程留在 DDR 不污染 D-cache。若 TFLM 的貪婪記憶體規劃器因跳過 `RESHAPE` 而讓 `src` 與 `dst` 位址重疊，`RunDmaTrans4D` 會在執行期偵測重疊並自動借用被跳過的 `RESHAPE` 獨立緩衝區 `mid_t` 作為安全中繼。
- 針對第 1 層與第 4 層餵入 `Attn × V`（`BATCH_MATMUL`，`adj_x = false, adj_y = false`）的 `V` 路徑，原本會先將 `V_raw[125, 8, 64]` 轉置為 `[8, 125, 64]`，接著 `batch_matmul.cc` 又馬上將其轉置為 `[8, 64, 125]`。在記憶體佈局上，`[8, 64, 125]` 其實等價於 `[512, 125]`，也就是 `V_raw[125, 512]` 的單次轉置。Pass 8 偵測到此模式後直接跳過中間的 `RESHAPE` 與 `TRANSPOSE`，透過 `g_npu_bmm_rhs_vraw` 讓 `batch_matmul.cc` 以 32-bit 字組分塊一次完成 `[125, 512] -> [512, 125]` 轉置。

#### Pass 9：硬體 DMA Embedding `GATHER`（`RunDmaGather`）
- 模型開頭的 `GATHER` 會依 125 個 `input_ids` 從 30,522 × 512 的詞嵌入表中隨機抽取 125 列（64 KB）。
- `RunDmaGather` 驗證所有索引皆在合法範圍內後，以 `vbuf0` 與 `vbuf1` 兩庫 ping-pong 呼叫 `EW_DMA_LD` 與 `EW_DMA_ST_ASYNC`，直接由 DDR 搬至 DDR 並標記 `DmaTrackOnDmaWrite`。這同時消除了 CPU 2,000 次隨機 cold D-cache miss，以及下一層位置編碼 `ADD` 的 2,000 次 `cbo.clean`。

### 4.3 通用整數定點加速函式（`fast_quant.h` 與 TFLM Patches）

在 `Platform/sw/project/fast_quant.h` 中，我們實作了內聯的 RV32IM 最佳化定點函式（`fast_srdhm`、`fast_rdbpot`、`fast_mul_quant`、`fast_clamp_i8`、`fast_memcpy`、`fast_memset`），並套用於 `fully_connected.h`、`batch_matmul.h`、`add.h`、`sub.h`、`mul.h`、`reduce.h`、`softmax.h`、`transpose.h`、`elementwise.cc`、`squared_difference.cc` 與 `reshape.cc` 等補丁檔案中，加速所有留在 CPU 端的控制與收尾算子（如 `TANH`、`QUANTIZE`、`DEQUANTIZE`、`CAST` 等）。

---

## 5. 驗證方法、資源使用率、時序與實測效能

### 5.1 驗證流程

1. **RTL 週期精確 Verilator 測試平台**：建立包含多筆在途交易 AXI4 從端模擬器（支援 4-deep 讀寫佇列、隨機 stall、4 KB 邊界檢查與 `WLAST` 斷言）的測試程式，通過全部 17 項測資且 100% 逐位元一致，涵蓋非對齊奇數維度 GEMM、BERT 實際張量形狀（`125×125×64`、`125×64×125`、`125×128×512`、`125×64×2048`、`1×2×512`）、4 通道逐元素 SIMD、串流 LayerNorm、4-tile 非同步雙緩衝 GEMM、512 通道 `EW_COL_SUM` 與 ping-pong 非同步 ADD。
2. **Arty A7-100T 實機全模型驗證**：透過平台內建 `t` 選單執行 `bert_medium_int8.tflite` 全部 5 筆公開測資，與黃金輸出逐筆比對（誤差容忍度 `0.000100`）。

### 5.2 Arty A7-100T Post-Route 資源使用率與 75 MHz 時序報告

以下數據取自 Vivado 2024.1 繞線後報告（`Platform/build/reports/post_route_timing_summary.rpt`、`post_route_utilization_top.rpt` 與 `post_route_utilization_npu.rpt`）：

| 項目 | 使用量 | 總資源 | 使用率 |
| :--- | :--- | :--- | :--- |
| Top SoC Slice LUTs | 46,700 | 63,400 | 73.66% |
| Top SoC Slice Registers (FFs) | 45,363 | 126,800 | 35.78% |
| Top SoC Block RAM Tile | 96 | 135 | 71.11% |
| NPU Module LUTs | 18,285 | 63,400 | 28.84% |
| NPU Module FFs | 15,777 | 126,800 | 12.44% |
| NPU Module BRAM | 73 RAMB36 + 8 RAMB18 | 135 | 57.04% |
| NPU Module DSP48E1 | 174 | 240 | 72.50% |

| 時序指標（75 MHz / 13.333 ns） | 最差餘裕（Slack） | 總違規（TNS / THS / TPWS） | 違規端點數 |
| :--- | :--- | :--- | :--- |
| Setup（WNS） | `+0.080 ns` | `0.000 ns` | `0 / 172,267` |
| Hold（WHS） | `+0.014 ns` | `0.000 ns` | `0 / 172,111` |
| Pulse Width（WPWS） | `+0.206 ns` | `0.000 ns` | `0 / 54,381` |

### 5.3 Arty A7-100T 實機效能演進紀錄（5 筆樣本總計）

| 里程碑版本 | 核心優化項目 | 時脈 | 5 筆累積週期數 | 總耗時（ms） | 相對純軟體加速倍數 | 驗證結果 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pure SW Baseline | 原始純 CPU TFLM 推論 | 65 MHz | 263,170,316,212 | 4,048,774 ms | 1.0× | 5/5 PASS |
| v1 | 128 MAC/cycle NPU（僅加速 GEMM） | 65 MHz | 17,383,707,221 | 267,441 ms | 15.1× | 5/5 PASS |
| v2-A | 加上軟體非 GEMM 加速與快取最佳化 | 65 MHz | 2,385,394,055 | 36,698 ms | 110.3× | 5/5 PASS |
| v2-B | 升級 256 MAC/cycle 雙列打包 DSP 與 4-lane EW SIMD | 65 MHz | 1,075,260,842 | 16,542 ms | 244.8× | 5/5 PASS |
| v3-B | 6 層常數注意力折疊、最後一層 `[CLS]` 裁切、融合 LN/SM | 65 MHz | 503,765,294 | 7,750 ms | 522.4× | 5/5 PASS |
| v4 | 75 MHz 時脈提升、256 KB `A_BUF`、硬體串流 DMA LN/ADD | 75 MHz | 301,488,532 | 4,019 ms | 1,007.4× | 5/5 PASS |
| v4.2 | 直通 `V -> W_O`、`W_O` 融合廣播、DMA 4D 轉置、內部區間快取追蹤 | 75 MHz | 231,551,901 | 3,087 ms | 1,311.6× | 5/5 PASS |
| v5 | Contiguous `LOAD_A`、2-deep AR/R、雙緩衝非同步寫回、線速 `EW_COL_SUM`、ping-pong 非同步向量寫回與 DMA `GATHER` | 75 MHz | 189,921,982 | 2,532 ms | 1,599.0× | 5/5 PASS |
| **v5.1（最終提交版）** | **預建零浮點 LN/SM 查表、`Attn × V` 單次轉置融合與 75 MHz 0 違規時序收斂（`WNS +0.080 ns`）** | **75 MHz** | **166,433,953** | **2,219 ms** | **1,824.6×** | **5/5 PASS** |
