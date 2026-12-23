`timescale 1ns / 1ps

// =============================================================================
// BERT-Medium INT8 GEMM + Elementwise SIMD NPU (v2-B)
//   - GEMM Engine (funct3 == 6):
//       * 64-row x 4-K-lane (= 256 INT8 MACs/cycle) dual-packed DSP48E1 array
//       * 64-bank A_BUF (64 x 512x32b = 128 KB, 64 BRAM18 = 32 BRAM36)
//       * Ping-pong double-buffered B_BUF (overlaps AXI prefetch with compute)
//       * 6-stage pipelined bit-exact TFLM double-rounding requantizer
//       * 16 KB C_OUT_BUF with byte-accurate unaligned AXI4 burst writeback
//   - Elementwise 4-Lane SIMD Engine (funct3 == 5):
//       * funct7 == 0: EW_CFG_OFF  rs1={off2[15:0], off1[15:0]},
//                                  rs2={act_max[7:0], act_min[7:0], out_off[15:0]}
//       * funct7 == 1: EW_CFG_IN1  rs1=in1_mult, rs2={lshift[15:0], in1_rshift[15:0]}
//       * funct7 == 2: EW_CFG_IN2  rs1=in2_mult, rs2=in2_rshift[15:0]
//       * funct7 == 3: EW_CFG_OUT  rs1=out_mult, rs2=out_shift (signed)
//       * funct7 == 4: EW_ADD4     rs1=a4, rs2=b4 -> 4x bit-exact int8 Add
//       * funct7 == 5: EW_SUB4     rs1=a4, rs2=b4 -> 4x bit-exact int8 Sub
//       * funct7 == 6: EW_MUL4     rs1=a4, rs2=b4 -> 4x bit-exact int8 Mul
//       * funct7 == 7: EW_SQDIFF4  rs1=a4, rs2=b4 -> 4x bit-exact int8 SqDiff
//   - Legacy scalar test (funct3 == 0): NPU_out = rs1 + rs2 + funct7
// =============================================================================
module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    output     [31:0] M_AXI_AWADDR,
    output     [ 7:0] M_AXI_AWLEN,
    output     [ 2:0] M_AXI_AWSIZE,
    output     [ 1:0] M_AXI_AWBURST,
    output            M_AXI_AWLOCK,
    output     [ 3:0] M_AXI_AWCACHE,
    output     [ 2:0] M_AXI_AWPROT,
    output     [ 3:0] M_AXI_AWQOS,
    output     [15:0] M_AXI_AWUSER,
    output            M_AXI_AWVALID,
    input             M_AXI_AWREADY,
    // W Channel
    output     [31:0] M_AXI_WDATA,
    output     [ 3:0] M_AXI_WSTRB,
    output            M_AXI_WLAST,
    output            M_AXI_WVALID,
    input             M_AXI_WREADY,

    // B Channel
    input      [ 1:0] M_AXI_BRESP,
    input             M_AXI_BVALID,
    output            M_AXI_BREADY,

    // AR Channel
    output     [31:0] M_AXI_ARADDR,
    output     [ 7:0] M_AXI_ARLEN,
    output     [ 2:0] M_AXI_ARSIZE,
    output     [ 1:0] M_AXI_ARBURST,
    output            M_AXI_ARLOCK,
    output     [ 3:0] M_AXI_ARCACHE,
    output     [ 2:0] M_AXI_ARPROT,
    output     [ 3:0] M_AXI_ARQOS,
    output     [15:0] M_AXI_ARUSER,
    output            M_AXI_ARVALID,
    input             M_AXI_ARREADY,

    // R Channel
    input      [ 3:0] M_AXI_RID,
    input      [31:0] M_AXI_RDATA,
    input      [ 1:0] M_AXI_RRESP,
    input             M_AXI_RLAST,
    input             M_AXI_RVALID,
    output            M_AXI_RREADY
);
    // -------------------------------------------------------------------------
    // GEMM Configuration Registers
    // -------------------------------------------------------------------------
    reg [7:0]         cfg_M;           // 1..128
    reg [8:0]         cfg_N;           // 1..256
    reg [11:0]        cfg_K;           // 1..2048
    reg [9:0]         cfg_K_words;     // ceil(K/4), 1..512
    reg [6:0]         cfg_N_words;     // ceil(N/4), 1..64
    reg [1:0]         cfg_num_groups;  // ceil(M/64), 1..2

    reg signed [15:0] cfg_zpA;
    reg signed [15:0] cfg_zpB;
    reg signed [15:0] cfg_zpOut;
    reg signed [7:0]  cfg_act_min;
    reg signed [7:0]  cfg_act_max;
    reg signed [31:0] cfg_zpAB;

    reg signed [31:0] cfg_quant_mult;
    reg [4:0]         cfg_lshift;
    reg [4:0]         cfg_rshift;

    reg [31:0]        cfg_a_stride;
    reg [31:0]        cfg_b_stride;
    reg [31:0]        cfg_c_stride;
    reg               cfg_bias_en;
    reg [31:0]        last_err;

    // -------------------------------------------------------------------------
    // Elementwise SIMD Configuration & Unit
    // -------------------------------------------------------------------------
    reg signed [15:0] ew_off1, ew_off2, ew_out_off;
    reg signed [7:0]  ew_act_min, ew_act_max;
    reg signed [31:0] ew_in1_mult, ew_in2_mult, ew_out_mult;
    reg [4:0]         ew_in1_rshift, ew_in2_rshift, ew_lshift;
    reg [4:0]         ew_out_lshift, ew_out_rshift;

    reg               ew_start;
    reg [1:0]         ew_op;
    reg [31:0]        ew_a4, ew_b4;
    wire              ew_done;
    wire [31:0]       ew_out4;

    npu_ew_simd u_ew (
        .clk          (clk),
        .rst_n        (rst_n),
        .start_i      (ew_start),
        .op_i         (ew_op),
        .a4_i         (ew_a4),
        .b4_i         (ew_b4),
        .off1_i       (ew_off1),
        .off2_i       (ew_off2),
        .in1_mult_i   (ew_in1_mult),
        .in1_rshift_i (ew_in1_rshift),
        .in2_mult_i   (ew_in2_mult),
        .in2_rshift_i (ew_in2_rshift),
        .lshift_i     (ew_lshift),
        .out_mult_i   (ew_out_mult),
        .out_lshift_i (ew_out_lshift),
        .out_rshift_i (ew_out_rshift),
        .out_off_i    (ew_out_off),
        .act_min_i    (ew_act_min),
        .act_max_i    (ew_act_max),
        .done_o       (ew_done),
        .out4_o       (ew_out4)
    );

    // -------------------------------------------------------------------------
    // On-Chip Memories
    // -------------------------------------------------------------------------
    // A_BUF: 64 banks x 1024x32-bit (64 BRAM36 = 256 KB)
    reg  [63:0] abuf_we_mask;
    reg  [9:0]  abuf_waddr;
    reg  [31:0] abuf_wdata;
    reg         abuf_re;
    reg  [9:0]  abuf_raddr;
    wire [64*32-1:0] abuf_rdata_flat;

    genvar b_idx;
    generate
        for (b_idx = 0; b_idx < 64; b_idx = b_idx + 1) begin : g_abuf
            npu_abuf_bank u_abank (
                .clk   (clk),
                .we    (abuf_we_mask[b_idx]),
                .waddr (abuf_waddr),
                .wdata (abuf_wdata),
                .re    (abuf_re),
                .raddr (abuf_raddr),
                .rdata (abuf_rdata_flat[b_idx*32 +: 32])
            );
        end
    endgenerate

    // A row sums: 128 x signed 20-bit
    reg signed [19:0] a_row_sum [0:127];

    // B_BUF: Ping-pong 2 x 512x32-bit (1 BRAM36 total)
    (* ram_style = "block" *) reg [31:0] b_buf0 [0:511];
    (* ram_style = "block" *) reg [31:0] b_buf1 [0:511];
    reg        b_buf0_we, b_buf1_we;
    reg [8:0]  b_waddr;
    reg [31:0] b_wdata;
    reg        b_re;
    reg [8:0]  b_raddr;
    reg [31:0] b_rdata0, b_rdata1;
    reg        b_comp_buf;
    reg        b_comp_buf_d1;
    reg signed [19:0] b_col_sum [0:1];

    always @(posedge clk) begin
        if (b_buf0_we) b_buf0[b_waddr] <= b_wdata;
        if (b_buf1_we) b_buf1[b_waddr] <= b_wdata;
        if (b_re) begin
            b_rdata0 <= b_buf0[b_raddr];
            b_rdata1 <= b_buf1[b_raddr];
        end
    end
    wire [31:0] b_mac_word = b_comp_buf_d1 ? b_rdata1 : b_rdata0;

    // BIAS_BUF: 256 x signed 32-bit (1 BRAM18)
    (* ram_style = "block" *) reg signed [31:0] bias_buf [0:255];
    reg               bias_we;
    reg [7:0]         bias_waddr;
    reg signed [31:0] bias_wdata;
    reg               bias_re;
    reg [7:0]         bias_raddr;
    reg signed [31:0] bias_q;

    always @(posedge clk) begin
        if (bias_we) bias_buf[bias_waddr] <= bias_wdata;
        if (bias_re) bias_q <= bias_buf[bias_raddr];
    end

    // C_OUT_BUF: 4 byte-lane banks x 4096x8-bit (2 BRAM36 = 16 KB)
    (* ram_style = "block" *) reg [7:0] c_buf0 [0:4095];
    (* ram_style = "block" *) reg [7:0] c_buf1 [0:4095];
    (* ram_style = "block" *) reg [7:0] c_buf2 [0:4095];
    (* ram_style = "block" *) reg [7:0] c_buf3 [0:4095];
    wire        req_out_valid;
    wire [11:0] req_out_waddr;
    wire [1:0]  req_out_lane;
    wire signed [7:0] req_out_byte;
    reg         c_re;
    reg  [11:0] c_raddr;
    reg  [31:0] c_rdata;

    always @(posedge clk) begin
        if (req_out_valid) begin
            case (req_out_lane)
                2'd0: c_buf0[req_out_waddr] <= req_out_byte;
                2'd1: c_buf1[req_out_waddr] <= req_out_byte;
                2'd2: c_buf2[req_out_waddr] <= req_out_byte;
                2'd3: c_buf3[req_out_waddr] <= req_out_byte;
            endcase
        end
        if (c_re) begin
            c_rdata <= {c_buf3[c_raddr], c_buf2[c_raddr], c_buf1[c_raddr], c_buf0[c_raddr]};
        end
    end

    // VBUF[0..4]: 5 x 128x32-bit (512B each = 2.5 KB) for 1-word/cycle streaming EW & LayerNorm
    (* ram_style = "block" *) reg [31:0] vbuf0 [0:127];
    (* ram_style = "block" *) reg [31:0] vbuf1 [0:127];
    (* ram_style = "block" *) reg [31:0] vbuf2 [0:127];
    (* ram_style = "block" *) reg [31:0] vbuf3 [0:127];
    (* ram_style = "block" *) reg [31:0] vbuf4 [0:127];
    reg  [4:0]  vbuf_we;
    reg  [6:0]  vbuf_waddr;
    reg  [31:0] vbuf_wdata;
    reg         vbuf_re;
    reg  [6:0]  vbuf_raddr;
    reg  [31:0] vbuf_q0, vbuf_q1, vbuf_q2, vbuf_q3, vbuf_q4;

    always @(posedge clk) begin
        if (vbuf_we[0]) vbuf0[vbuf_waddr] <= vbuf_wdata;
        if (vbuf_we[1]) vbuf1[vbuf_waddr] <= vbuf_wdata;
        if (vbuf_we[2]) vbuf2[vbuf_waddr] <= vbuf_wdata;
        if (vbuf_we[3]) vbuf3[vbuf_waddr] <= vbuf_wdata;
        if (vbuf_we[4]) vbuf4[vbuf_waddr] <= vbuf_wdata;
        if (vbuf_re) begin
            vbuf_q0 <= vbuf0[vbuf_raddr];
            vbuf_q1 <= vbuf1[vbuf_raddr];
            vbuf_q2 <= vbuf2[vbuf_raddr];
            vbuf_q3 <= vbuf3[vbuf_raddr];
            vbuf_q4 <= vbuf4[vbuf_raddr];
        end
    end

    // -------------------------------------------------------------------------
    // MAC Array (64 rows x 4 K-lanes = 256 MACs/cycle, 128 DSP48E1)
    // -------------------------------------------------------------------------
    reg        mac_in_valid, mac_in_first, mac_in_last;
    wire       mac_done;
    wire [64*32-1:0] mac_dots_flat;

    npu_mac_array #(.NUM_PAIRS(32)) u_mac (
        .clk          (clk),
        .rst_n        (rst_n),
        .valid_i      (mac_in_valid),
        .first_i      (mac_in_first),
        .last_i       (mac_in_last),
        .a_words_flat (abuf_rdata_flat),
        .b_word       (b_mac_word),
        .done_o       (mac_done),
        .dots_flat    (mac_dots_flat)
    );

    // -------------------------------------------------------------------------
    // Epilogue Drain & 6-Stage Pipelined Bit-Exact Requantizer
    // -------------------------------------------------------------------------
    reg               drain_active;
    reg [6:0]         drain_cnt;       // 0..63
    reg [6:0]         drain_limit;     // 1..64 valid rows in this group
    reg [6:0]         drain_row_idx;   // 0..127
    reg [11:0]        drain_c_waddr;
    reg [1:0]         drain_c_lane;
    reg signed [31:0] drain_col_const;
    reg signed [31:0] dot_latch [0:63];

    wire [6:0] drain_rem = drain_limit - drain_cnt;
    wire       req_busy;

    npu_requant u_requant (
        .clk           (clk),
        .rst_n         (rst_n),
        .valid_i       (drain_active),
        .c_word_addr_i (drain_c_waddr),
        .c_byte_lane_i (drain_c_lane),
        .dot_i         (dot_latch[drain_cnt[5:0]]),
        .a_row_sum_i   (a_row_sum[drain_row_idx]),
        .col_const_i   (drain_col_const),
        .zpB_i         (cfg_zpB),
        .quant_mult_i  (cfg_quant_mult),
        .left_shift_i  (cfg_lshift),
        .right_shift_i (cfg_rshift),
        .zpOut_i       (cfg_zpOut),
        .act_min_i     (cfg_act_min),
        .act_max_i     (cfg_act_max),
        .valid_o       (req_out_valid),
        .c_word_addr_o (req_out_waddr),
        .c_byte_lane_o (req_out_lane),
        .byte_o        (req_out_byte),
        .busy_o        (req_busy)
    );

    // -------------------------------------------------------------------------
    // Unified AXI4 Read Sub-FSM (handles LOAD_A row, LOAD_B col, LOAD_BIAS)
    // -------------------------------------------------------------------------
    localparam [2:0] RD_IDLE  = 3'd0,
                     RD_AR    = 3'd1,
                     RD_DATA  = 3'd2,
                     RD_DRAIN = 3'd3,
                     RD_FLUSH = 3'd4,
                     RD_DONE  = 3'd5;

    localparam [1:0] RMODE_A    = 2'd0,
                     RMODE_B    = 2'd1,
                     RMODE_BIAS = 2'd2,
                     RMODE_VBUF = 2'd3;

    reg [2:0]  rd_state;
    reg [1:0]  rd_mode;
    reg [5:0]  rd_a_bank;
    reg [9:0]  rd_a_base_word;
    reg [6:0]  rd_a_row_idx;
    reg        rd_b_buf;
    reg [2:0]  rd_vbuf_id;

    reg [31:0] rd_cur_addr;
    reg [1:0]  rd_start_off;
    reg [10:0] rd_words_left;
    reg [11:0] rd_bytes_rem;
    reg [8:0]  rd_burst, rd_beat;
    reg [9:0]  rd_out_word;
    reg [23:0] rd_carry;
    reg [1:0]  rd_have_bytes;
    reg        rd_first_beat;
    reg        rd_err;
    reg signed [19:0] rd_sum;

    reg        rd_start_cmd;
    reg [1:0]  rd_start_mode;
    reg [31:0] rd_start_addr;
    reg [11:0] rd_start_bytes;
    reg [5:0]  rd_start_abank;
    reg [9:0]  rd_start_abase;
    reg [6:0]  rd_start_arow;
    reg        rd_start_bbuf;
    reg [2:0]  rd_start_vbuf;

    wire rd_done_pulse = (rd_state == RD_DONE);

    wire [10:0] rd_page_words = 11'd1024 - {1'b0, rd_cur_addr[11:2]};
    wire [10:0] rd_cap_words  = (rd_words_left > 11'd256) ? 11'd256 : rd_words_left;
    wire [8:0]  rd_next_burst = (rd_cap_words > rd_page_words) ? rd_page_words[8:0] : rd_cap_words[8:0];

    reg [2:0]  pk_in_bytes;
    reg [31:0] pk_in_shifted;
    reg [2:0]  pk_take;
    reg [31:0] pk_in_masked;
    reg [55:0] pk_combined;
    reg [2:0]  pk_tot;
    reg        pk_emit_now;
    reg [31:0] pk_emit_word;
    reg [23:0] pk_next_carry;
    reg [1:0]  pk_next_have;
    reg        pk_need_tail;
    reg signed [10:0] pk_beat_sum;

    always @(*) begin
        if (rd_first_beat) begin
            pk_in_bytes   = 3'd4 - {1'b0, rd_start_off};
            pk_in_shifted = M_AXI_RDATA >> ({rd_start_off, 3'd0});
        end else begin
            pk_in_bytes   = 3'd4;
            pk_in_shifted = M_AXI_RDATA;
        end

        if ({9'd0, pk_in_bytes} > rd_bytes_rem)
            pk_take = rd_bytes_rem[2:0];
        else
            pk_take = pk_in_bytes;

        case (pk_take)
            3'd0: pk_in_masked = 32'h00000000;
            3'd1: pk_in_masked = {24'd0, pk_in_shifted[7:0]};
            3'd2: pk_in_masked = {16'd0, pk_in_shifted[15:0]};
            3'd3: pk_in_masked = {8'd0,  pk_in_shifted[23:0]};
            default: pk_in_masked = pk_in_shifted;
        endcase

        pk_beat_sum = {{3{pk_in_masked[7]}},  pk_in_masked[7:0]}   +
                      {{3{pk_in_masked[15]}}, pk_in_masked[15:8]}  +
                      {{3{pk_in_masked[23]}}, pk_in_masked[23:16]} +
                      {{3{pk_in_masked[31]}}, pk_in_masked[31:24]};

        case (rd_have_bytes)
            2'd0: pk_combined = {24'd0, pk_in_masked};
            2'd1: pk_combined = {16'd0, pk_in_masked, rd_carry[7:0]};
            2'd2: pk_combined = {8'd0,  pk_in_masked, rd_carry[15:0]};
            2'd3: pk_combined = {       pk_in_masked, rd_carry[23:0]};
        endcase

        pk_tot = {1'b0, rd_have_bytes} + pk_take;
        pk_need_tail = 1'b0;

        if (pk_tot >= 3'd4) begin
            pk_emit_now   = 1'b1;
            pk_emit_word  = pk_combined[31:0];
            pk_next_carry = pk_combined[55:32];
            pk_next_have  = pk_tot[1:0];
            if ((rd_bytes_rem == {9'd0, pk_take}) && (pk_tot > 3'd4)) begin
                pk_need_tail = 1'b1;
            end
        end else begin
            if (rd_bytes_rem == {9'd0, pk_take}) begin
                pk_emit_now   = (pk_tot != 3'd0);
                pk_emit_word  = pk_combined[31:0];
                pk_next_carry = 24'd0;
                pk_next_have  = 2'd0;
            end else begin
                pk_emit_now   = 1'b0;
                pk_emit_word  = 32'd0;
                pk_next_carry = pk_combined[23:0];
                pk_next_have  = pk_tot[1:0];
            end
        end
    end

    always @(*) begin
        abuf_we_mask = 64'd0;
        abuf_waddr   = rd_a_base_word + rd_out_word;
        abuf_wdata   = 32'd0;
        b_buf0_we    = 1'b0;
        b_buf1_we    = 1'b0;
        b_waddr      = rd_out_word[8:0];
        b_wdata      = 32'd0;
        bias_we      = 1'b0;
        bias_waddr   = rd_out_word[7:0];
        bias_wdata   = M_AXI_RDATA;

        if (rd_state == RD_DATA && M_AXI_RVALID && !rd_err && M_AXI_RRESP == 2'b00) begin
            if (rd_mode == RMODE_BIAS) begin
                bias_we    = 1'b1;
                bias_waddr = rd_out_word[7:0];
                bias_wdata = M_AXI_RDATA;
            end else if (pk_emit_now) begin
                if (rd_mode == RMODE_A) begin
                    abuf_we_mask[rd_a_bank] = 1'b1;
                    abuf_wdata              = pk_emit_word;
                end else if (rd_mode == RMODE_B) begin
                    b_buf0_we = (rd_b_buf == 1'b0);
                    b_buf1_we = (rd_b_buf == 1'b1);
                    b_wdata   = pk_emit_word;
                end
            end
        end else if (rd_state == RD_FLUSH && !rd_err) begin
            if (rd_mode == RMODE_A) begin
                abuf_we_mask[rd_a_bank] = 1'b1;
                abuf_wdata              = {8'd0, rd_carry};
            end else if (rd_mode == RMODE_B) begin
                b_buf0_we = (rd_b_buf == 1'b0);
                b_buf1_we = (rd_b_buf == 1'b1);
                b_wdata   = {8'd0, rd_carry};
            end
        end
    end

    wire [12:0] rd_start_total_bytes = {1'b0, rd_start_bytes} + {11'd0, rd_start_addr[1:0]} + 13'd3;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_state       <= RD_IDLE;
            rd_mode        <= RMODE_A;
            rd_a_bank      <= 6'd0;
            rd_a_base_word <= 10'd0;
            rd_a_row_idx   <= 7'd0;
            rd_b_buf       <= 1'b0;
            rd_vbuf_id     <= 3'd0;
            rd_cur_addr    <= 32'd0;
            rd_start_off   <= 2'd0;
            rd_words_left  <= 11'd0;
            rd_bytes_rem   <= 12'd0;
            rd_burst       <= 9'd0;
            rd_beat        <= 9'd0;
            rd_out_word    <= 10'd0;
            rd_carry       <= 24'd0;
            rd_have_bytes  <= 2'd0;
            rd_first_beat  <= 1'b1;
            rd_err         <= 1'b0;
            rd_sum         <= 20'sd0;
            b_col_sum[0]   <= 20'sd0;
            b_col_sum[1]   <= 20'sd0;
        end else begin
            case (rd_state)
                RD_IDLE: begin
                    if (rd_start_cmd) begin
                        rd_mode        <= rd_start_mode;
                        rd_a_bank      <= rd_start_abank;
                        rd_a_base_word <= rd_start_abase;
                        rd_a_row_idx   <= rd_start_arow;
                        rd_b_buf       <= rd_start_bbuf;
                        rd_vbuf_id     <= rd_start_vbuf;
                        rd_cur_addr    <= {rd_start_addr[31:2], 2'b00};
                        rd_start_off   <= rd_start_addr[1:0];
                        rd_words_left  <= rd_start_total_bytes[12:2];
                        rd_bytes_rem   <= rd_start_bytes;
                        rd_out_word    <= 10'd0;
                        rd_carry       <= 24'd0;
                        rd_have_bytes  <= 2'd0;
                        rd_first_beat  <= 1'b1;
                        rd_err         <= 1'b0;
                        rd_sum         <= 20'sd0;
                        rd_state       <= RD_AR;
                    end
                end

                RD_AR: begin
                    if (M_AXI_ARREADY) begin
                        rd_burst <= rd_next_burst;
                        rd_beat  <= 9'd0;
                        rd_state <= RD_DATA;
                    end
                end

                RD_DATA: begin
                    if (M_AXI_RVALID) begin
                        rd_beat       <= rd_beat + 9'd1;
                        rd_first_beat <= 1'b0;

                        if (M_AXI_RRESP != 2'b00) begin
                            rd_err <= 1'b1;
                        end

                        if (rd_mode == RMODE_BIAS) begin
                            rd_out_word <= rd_out_word + 10'd1;
                        end else begin
                            rd_bytes_rem  <= rd_bytes_rem - {9'd0, pk_take};
                            rd_carry      <= pk_next_carry;
                            rd_have_bytes <= pk_next_have;
                            rd_sum        <= rd_sum + {{9{pk_beat_sum[10]}}, pk_beat_sum};
                            if (pk_emit_now) begin
                                rd_out_word <= rd_out_word + 10'd1;
                            end
                        end

                        if (M_AXI_RLAST || (rd_beat + 9'd1 == rd_burst)) begin
                            if (!M_AXI_RLAST || (rd_beat + 9'd1 != rd_burst) ||
                                (M_AXI_RRESP != 2'b00) || rd_err) begin
                                rd_err   <= 1'b1;
                                rd_state <= M_AXI_RLAST ? RD_DONE : RD_DRAIN;
                            end else if (rd_words_left == {2'd0, rd_burst}) begin
                                if ((rd_mode != RMODE_BIAS) && pk_need_tail) begin
                                    rd_state <= RD_FLUSH;
                                end else begin
                                    rd_state <= RD_DONE;
                                end
                            end else begin
                                rd_cur_addr   <= rd_cur_addr + {21'd0, rd_burst, 2'b00};
                                rd_words_left <= rd_words_left - {2'd0, rd_burst};
                                rd_state      <= RD_AR;
                            end
                        end
                    end
                end

                RD_DRAIN: begin
                    if (M_AXI_RVALID && M_AXI_RLAST) begin
                        rd_state <= RD_DONE;
                    end
                end

                RD_FLUSH: begin
                    rd_out_word <= rd_out_word + 10'd1;
                    rd_state    <= RD_DONE;
                end

                RD_DONE: begin
                    if (!rd_err) begin
                        if (rd_mode == RMODE_A) begin
                            a_row_sum[rd_a_row_idx] <= rd_sum;
                        end else if (rd_mode == RMODE_B) begin
                            b_col_sum[rd_b_buf] <= rd_sum;
                        end
                    end
                    rd_state <= RD_IDLE;
                end

                default: rd_state <= RD_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Main Controller FSM
    // -------------------------------------------------------------------------
    localparam [4:0] ST_IDLE          = 5'd0,
                     ST_LA_START      = 5'd1,
                     ST_LA_WAIT       = 5'd2,
                     ST_LB_WAIT       = 5'd3,
                     ST_RUN_INIT      = 5'd4,
                     ST_RUN_WAIT_B0   = 5'd5,
                     ST_RUN_COL_PREP  = 5'd6,
                     ST_RUN_COL_START = 5'd7,
                     ST_RUN_GRP_WAIT  = 5'd8,
                     ST_RUN_MAC       = 5'd9,
                     ST_RUN_MAC_DONE  = 5'd10,
                     ST_RUN_WAIT_DMA  = 5'd11,
                     ST_RUN_DRAIN_ALL = 5'd12,
                     ST_WB_ROW_INIT   = 5'd13,
                     ST_WB_AW         = 5'd14,
                     ST_WB_PRIME      = 5'd15,
                     ST_WB_W          = 5'd16,
                     ST_WB_B          = 5'd17,
                     ST_EW_WAIT       = 5'd18,
                     ST_VLD_WAIT      = 5'd19,
                     ST_VEC_RUN       = 5'd20,
                     ST_DONE          = 5'd21;

    reg [4:0]  state;

    reg [7:0]  la_row;
    reg [31:0] la_addr;
    reg [9:0]  la_grp_base;

    reg [8:0]  col_j;
    reg [31:0] b_cur_addr;
    reg [31:0] c_base_addr;
    reg        prefetch_active;
    reg        prefetch_err;
    reg signed [31:0] k_zp_prod;
    (* use_dsp = "yes" *) reg signed [35:0] zpa_bsum_r;
    reg signed [31:0] col_const_r;

    reg [1:0]  grp;
    reg [9:0]  grp_a_base;
    reg [9:0]  k_idx;
    reg        mac_bram_valid, mac_bram_first, mac_bram_last;

    // Streaming Vector-EW registers
    reg [7:0]  vec_words;
    reg [2:0]  vec_src1, vec_src2, vec_dst;
    reg        vec_no_write;
    reg [1:0]  vec_op, vec_smode;
    reg [31:0] vec_scalar4;
    reg [7:0]  vec_rd_idx, vec_wr_idx;
    reg        vec_rd_done, vec_bram_v;
    reg signed [31:0] vec_sum;

    reg        wb_is_vbuf;
    reg [2:0]  wb_vbuf_id;
    reg [7:0]  wb_vbuf_words;

    reg [7:0]  wb_row;
    reg [31:0] wb_row_addr;
    reg [11:0] wb_buf_base;
    reg [1:0]  wb_start_off;
    reg [31:0] wb_cur_addr;
    reg [7:0]  wb_beats_left;
    reg [7:0]  wb_beat_global;
    reg [8:0]  wb_burst, wb_beat;
    reg [31:0] wb_prev_word, wb_cur_word;

    wire [10:0] wb_page_words = 11'd1024 - {1'b0, wb_cur_addr[11:2]};
    wire [10:0] wb_left_ext   = {3'd0, wb_beats_left};
    wire [8:0]  wb_next_burst = (wb_left_ext > wb_page_words) ? wb_page_words[8:0] : wb_left_ext[8:0];

    reg [31:0] vbuf_q_src1, vbuf_q_src2, vbuf_q_wb;
    always @(*) begin
        case (vec_src1)
            3'd0: vbuf_q_src1 = vbuf_q0;
            3'd1: vbuf_q_src1 = vbuf_q1;
            3'd2: vbuf_q_src1 = vbuf_q2;
            3'd3: vbuf_q_src1 = vbuf_q3;
            default: vbuf_q_src1 = vbuf_q4;
        endcase
        case (vec_src2)
            3'd0: vbuf_q_src2 = vbuf_q0;
            3'd1: vbuf_q_src2 = vbuf_q1;
            3'd2: vbuf_q_src2 = vbuf_q2;
            3'd3: vbuf_q_src2 = vbuf_q3;
            default: vbuf_q_src2 = vbuf_q4;
        endcase
        case (wb_vbuf_id)
            3'd0: vbuf_q_wb = vbuf_q0;
            3'd1: vbuf_q_wb = vbuf_q1;
            3'd2: vbuf_q_wb = vbuf_q2;
            3'd3: vbuf_q_wb = vbuf_q3;
            default: vbuf_q_wb = vbuf_q4;
        endcase
    end

    wire signed [10:0] ew_out4_sum =
        {{3{ew_out4[7]}},  ew_out4[7:0]}   +
        {{3{ew_out4[15]}}, ew_out4[15:8]}  +
        {{3{ew_out4[23]}}, ew_out4[23:16]} +
        {{3{ew_out4[31]}}, ew_out4[31:24]};

    always @(*) begin
        vbuf_we    = 5'd0;
        vbuf_waddr = 7'd0;
        vbuf_wdata = 32'd0;
        if (rd_state == RD_DATA && M_AXI_RVALID && !rd_err && M_AXI_RRESP == 2'b00 &&
            rd_mode == RMODE_VBUF && pk_emit_now) begin
            if (rd_vbuf_id < 3'd5) vbuf_we[rd_vbuf_id] = 1'b1;
            vbuf_waddr = rd_out_word[6:0];
            vbuf_wdata = pk_emit_word;
        end else if (rd_state == RD_FLUSH && !rd_err && rd_mode == RMODE_VBUF) begin
            if (rd_vbuf_id < 3'd5) vbuf_we[rd_vbuf_id] = 1'b1;
            vbuf_waddr = rd_out_word[6:0];
            vbuf_wdata = {8'd0, rd_carry};
        end else if (state == ST_VEC_RUN && ew_done && !vec_no_write) begin
            if (vec_dst < 3'd5) vbuf_we[vec_dst] = 1'b1;
            vbuf_waddr = vec_wr_idx[6:0];
            vbuf_wdata = ew_out4;
        end
    end

    reg [31:0] wb_wdata_mux;
    reg [3:0]  wb_wstrb_mux;
    integer wl;
    reg signed [10:0] wb_byte_pos;

    always @(*) begin
        wb_byte_pos = 11'sd0;
        if (wb_is_vbuf) begin
            wb_wdata_mux = wb_cur_word;
            wb_wstrb_mux = 4'b1111;
        end else begin
            case (wb_start_off)
                2'd0: wb_wdata_mux = wb_cur_word;
                2'd1: wb_wdata_mux = {wb_cur_word[23:0], wb_prev_word[31:24]};
                2'd2: wb_wdata_mux = {wb_cur_word[15:0], wb_prev_word[31:16]};
                2'd3: wb_wdata_mux = {wb_cur_word[7:0],  wb_prev_word[31:8]};
            endcase

            for (wl = 0; wl < 4; wl = wl + 1) begin
                wb_byte_pos = $signed({1'b0, wb_beat_global, 2'b00}) + $signed(wl[10:0]) -
                              $signed({9'd0, wb_start_off});
                wb_wstrb_mux[wl] = (wb_byte_pos >= 11'sd0) && (wb_byte_pos < $signed({2'd0, cfg_N}));
            end
        end
    end

    wire [7:0] wb_idx_p0 = wb_beat_global;
    wire [7:0] wb_idx_p1 = wb_beat_global + 8'd1;
    wire [7:0] wb_idx_p2 = wb_beat_global + 8'd2;
    wire [6:0] wb_max_w  = cfg_N_words - 7'd1;
    wire [6:0] wb_rd_off_p0 = (wb_idx_p0 >= {1'b0, cfg_N_words}) ? wb_max_w : wb_idx_p0[6:0];
    wire [6:0] wb_rd_off_p1 = (wb_idx_p1 >= {1'b0, cfg_N_words}) ? wb_max_w : wb_idx_p1[6:0];
    wire [6:0] wb_rd_off_p2 = (wb_idx_p2 >= {1'b0, cfg_N_words}) ? wb_max_w : wb_idx_p2[6:0];

    wire [7:0] vwb_max_w   = wb_vbuf_words - 8'd1;
    wire [6:0] vwb_off_p0  = (wb_idx_p0 >= wb_vbuf_words) ? vwb_max_w[6:0] : wb_idx_p0[6:0];
    wire [6:0] vwb_off_p1  = (wb_idx_p1 >= wb_vbuf_words) ? vwb_max_w[6:0] : wb_idx_p1[6:0];
    wire [6:0] vwb_off_p2  = (wb_idx_p2 >= wb_vbuf_words) ? vwb_max_w[6:0] : wb_idx_p2[6:0];

    always @(*) begin
        c_re    = 1'b0;
        c_raddr = 12'd0;
        vbuf_re    = 1'b0;
        vbuf_raddr = 7'd0;
        if (state == ST_VEC_RUN && !vec_rd_done) begin
            vbuf_re    = 1'b1;
            vbuf_raddr = vec_rd_idx[6:0];
        end else if (wb_is_vbuf) begin
            if (state == ST_WB_AW && M_AXI_AWREADY) begin
                vbuf_re    = 1'b1;
                vbuf_raddr = vwb_off_p0;
            end else if (state == ST_WB_PRIME) begin
                vbuf_re    = 1'b1;
                vbuf_raddr = vwb_off_p1;
            end else if (state == ST_WB_W && M_AXI_WREADY) begin
                vbuf_re    = 1'b1;
                vbuf_raddr = vwb_off_p2;
            end
        end else begin
            if (state == ST_WB_AW && M_AXI_AWREADY) begin
                c_re    = 1'b1;
                c_raddr = wb_buf_base + {5'd0, wb_rd_off_p0};
            end else if (state == ST_WB_PRIME) begin
                c_re    = 1'b1;
                c_raddr = wb_buf_base + {5'd0, wb_rd_off_p1};
            end else if (state == ST_WB_W && M_AXI_WREADY) begin
                c_re    = 1'b1;
                c_raddr = wb_buf_base + {5'd0, wb_rd_off_p2};
            end
        end
    end

    // CFG_DIMS derived values (64 rows/group, 512 words/bank)
    wire [15:0] dim_M_in      = rs1_i[15:0];
    wire [15:0] dim_N_in      = rs1_i[31:16];
    wire [15:0] dim_K_in      = rs2_i[15:0];
    wire [11:0] dim_K_sum_w   = dim_K_in[11:0] + 12'd3;
    wire [8:0]  dim_N_sum_w   = dim_N_in[8:0] + 9'd3;
    wire [7:0]  dim_M_sum_w   = dim_M_in[7:0] + 8'd63;
    wire [9:0]  dim_K_words_w = dim_K_sum_w[11:2];
    wire [6:0]  dim_N_words_w = dim_N_sum_w[8:2];
    wire [1:0]  dim_groups_w  = dim_M_sum_w[7:6];
    wire [11:0] abuf_req_w    = {10'd0, dim_groups_w} * {2'd0, dim_K_words_w};
    wire [14:0] cbuf_req_w    = {7'd0, dim_M_in[7:0]} * {8'd0, dim_N_words_w};

    wire signed [31:0] shift_in = rs2_i;
    wire [31:0] neg_shift_in    = -shift_in;

    wire [7:0]  grp_row_base_w   = {1'b0, grp[0], 6'd0};
    wire [7:0]  grp_rows_rem_w   = cfg_M - grp_row_base_w;
    wire [6:0]  grp_rows_valid_w = (grp_rows_rem_w > 8'd64) ? 7'd64 : grp_rows_rem_w[6:0];
    wire [11:0] grp_c_base_w     = grp_row_base_w[6:0] * cfg_N_words;

    wire [9:0]  wb_row_total_bytes = {1'b0, cfg_N} + {8'd0, wb_row_addr[1:0]} + 10'd3;

    // AXI4 Master Channel Outputs
    assign M_AXI_ARADDR  = rd_cur_addr;
    assign M_AXI_ARLEN   = rd_next_burst[7:0] - 8'd1;
    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;
    assign M_AXI_ARVALID = (rd_state == RD_AR);
    assign M_AXI_RREADY  = (rd_state == RD_DATA) || (rd_state == RD_DRAIN);

    assign M_AXI_AWADDR  = wb_cur_addr;
    assign M_AXI_AWLEN   = wb_next_burst[7:0] - 8'd1;
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_AWVALID = (state == ST_WB_AW);

    assign M_AXI_WDATA   = wb_wdata_mux;
    assign M_AXI_WSTRB   = wb_wstrb_mux;
    assign M_AXI_WLAST   = (wb_beat + 9'd1 == wb_burst);
    assign M_AXI_WVALID  = (state == ST_WB_W);
    assign M_AXI_BREADY  = (state == ST_WB_B);

    integer d_i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= ST_IDLE;
            NPU_done        <= 1'b0;
            NPU_out         <= 32'd0;
            last_err        <= 32'd0;

            cfg_M           <= 8'd0;
            cfg_N           <= 9'd0;
            cfg_K           <= 12'd0;
            cfg_K_words     <= 10'd0;
            cfg_N_words     <= 7'd0;
            cfg_num_groups  <= 2'd0;
            cfg_zpA         <= 16'sd0;
            cfg_zpB         <= 16'sd0;
            cfg_zpOut       <= 16'sd0;
            cfg_act_min     <= -8'sd128;
            cfg_act_max     <= 8'sd127;
            cfg_zpAB        <= 32'sd0;
            cfg_quant_mult  <= 32'sd0;
            cfg_lshift      <= 5'd0;
            cfg_rshift      <= 5'd0;
            cfg_a_stride    <= 32'd0;
            cfg_b_stride    <= 32'd0;
            cfg_c_stride    <= 32'd0;
            cfg_bias_en     <= 1'b0;

            ew_off1         <= 16'sd0;
            ew_off2         <= 16'sd0;
            ew_out_off      <= 16'sd0;
            ew_act_min      <= -8'sd128;
            ew_act_max      <= 8'sd127;
            ew_in1_mult     <= 32'sd0;
            ew_in2_mult     <= 32'sd0;
            ew_out_mult     <= 32'sd0;
            ew_in1_rshift   <= 5'd0;
            ew_in2_rshift   <= 5'd0;
            ew_lshift       <= 5'd0;
            ew_out_lshift   <= 5'd0;
            ew_out_rshift   <= 5'd0;
            ew_start        <= 1'b0;
            ew_op           <= 2'd0;
            ew_a4           <= 32'd0;
            ew_b4           <= 32'd0;

            rd_start_cmd    <= 1'b0;
            rd_start_mode   <= RMODE_A;
            rd_start_addr   <= 32'd0;
            rd_start_bytes  <= 12'd0;
            rd_start_abank  <= 6'd0;
            rd_start_abase  <= 10'd0;
            rd_start_arow   <= 7'd0;
            rd_start_bbuf   <= 1'b0;
            rd_start_vbuf   <= 3'd0;

            la_row          <= 8'd0;
            la_addr         <= 32'd0;
            la_grp_base     <= 10'd0;

            col_j           <= 9'd0;
            b_cur_addr      <= 32'd0;
            c_base_addr     <= 32'd0;
            b_comp_buf      <= 1'b0;
            b_comp_buf_d1   <= 1'b0;
            prefetch_active <= 1'b0;
            prefetch_err    <= 1'b0;
            k_zp_prod       <= 32'sd0;
            zpa_bsum_r      <= 36'sd0;
            col_const_r     <= 32'sd0;

            grp             <= 2'd0;
            grp_a_base      <= 10'd0;
            k_idx           <= 10'd0;
            abuf_re         <= 1'b0;
            abuf_raddr      <= 10'd0;

            vec_words       <= 8'd0;
            vec_src1        <= 3'd0;
            vec_src2        <= 3'd0;
            vec_dst         <= 3'd0;
            vec_no_write    <= 1'b0;
            vec_op          <= 2'd0;
            vec_smode       <= 2'd0;
            vec_scalar4     <= 32'd0;
            vec_rd_idx      <= 8'd0;
            vec_wr_idx      <= 8'd0;
            vec_rd_done     <= 1'b0;
            vec_bram_v      <= 1'b0;
            vec_sum         <= 32'sd0;
            wb_is_vbuf      <= 1'b0;
            wb_vbuf_id      <= 3'd0;
            wb_vbuf_words   <= 8'd0;
            b_re            <= 1'b0;
            b_raddr         <= 9'd0;
            bias_re         <= 1'b0;
            bias_raddr      <= 8'd0;

            mac_bram_valid  <= 1'b0;
            mac_bram_first  <= 1'b0;
            mac_bram_last   <= 1'b0;
            mac_in_valid    <= 1'b0;
            mac_in_first    <= 1'b0;
            mac_in_last     <= 1'b0;

            drain_active    <= 1'b0;
            drain_cnt       <= 7'd0;
            drain_limit     <= 7'd0;
            drain_row_idx   <= 7'd0;
            drain_c_waddr   <= 12'd0;
            drain_c_lane    <= 2'd0;
            drain_col_const <= 32'sd0;
            for (d_i = 0; d_i < 64; d_i = d_i + 1) begin
                dot_latch[d_i] <= 32'sd0;
            end

            wb_row          <= 8'd0;
            wb_row_addr     <= 32'd0;
            wb_buf_base     <= 12'd0;
            wb_start_off    <= 2'd0;
            wb_cur_addr     <= 32'd0;
            wb_beats_left   <= 8'd0;
            wb_beat_global  <= 8'd0;
            wb_burst        <= 9'd0;
            wb_beat         <= 9'd0;
            wb_prev_word    <= 32'd0;
            wb_cur_word     <= 32'd0;
        end else begin
            NPU_done       <= 1'b0;
            rd_start_cmd   <= 1'b0;
            ew_start       <= 1'b0;
            abuf_re        <= 1'b0;
            b_re           <= 1'b0;
            bias_re        <= 1'b0;
            mac_bram_valid <= 1'b0;
            mac_bram_first <= 1'b0;
            mac_bram_last  <= 1'b0;

            mac_in_valid   <= mac_bram_valid;
            mac_in_first   <= mac_bram_first;
            mac_in_last    <= mac_bram_last;
            b_comp_buf_d1  <= b_comp_buf;

            if (prefetch_active && rd_done_pulse) begin
                prefetch_active <= 1'b0;
                if (rd_err) prefetch_err <= 1'b1;
            end

            if (drain_active) begin
                if (drain_cnt + 7'd1 == drain_limit) begin
                    drain_active <= 1'b0;
                end else begin
                    drain_cnt     <= drain_cnt + 7'd1;
                    drain_row_idx <= drain_row_idx + 7'd1;
                    drain_c_waddr <= drain_c_waddr + {5'd0, cfg_N_words};
                end
            end

            case (state)
                ST_IDLE: begin
                    if (NPU_start) begin
                        NPU_out <= 32'd0;
                        if (funct3_i[2:0] == 3'd0) begin
                            NPU_out <= rs1_i + rs2_i + funct7_i;
                            state   <= ST_DONE;
                        end else if (funct3_i[2:0] == 3'd5) begin
                            // 4-lane Elementwise SIMD + Streaming Vector-EW DMA engine
                            case (funct7_i[3:0])
                                4'd0: begin // EW_CFG_OFF
                                    ew_off1    <= rs1_i[15:0];
                                    ew_off2    <= rs1_i[31:16];
                                    ew_out_off <= rs2_i[15:0];
                                    ew_act_min <= rs2_i[23:16];
                                    ew_act_max <= rs2_i[31:24];
                                    state      <= ST_DONE;
                                end
                                4'd1: begin // EW_CFG_IN1
                                    ew_in1_mult   <= rs1_i;
                                    ew_in1_rshift <= rs2_i[4:0];
                                    ew_lshift     <= rs2_i[20:16];
                                    state         <= ST_DONE;
                                end
                                4'd2: begin // EW_CFG_IN2
                                    ew_in2_mult   <= rs1_i;
                                    ew_in2_rshift <= rs2_i[4:0];
                                    state         <= ST_DONE;
                                end
                                4'd3: begin // EW_CFG_OUT
                                    ew_out_mult <= rs1_i;
                                    if (shift_in > 32'sd0) begin
                                        ew_out_lshift <= shift_in[4:0];
                                        ew_out_rshift <= 5'd0;
                                    end else begin
                                        ew_out_lshift <= 5'd0;
                                        ew_out_rshift <= neg_shift_in[4:0];
                                    end
                                    state <= ST_DONE;
                                end
                                4'd4, 4'd5, 4'd6, 4'd7: begin // EW_ADD4/SUB4/MUL4/SQDIFF4
                                    ew_start <= 1'b1;
                                    ew_op    <= funct7_i[1:0];
                                    ew_a4    <= rs1_i;
                                    ew_b4    <= rs2_i;
                                    state    <= ST_EW_WAIT;
                                end
                                4'd8: begin // EW_DMA_LD: rs1=addr, rs2={buf_id[18:16], words[7:0]}
                                    if (rs2_i[7:0] == 8'd0 || rs2_i[7:0] > 8'd128 || rs2_i[18:16] > 3'd4) begin
                                        NPU_out  <= 32'd1;
                                        last_err <= 32'd1;
                                        state    <= ST_DONE;
                                    end else begin
                                        rd_start_cmd   <= 1'b1;
                                        rd_start_mode  <= RMODE_VBUF;
                                        rd_start_addr  <= rs1_i;
                                        rd_start_bytes <= {2'd0, rs2_i[7:0], 2'b00};
                                        rd_start_vbuf  <= rs2_i[18:16];
                                        state          <= ST_VLD_WAIT;
                                    end
                                end
                                4'd9: begin // EW_DMA_ST: rs1=addr(4B-aligned), rs2={buf_id[18:16], words[7:0]}
                                    if (rs1_i[1:0] != 2'b00 || rs2_i[7:0] == 8'd0 ||
                                        rs2_i[7:0] > 8'd128 || rs2_i[18:16] > 3'd4) begin
                                        NPU_out  <= 32'd1;
                                        last_err <= 32'd1;
                                        state    <= ST_DONE;
                                    end else begin
                                        wb_is_vbuf     <= 1'b1;
                                        wb_vbuf_id     <= rs2_i[18:16];
                                        wb_vbuf_words  <= rs2_i[7:0];
                                        wb_start_off   <= 2'd0;
                                        wb_cur_addr    <= rs1_i;
                                        wb_beats_left  <= rs2_i[7:0];
                                        wb_beat_global <= 8'd0;
                                        state          <= ST_WB_AW;
                                    end
                                end
                                4'd10: begin // EW_VEC_OP
                                    if (rs1_i[7:0] == 8'd0 || rs1_i[7:0] > 8'd128) begin
                                        NPU_out  <= 32'd1;
                                        last_err <= 32'd1;
                                        state    <= ST_DONE;
                                    end else begin
                                        vec_words    <= rs1_i[7:0];
                                        vec_src1     <= rs1_i[12:10];
                                        vec_src2     <= rs1_i[15:13];
                                        vec_dst      <= rs1_i[18:16];
                                        vec_no_write <= rs1_i[19];
                                        vec_op       <= rs1_i[21:20];
                                        vec_smode    <= rs1_i[23:22];
                                        vec_scalar4  <= {4{rs1_i[31:24]}};
                                        vec_rd_idx   <= 8'd0;
                                        vec_wr_idx   <= 8'd0;
                                        vec_rd_done  <= 1'b0;
                                        vec_bram_v   <= 1'b0;
                                        vec_sum      <= 32'sd0;
                                        state        <= ST_VEC_RUN;
                                    end
                                end
                                default: begin
                                    NPU_out  <= 32'd1;
                                    last_err <= 32'd1;
                                    state    <= ST_DONE;
                                end
                            endcase
                        end else if (funct3_i[2:0] != 3'd6) begin
                            NPU_out  <= 32'd1;
                            last_err <= 32'd1;
                            state    <= ST_DONE;
                        end else begin
                            case (funct7_i[3:0])
                                4'd0: begin // CFG_DIMS
                                    if (dim_M_in == 0 || dim_M_in > 16'd128 ||
                                        dim_N_in == 0 || dim_N_in > 16'd256 ||
                                        dim_K_in == 0 || dim_K_in > 16'd2048 ||
                                        abuf_req_w > 12'd1024 ||
                                        cbuf_req_w > 15'd4096) begin
                                        NPU_out  <= 32'd1;
                                        last_err <= 32'd1;
                                    end else begin
                                        cfg_M          <= dim_M_in[7:0];
                                        cfg_N          <= dim_N_in[8:0];
                                        cfg_K          <= dim_K_in[11:0];
                                        cfg_K_words    <= dim_K_words_w;
                                        cfg_N_words    <= dim_N_words_w;
                                        cfg_num_groups <= dim_groups_w;
                                        cfg_a_stride   <= {16'd0, dim_K_in};
                                        cfg_b_stride   <= {16'd0, dim_K_in};
                                        cfg_c_stride   <= {16'd0, dim_N_in};
                                        cfg_bias_en    <= 1'b0;
                                    end
                                    state <= ST_DONE;
                                end

                                4'd1: begin // CFG_ZP
                                    cfg_zpA     <= rs1_i[15:0];
                                    cfg_zpB     <= rs1_i[31:16];
                                    cfg_zpOut   <= rs2_i[15:0];
                                    cfg_act_min <= rs2_i[23:16];
                                    cfg_act_max <= rs2_i[31:24];
                                    cfg_zpAB    <= $signed(rs1_i[15:0]) * $signed(rs1_i[31:16]);
                                    state       <= ST_DONE;
                                end

                                4'd2: begin // CFG_QUANT
                                    cfg_quant_mult <= rs1_i;
                                    if (shift_in > 32'sd0) begin
                                        cfg_lshift <= shift_in[4:0];
                                        cfg_rshift <= 5'd0;
                                    end else begin
                                        cfg_lshift <= 5'd0;
                                        cfg_rshift <= neg_shift_in[4:0];
                                    end
                                    state <= ST_DONE;
                                end

                                4'd3: begin // CFG_STRIDES
                                    cfg_a_stride <= rs1_i;
                                    cfg_b_stride <= rs2_i;
                                    state        <= ST_DONE;
                                end

                                4'd4: begin // LOAD_A
                                    if (cfg_M == 0 || cfg_K == 0) begin
                                        NPU_out  <= 32'd1;
                                        last_err <= 32'd1;
                                        state    <= ST_DONE;
                                    end else begin
                                        la_row      <= 8'd0;
                                        la_addr     <= rs1_i;
                                        la_grp_base <= 10'd0;
                                        state       <= ST_LA_START;
                                    end
                                end

                                4'd5: begin // LOAD_BIAS
                                    if (rs1_i == 32'd0) begin
                                        cfg_bias_en <= 1'b0;
                                        state       <= ST_DONE;
                                    end else if (cfg_N == 0 || rs1_i[1:0] != 2'b00) begin
                                        NPU_out  <= 32'd1;
                                        last_err <= 32'd1;
                                        state    <= ST_DONE;
                                    end else begin
                                        cfg_bias_en    <= 1'b1;
                                        rd_start_cmd   <= 1'b1;
                                        rd_start_mode  <= RMODE_BIAS;
                                        rd_start_addr  <= rs1_i;
                                        rd_start_bytes <= {1'b0, cfg_N, 2'b00};
                                        state          <= ST_LB_WAIT;
                                    end
                                end

                                4'd6: begin // RUN_AND_STORE
                                    if (cfg_M == 0 || cfg_N == 0 || cfg_K == 0) begin
                                        NPU_out  <= 32'd1;
                                        last_err <= 32'd1;
                                        state    <= ST_DONE;
                                    end else begin
                                        b_cur_addr      <= rs1_i;
                                        c_base_addr     <= rs2_i;
                                        col_j           <= 9'd0;
                                        b_comp_buf      <= 1'b0;
                                        prefetch_active <= 1'b0;
                                        prefetch_err    <= 1'b0;
                                        state           <= ST_RUN_INIT;
                                    end
                                end

                                4'd7: begin // CFG_C_STRIDE
                                    cfg_c_stride <= rs1_i;
                                    state        <= ST_DONE;
                                end

                                4'd8: begin // GET_STATUS
                                    NPU_out <= last_err;
                                    state   <= ST_DONE;
                                end

                                default: begin
                                    NPU_out  <= 32'd1;
                                    last_err <= 32'd1;
                                    state    <= ST_DONE;
                                end
                            endcase
                        end
                    end
                end

                ST_EW_WAIT: begin
                    if (ew_done) begin
                        NPU_out  <= ew_out4;
                        NPU_done <= 1'b1;
                        state    <= ST_IDLE;
                    end
                end

                ST_VLD_WAIT: begin
                    if (rd_done_pulse) begin
                        if (rd_err) begin
                            NPU_out  <= 32'd2;
                            last_err <= 32'd2;
                        end else begin
                            NPU_out <= {{12{rd_sum[19]}}, rd_sum};
                        end
                        NPU_done <= 1'b1;
                        state    <= ST_IDLE;
                    end
                end

                ST_VEC_RUN: begin
                    if (!vec_rd_done) begin
                        vec_bram_v <= 1'b1;
                        if (vec_rd_idx + 8'd1 == vec_words) begin
                            vec_rd_done <= 1'b1;
                        end else begin
                            vec_rd_idx <= vec_rd_idx + 8'd1;
                        end
                    end else begin
                        vec_bram_v <= 1'b0;
                    end

                    if (vec_bram_v) begin
                        ew_start <= 1'b1;
                        ew_op    <= vec_op;
                        ew_a4    <= (vec_smode == 2'd1) ? vec_scalar4 : vbuf_q_src1;
                        ew_b4    <= (vec_smode == 2'd2) ? vec_scalar4 : vbuf_q_src2;
                    end

                    if (ew_done) begin
                        if (vec_wr_idx + 8'd1 == vec_words) begin
                            NPU_out  <= vec_sum + {{21{ew_out4_sum[10]}}, ew_out4_sum};
                            NPU_done <= 1'b1;
                            state    <= ST_IDLE;
                        end else begin
                            vec_wr_idx <= vec_wr_idx + 8'd1;
                            vec_sum    <= vec_sum + {{21{ew_out4_sum[10]}}, ew_out4_sum};
                        end
                    end
                end

                // ---- LOAD_A: load M rows into 64-bank A_BUF ----
                ST_LA_START: begin
                    rd_start_cmd   <= 1'b1;
                    rd_start_mode  <= RMODE_A;
                    rd_start_addr  <= la_addr;
                    rd_start_bytes <= cfg_K;
                    rd_start_abank <= la_row[5:0];
                    rd_start_abase <= la_grp_base;
                    rd_start_arow  <= la_row[6:0];
                    state          <= ST_LA_WAIT;
                end

                ST_LA_WAIT: begin
                    if (rd_done_pulse) begin
                        if (rd_err) begin
                            NPU_out  <= 32'd2;
                            last_err <= 32'd2;
                            state    <= ST_DONE;
                        end else if (la_row + 8'd1 == cfg_M) begin
                            state <= ST_DONE;
                        end else begin
                            la_row  <= la_row + 8'd1;
                            la_addr <= la_addr + cfg_a_stride;
                            if (la_row[5:0] == 6'd63) begin
                                la_grp_base <= la_grp_base + cfg_K_words;
                            end
                            state <= ST_LA_START;
                        end
                    end
                end

                ST_LB_WAIT: begin
                    if (rd_done_pulse) begin
                        if (rd_err) begin
                            NPU_out  <= 32'd2;
                            last_err <= 32'd2;
                        end
                        state <= ST_DONE;
                    end
                end

                ST_RUN_INIT: begin
                    k_zp_prod      <= $signed({20'd0, cfg_K}) * cfg_zpAB;
                    rd_start_cmd   <= 1'b1;
                    rd_start_mode  <= RMODE_B;
                    rd_start_addr  <= b_cur_addr;
                    rd_start_bytes <= cfg_K;
                    rd_start_bbuf  <= 1'b0;
                    state          <= ST_RUN_WAIT_B0;
                end

                ST_RUN_WAIT_B0: begin
                    if (rd_done_pulse) begin
                        if (rd_err) begin
                            NPU_out  <= 32'd2;
                            last_err <= 32'd2;
                            state    <= ST_DONE;
                        end else begin
                            bias_re    <= 1'b1;
                            bias_raddr <= 8'd0;
                            state      <= ST_RUN_COL_PREP;
                        end
                    end
                end

                ST_RUN_COL_PREP: begin
                    zpa_bsum_r <= cfg_zpA * b_col_sum[b_comp_buf];
                    state      <= ST_RUN_COL_START;
                end

                ST_RUN_COL_START: begin
                    col_const_r <= zpa_bsum_r[31:0] + k_zp_prod +
                                   (cfg_bias_en ? bias_q : 32'sd0);

                    if (col_j + 9'd1 < cfg_N) begin
                        rd_start_cmd    <= 1'b1;
                        rd_start_mode   <= RMODE_B;
                        rd_start_addr   <= b_cur_addr + cfg_b_stride;
                        rd_start_bytes  <= cfg_K;
                        rd_start_bbuf   <= ~b_comp_buf;
                        prefetch_active <= 1'b1;
                    end

                    grp        <= 2'd0;
                    grp_a_base <= 10'd0;
                    k_idx      <= 10'd0;
                    state      <= ST_RUN_GRP_WAIT;
                end

                ST_RUN_GRP_WAIT: begin
                    if (!drain_active || ({3'd0, drain_rem} <= cfg_K_words)) begin
                        k_idx <= 10'd0;
                        state <= ST_RUN_MAC;
                    end
                end

                ST_RUN_MAC: begin
                    abuf_re        <= 1'b1;
                    abuf_raddr     <= grp_a_base + k_idx;
                    b_re           <= 1'b1;
                    b_raddr        <= k_idx[8:0];
                    mac_bram_valid <= 1'b1;
                    mac_bram_first <= (k_idx == 10'd0);
                    mac_bram_last  <= (k_idx + 10'd1 == cfg_K_words);

                    if (k_idx + 10'd1 == cfg_K_words) begin
                        state <= ST_RUN_MAC_DONE;
                    end else begin
                        k_idx <= k_idx + 10'd1;
                    end
                end

                ST_RUN_MAC_DONE: begin
                    if (mac_done) begin
                        for (d_i = 0; d_i < 64; d_i = d_i + 1) begin
                            dot_latch[d_i] <= mac_dots_flat[d_i*32 +: 32];
                        end
                        drain_active    <= 1'b1;
                        drain_cnt       <= 7'd0;
                        drain_limit     <= grp_rows_valid_w;
                        drain_row_idx   <= grp_row_base_w[6:0];
                        drain_c_waddr   <= grp_c_base_w + {6'd0, col_j[7:2]};
                        drain_c_lane    <= col_j[1:0];
                        drain_col_const <= col_const_r;

                        if (grp + 2'd1 < cfg_num_groups) begin
                            grp        <= grp + 2'd1;
                            grp_a_base <= grp_a_base + cfg_K_words;
                            state      <= ST_RUN_GRP_WAIT;
                        end else begin
                            state <= ST_RUN_WAIT_DMA;
                        end
                    end
                end

                ST_RUN_WAIT_DMA: begin
                    if (!prefetch_active) begin
                        if (prefetch_err) begin
                            NPU_out  <= 32'd2;
                            last_err <= 32'd2;
                            state    <= ST_DONE;
                        end else if (col_j + 9'd1 < cfg_N) begin
                            col_j      <= col_j + 9'd1;
                            b_comp_buf <= ~b_comp_buf;
                            b_cur_addr <= b_cur_addr + cfg_b_stride;
                            bias_re    <= 1'b1;
                            bias_raddr <= col_j[7:0] + 8'd1;
                            state      <= ST_RUN_COL_PREP;
                        end else begin
                            state <= ST_RUN_DRAIN_ALL;
                        end
                    end
                end

                ST_RUN_DRAIN_ALL: begin
                    if (!drain_active && !req_busy) begin
                        wb_is_vbuf  <= 1'b0;
                        wb_row      <= 8'd0;
                        wb_row_addr <= c_base_addr;
                        wb_buf_base <= 12'd0;
                        state       <= ST_WB_ROW_INIT;
                    end
                end

                ST_WB_ROW_INIT: begin
                    wb_start_off   <= wb_row_addr[1:0];
                    wb_cur_addr    <= {wb_row_addr[31:2], 2'b00};
                    wb_beats_left  <= wb_row_total_bytes[9:2];
                    wb_beat_global <= 8'd0;
                    wb_prev_word   <= 32'd0;
                    state          <= ST_WB_AW;
                end

                ST_WB_AW: begin
                    if (M_AXI_AWREADY) begin
                        wb_burst <= wb_next_burst;
                        wb_beat  <= 9'd0;
                        state    <= ST_WB_PRIME;
                    end
                end

                ST_WB_PRIME: begin
                    wb_cur_word <= wb_is_vbuf ? vbuf_q_wb : c_rdata;
                    state       <= ST_WB_W;
                end

                ST_WB_W: begin
                    if (M_AXI_WREADY) begin
                        wb_prev_word   <= wb_cur_word;
                        wb_cur_word    <= wb_is_vbuf ? vbuf_q_wb : c_rdata;
                        wb_beat_global <= wb_beat_global + 8'd1;
                        wb_beat        <= wb_beat + 9'd1;
                        if (wb_beat + 9'd1 == wb_burst) begin
                            state <= ST_WB_B;
                        end
                    end
                end

                ST_WB_B: begin
                    if (M_AXI_BVALID) begin
                        if (M_AXI_BRESP != 2'b00) begin
                            wb_is_vbuf <= 1'b0;
                            NPU_out    <= 32'd3;
                            last_err   <= 32'd3;
                            state      <= ST_DONE;
                        end else if ({1'b0, wb_beats_left} == wb_burst) begin
                            if (wb_is_vbuf) begin
                                wb_is_vbuf <= 1'b0;
                                state      <= ST_DONE;
                            end else if (wb_row + 8'd1 == cfg_M) begin
                                state <= ST_DONE;
                            end else begin
                                wb_row      <= wb_row + 8'd1;
                                wb_row_addr <= wb_row_addr + cfg_c_stride;
                                wb_buf_base <= wb_buf_base + {5'd0, cfg_N_words};
                                state       <= ST_WB_ROW_INIT;
                            end
                        end else begin
                            wb_cur_addr   <= wb_cur_addr + {21'd0, wb_burst, 2'b00};
                            wb_beats_left <= wb_beats_left - wb_burst[7:0];
                            state         <= ST_WB_AW;
                        end
                    end
                end

                ST_DONE: begin
                    NPU_done <= 1'b1;
                    state    <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
