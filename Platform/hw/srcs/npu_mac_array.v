`timescale 1ns / 1ps

// Simple Dual-Port 1024x32 BRAM36 bank for activation matrix A.
// 64 banks x 1024x32b = 256 KB using 64 BRAM36 (fits full M=125, K=2048 FFN2 in 1 M-tile).
module npu_abuf_bank (
    input  wire        clk,
    input  wire        we,
    input  wire [9:0]  waddr,
    input  wire [31:0] wdata,
    input  wire        re,
    input  wire [9:0]  raddr,
    output reg  [31:0] rdata
);
    (* ram_style = "block" *) reg [31:0] mem [0:1023];

    always @(posedge clk) begin
        if (we) begin
            mem[waddr] <= wdata;
        end
        if (re) begin
            rdata <= mem[raddr];
        end
    end
endmodule

// Dual-row, 4-K-lane INT8 MAC engine sharing 4 DSP48E1 slices across 2 rows.
// Computes 8 INT8 MACs per cycle (2 rows x 4 K-lanes) with 3-stage pipeline.
module npu_mac_pair_k4 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_i,
    input  wire        first_i,
    input  wire        last_i,
    input  wire [31:0] a_lo_word,
    input  wire [31:0] a_hi_word,
    input  wire [31:0] b_word,
    output reg         done_o,
    output reg  signed [31:0] dot_lo_o,
    output reg  signed [31:0] dot_hi_o
);
    reg valid_s1, first_s1, last_s1;
    (* use_dsp = "yes" *) reg signed [32:0] prod_s1 [0:3];

    integer l;
    reg signed [7:0]  a_lo_b [0:3];
    reg signed [7:0]  a_hi_b [0:3];
    reg signed [7:0]  b_b    [0:3];
    reg signed [24:0] packed_a [0:3];

    always @(*) begin
        for (l = 0; l < 4; l = l + 1) begin
            a_lo_b[l]   = a_lo_word[l*8 +: 8];
            a_hi_b[l]   = a_hi_word[l*8 +: 8];
            b_b[l]      = b_word[l*8 +: 8];
            packed_a[l] = {a_hi_b[l][7], a_hi_b[l], 16'd0} + {{17{a_lo_b[l][7]}}, a_lo_b[l]};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s1   <= 1'b0;
            first_s1   <= 1'b0;
            last_s1    <= 1'b0;
            prod_s1[0] <= 33'sd0;
            prod_s1[1] <= 33'sd0;
            prod_s1[2] <= 33'sd0;
            prod_s1[3] <= 33'sd0;
        end else begin
            valid_s1 <= valid_i;
            first_s1 <= first_i;
            last_s1  <= last_i;
            if (valid_i) begin
                for (l = 0; l < 4; l = l + 1) begin
                    prod_s1[l] <= packed_a[l] * b_b[l];
                end
            end
        end
    end

    reg valid_s2, first_s2, last_s2;
    reg signed [17:0] sum4_lo_s2, sum4_hi_s2;

    reg signed [15:0] p_lo [0:3];
    reg signed [15:0] p_hi [0:3];
    reg signed [16:0] hi_corr [0:3];

    always @(*) begin
        for (l = 0; l < 4; l = l + 1) begin
            p_lo[l]    = prod_s1[l][15:0];
            hi_corr[l] = $signed(prod_s1[l][32:16]) + $signed({16'd0, prod_s1[l][15]});
            p_hi[l]    = hi_corr[l][15:0];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s2   <= 1'b0;
            first_s2   <= 1'b0;
            last_s2    <= 1'b0;
            sum4_lo_s2 <= 18'sd0;
            sum4_hi_s2 <= 18'sd0;
        end else begin
            valid_s2 <= valid_s1;
            first_s2 <= first_s1;
            last_s2  <= last_s1;
            if (valid_s1) begin
                sum4_lo_s2 <= {{2{p_lo[0][15]}}, p_lo[0]} + {{2{p_lo[1][15]}}, p_lo[1]} +
                              {{2{p_lo[2][15]}}, p_lo[2]} + {{2{p_lo[3][15]}}, p_lo[3]};
                sum4_hi_s2 <= {{2{p_hi[0][15]}}, p_hi[0]} + {{2{p_hi[1][15]}}, p_hi[1]} +
                              {{2{p_hi[2][15]}}, p_hi[2]} + {{2{p_hi[3][15]}}, p_hi[3]};
            end
        end
    end

    reg signed [31:0] acc_lo, acc_hi;
    wire signed [31:0] base_lo = first_s2 ? 32'sd0 : acc_lo;
    wire signed [31:0] base_hi = first_s2 ? 32'sd0 : acc_hi;
    wire signed [31:0] next_lo = base_lo + {{14{sum4_lo_s2[17]}}, sum4_lo_s2};
    wire signed [31:0] next_hi = base_hi + {{14{sum4_hi_s2[17]}}, sum4_hi_s2};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_lo   <= 32'sd0;
            acc_hi   <= 32'sd0;
            dot_lo_o <= 32'sd0;
            dot_hi_o <= 32'sd0;
            done_o   <= 1'b0;
        end else begin
            done_o <= 1'b0;
            if (valid_s2) begin
                acc_lo <= next_lo;
                acc_hi <= next_hi;
                if (last_s2) begin
                    dot_lo_o <= next_lo;
                    dot_hi_o <= next_hi;
                    done_o   <= 1'b1;
                end
            end
        end
    end
endmodule

// 64-row x 4-K-lane (= 256 MACs/cycle) array using 32 npu_mac_pair_k4 blocks (128 DSP48E1).
module npu_mac_array #(
    parameter integer NUM_PAIRS = 32
) (
    input  wire                       clk,
    input  wire                       rst_n,
    input  wire                       valid_i,
    input  wire                       first_i,
    input  wire                       last_i,
    input  wire [NUM_PAIRS*64-1:0]    a_words_flat,
    input  wire [31:0]                b_word,
    output wire                       done_o,
    output wire [NUM_PAIRS*64-1:0]    dots_flat
);
    // 8-way register replication for b_word (fanout = 4 pairs per copy) for fast Artix-7 timing.
    reg        valid_r, first_r, last_r;
    (* max_fanout = 16 *) reg [31:0] b_rep [0:7];
    reg [NUM_PAIRS*64-1:0] a_words_r;

    integer r_i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_r   <= 1'b0;
            first_r   <= 1'b0;
            last_r    <= 1'b0;
            for (r_i = 0; r_i < 8; r_i = r_i + 1) begin
                b_rep[r_i] <= 32'd0;
            end
            a_words_r <= {(NUM_PAIRS*64){1'b0}};
        end else begin
            valid_r   <= valid_i;
            first_r   <= first_i;
            last_r    <= last_i;
            for (r_i = 0; r_i < 8; r_i = r_i + 1) begin
                b_rep[r_i] <= b_word;
            end
            a_words_r <= a_words_flat;
        end
    end

    wire [NUM_PAIRS-1:0] pair_done;
    assign done_o = pair_done[0];

    genvar p;
    generate
        for (p = 0; p < NUM_PAIRS; p = p + 1) begin : g_pair
            wire signed [31:0] d_lo, d_hi;
            npu_mac_pair_k4 u_pair (
                .clk       (clk),
                .rst_n     (rst_n),
                .valid_i   (valid_r),
                .first_i   (first_r),
                .last_i    (last_r),
                .a_lo_word (a_words_r[(2*p)*32   +: 32]),
                .a_hi_word (a_words_r[(2*p+1)*32 +: 32]),
                .b_word    (b_rep[p / 4]),
                .done_o    (pair_done[p]),
                .dot_lo_o  (d_lo),
                .dot_hi_o  (d_hi)
            );
            assign dots_flat[(2*p)*32   +: 32] = d_lo;
            assign dots_flat[(2*p+1)*32 +: 32] = d_hi;
        end
    endgenerate
endmodule
