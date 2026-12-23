`timescale 1ns / 1ps

// 4-lane parallel bit-exact TFLM Elementwise SIMD unit (6-cycle latency).
// Supports:
//   op = 0: ADD4    (AddFunc)
//   op = 1: SUB4    (SubFunc)
//   op = 2: MUL4    (MulFunc)
//   op = 3: SQDIFF4 (SquaredDifference)
module npu_ew_lane (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start_i,
    input  wire [1:0]         op_i,
    input  wire signed [7:0]  a_i,
    input  wire signed [7:0]  b_i,

    input  wire signed [15:0] off1_i,
    input  wire signed [15:0] off2_i,
    input  wire signed [31:0] in1_mult_i,
    input  wire [4:0]         in1_rshift_i,
    input  wire signed [31:0] in2_mult_i,
    input  wire [4:0]         in2_rshift_i,
    input  wire [4:0]         lshift_i,
    input  wire signed [31:0] out_mult_i,
    input  wire [4:0]         out_lshift_i,
    input  wire [4:0]         out_rshift_i,
    input  wire signed [15:0] out_off_i,
    input  wire signed [7:0]  act_min_i,
    input  wire signed [7:0]  act_max_i,

    output reg                done_o,
    output reg  signed [7:0]  out_o
);
    // Stage 1: Input offset & input scaling multiplies
    reg               v1;
    reg [1:0]         op1;
    wire signed [9:0] d1_w = off1_i[9:0] + {{2{a_i[7]}}, a_i};
    wire signed [9:0] d2_w = off2_i[9:0] + {{2{b_i[7]}}, b_i};

    (* use_dsp = "yes" *) reg signed [41:0] p1_s1;
    (* use_dsp = "yes" *) reg signed [41:0] p2_s1;
    reg signed [19:0] mul_s1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; op1 <= 2'd0;
            p1_s1 <= 42'sd0; p2_s1 <= 42'sd0; mul_s1 <= 20'sd0;
        end else begin
            v1 <= start_i;
            if (start_i) begin
                op1    <= op_i;
                p1_s1  <= d1_w * in1_mult_i;
                p2_s1  <= d2_w * in2_mult_i;
                mul_s1 <= d1_w * d2_w;
            end
        end
    end

    // Stage 2a: Input left-shift + SRDHM
    reg               v2a;
    reg [1:0]         op2a;
    reg signed [31:0] rdhm1_s2a, rdhm2_s2a;
    reg signed [31:0] mul_s2a;

    wire signed [63:0] ab1_64  = {{22{p1_s1[41]}}, p1_s1} <<< lshift_i;
    wire signed [63:0] ab1_rnd = ab1_64 + 64'sd1073741824;
    wire signed [31:0] rdhm1_w = ab1_rnd[62:31];

    wire signed [63:0] ab2_64  = {{22{p2_s1[41]}}, p2_s1} <<< lshift_i;
    wire signed [63:0] ab2_rnd = ab2_64 + 64'sd1073741824;
    wire signed [31:0] rdhm2_w = ab2_rnd[62:31];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v2a <= 1'b0; op2a <= 2'd0;
            rdhm1_s2a <= 32'sd0; rdhm2_s2a <= 32'sd0; mul_s2a <= 32'sd0;
        end else begin
            v2a <= v1;
            if (v1) begin
                op2a      <= op1;
                rdhm1_s2a <= rdhm1_w;
                rdhm2_s2a <= rdhm2_w;
                mul_s2a   <= {{12{mul_s1[19]}}, mul_s1} <<< out_lshift_i;
            end
        end
    end

    // Stage 2b: Input RoundingDivideByPOT
    reg               v2;
    reg [1:0]         op2;
    reg signed [31:0] sc1_s2, sc2_s2, mul_s2;

    wire [31:0]        rmask1  = (32'd1 << in1_rshift_i) - 32'd1;
    wire [31:0]        rem1    = rdhm1_s2a & rmask1;
    wire [31:0]        thr1    = (rmask1 >> 1) + {31'd0, rdhm1_s2a[31]};
    wire signed [31:0] sc1_w   = (rdhm1_s2a >>> in1_rshift_i) + ((rem1 > thr1) ? 32'sd1 : 32'sd0);

    wire [31:0]        rmask2  = (32'd1 << in2_rshift_i) - 32'd1;
    wire [31:0]        rem2    = rdhm2_s2a & rmask2;
    wire [31:0]        thr2    = (rmask2 >> 1) + {31'd0, rdhm2_s2a[31]};
    wire signed [31:0] sc2_w   = (rdhm2_s2a >>> in2_rshift_i) + ((rem2 > thr2) ? 32'sd1 : 32'sd0);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v2 <= 1'b0; op2 <= 2'd0;
            sc1_s2 <= 32'sd0; sc2_s2 <= 32'sd0; mul_s2 <= 32'sd0;
        end else begin
            v2 <= v2a;
            if (v2a) begin
                op2    <= op2a;
                sc1_s2 <= sc1_w;
                sc2_s2 <= sc2_w;
                mul_s2 <= mul_s2a;
            end
        end
    end

    // Stage 3: Combine (ADD / SUB / MUL / SQDIFF)
    reg               v3;
    reg signed [31:0] comb_s3;

    wire signed [31:0] diff_s2 = sc1_s2 - sc2_s2;
    (* use_dsp = "yes" *) wire signed [33:0] sq_s2 = $signed(diff_s2[16:0]) * $signed(diff_s2[16:0]);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v3 <= 1'b0; comb_s3 <= 32'sd0;
        end else begin
            v3 <= v2;
            if (v2) begin
                case (op2)
                    2'd0: comb_s3 <= sc1_s2 + sc2_s2;
                    2'd1: comb_s3 <= diff_s2;
                    2'd2: comb_s3 <= mul_s2;
                    2'd3: comb_s3 <= sq_s2[31:0];
                endcase
            end
        end
    end

    // Stage 4: Split 32x32 signed multiply (comb_s3 * out_mult_i)
    reg               v4;
    reg               ovf4;
    (* use_dsp = "yes" *) reg signed [33:0] pp_hh4;
    (* use_dsp = "yes" *) reg signed [33:0] pp_hl4;
    (* use_dsp = "yes" *) reg signed [33:0] pp_lh4;
    (* use_dsp = "yes" *) reg [31:0]        pp_ll4;

    wire signed [16:0] c_hi_s = {comb_s3[31], comb_s3[31:16]};
    wire signed [16:0] c_lo_u = {1'b0,        comb_s3[15:0]};
    wire signed [16:0] m_hi_s = {out_mult_i[31], out_mult_i[31:16]};
    wire signed [16:0] m_lo_u = {1'b0,           out_mult_i[15:0]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v4 <= 1'b0; ovf4 <= 1'b0;
            pp_hh4 <= 34'sd0; pp_hl4 <= 34'sd0; pp_lh4 <= 34'sd0; pp_ll4 <= 32'd0;
        end else begin
            v4 <= v3;
            if (v3) begin
                ovf4   <= (comb_s3 == 32'sh80000000) && (out_mult_i == 32'sh80000000);
                pp_hh4 <= c_hi_s * m_hi_s;
                pp_hl4 <= c_hi_s * m_lo_u;
                pp_lh4 <= c_lo_u * m_hi_s;
                pp_ll4 <= comb_s3[15:0] * out_mult_i[15:0];
            end
        end
    end

    // Stage 5: Recombine 64-bit product + SRDHM
    reg               v5;
    reg signed [31:0] rdhm_s5;

    wire signed [63:0] term_hh  = {{30{pp_hh4[33]}}, pp_hh4} <<< 32;
    wire signed [63:0] term_mid = ({{30{pp_hl4[33]}}, pp_hl4} + {{30{pp_lh4[33]}}, pp_lh4}) <<< 16;
    wire signed [63:0] term_ll  = {32'd0, pp_ll4};
    wire signed [63:0] ab_out   = term_hh + term_mid + term_ll;
    wire signed [63:0] ab_ornd  = ab_out + 64'sd1073741824;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v5 <= 1'b0; rdhm_s5 <= 32'sd0;
        end else begin
            v5 <= v4;
            if (v4) begin
                rdhm_s5 <= ovf4 ? 32'sh7FFFFFFF : ab_ornd[62:31];
            end
        end
    end

    // Stage 6: RoundingDivideByPOT + out_off + clamp
    wire [31:0]        rmask_o = (32'd1 << out_rshift_i) - 32'd1;
    wire [31:0]        rem_o   = rdhm_s5 & rmask_o;
    wire [31:0]        thr_o   = (rmask_o >> 1) + {31'd0, rdhm_s5[31]};
    wire signed [31:0] pot_o   = (rdhm_s5 >>> out_rshift_i) + ((rem_o > thr_o) ? 32'sd1 : 32'sd0);
    wire signed [31:0] sum_o   = pot_o + {{16{out_off_i[15]}}, out_off_i};
    wire signed [31:0] min_e   = {{24{act_min_i[7]}}, act_min_i};
    wire signed [31:0] max_e   = {{24{act_max_i[7]}}, act_max_i};
    wire signed [31:0] clamp_o = (sum_o < min_e) ? min_e : (sum_o > max_e) ? max_e : sum_o;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done_o <= 1'b0;
            out_o  <= 8'sd0;
        end else begin
            done_o <= v5;
            if (v5) begin
                out_o <= clamp_o[7:0];
            end
        end
    end
endmodule

module npu_ew_simd (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start_i,
    input  wire [1:0]         op_i,
    input  wire [31:0]        a4_i,
    input  wire [31:0]        b4_i,

    input  wire signed [15:0] off1_i,
    input  wire signed [15:0] off2_i,
    input  wire signed [31:0] in1_mult_i,
    input  wire [4:0]         in1_rshift_i,
    input  wire signed [31:0] in2_mult_i,
    input  wire [4:0]         in2_rshift_i,
    input  wire [4:0]         lshift_i,
    input  wire signed [31:0] out_mult_i,
    input  wire [4:0]         out_lshift_i,
    input  wire [4:0]         out_rshift_i,
    input  wire signed [15:0] out_off_i,
    input  wire signed [7:0]  act_min_i,
    input  wire signed [7:0]  act_max_i,

    output wire               done_o,
    output wire [31:0]        out4_o
);
    wire [3:0] lane_done;
    assign done_o = lane_done[0];

    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : g_ew
            wire signed [7:0] lane_out;
            npu_ew_lane u_lane (
                .clk          (clk),
                .rst_n        (rst_n),
                .start_i      (start_i),
                .op_i         (op_i),
                .a_i          (a4_i[k*8 +: 8]),
                .b_i          (b4_i[k*8 +: 8]),
                .off1_i       (off1_i),
                .off2_i       (off2_i),
                .in1_mult_i   (in1_mult_i),
                .in1_rshift_i (in1_rshift_i),
                .in2_mult_i   (in2_mult_i),
                .in2_rshift_i (in2_rshift_i),
                .lshift_i     (lshift_i),
                .out_mult_i   (out_mult_i),
                .out_lshift_i (out_lshift_i),
                .out_rshift_i (out_rshift_i),
                .out_off_i    (out_off_i),
                .act_min_i    (act_min_i),
                .act_max_i    (act_max_i),
                .done_o       (lane_done[k]),
                .out_o        (lane_out)
            );
            assign out4_o[k*8 +: 8] = lane_out;
        end
    endgenerate
endmodule
