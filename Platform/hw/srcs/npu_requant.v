`timescale 1ns / 1ps

// 6-stage pipelined, bit-exact TFLM double-rounding requantizer:
//   acc = dot + col_const + zpB * a_row_sum
//   x   = acc << left_shift
//   y   = RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x, mult), right_shift)
//   out = clamp(y + zpOut, act_min, act_max)
// Throughput: 1 output element per clock cycle.
module npu_requant (
    input  wire               clk,
    input  wire               rst_n,

    input  wire               valid_i,
    input  wire [11:0]        c_word_addr_i,
    input  wire [1:0]         c_byte_lane_i,
    input  wire signed [31:0] dot_i,
    input  wire signed [19:0] a_row_sum_i,
    input  wire signed [31:0] col_const_i,

    // Layer quantization configuration (stable throughout tile run)
    input  wire signed [15:0] zpB_i,
    input  wire signed [31:0] quant_mult_i,
    input  wire [4:0]         left_shift_i,
    input  wire [4:0]         right_shift_i,
    input  wire signed [15:0] zpOut_i,
    input  wire signed [7:0]  act_min_i,
    input  wire signed [7:0]  act_max_i,

    output reg                valid_o,
    output reg  [11:0]        c_word_addr_o,
    output reg  [1:0]         c_byte_lane_o,
    output reg  signed [7:0]  byte_o,
    output wire               busy_o
);
    // Stage 1: zpB * a_row_sum
    reg               v1;
    reg [11:0]        addr1;
    reg [1:0]         lane1;
    reg signed [31:0] dot1, colc1;
    (* use_dsp = "yes" *) reg signed [35:0] zpb_prod1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0;
            addr1 <= 12'd0; lane1 <= 2'd0;
            dot1 <= 32'sd0; colc1 <= 32'sd0; zpb_prod1 <= 36'sd0;
        end else begin
            v1 <= valid_i;
            if (valid_i) begin
                addr1     <= c_word_addr_i;
                lane1     <= c_byte_lane_i;
                dot1      <= dot_i;
                colc1     <= col_const_i;
                zpb_prod1 <= zpB_i * a_row_sum_i;
            end
        end
    end

    // Stage 2: Full int32 accumulator + left shift
    reg               v2;
    reg [11:0]        addr2;
    reg [1:0]         lane2;
    reg signed [31:0] x_s2;

    wire signed [31:0] acc_s1 = dot1 + colc1 + zpb_prod1[31:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v2 <= 1'b0;
            addr2 <= 12'd0; lane2 <= 2'd0; x_s2 <= 32'sd0;
        end else begin
            v2 <= v1;
            if (v1) begin
                addr2 <= addr1;
                lane2 <= lane1;
                x_s2  <= acc_s1 <<< left_shift_i;
            end
        end
    end

    // Stage 3: 32x32 signed multiply split into 16-bit partial products for fast Artix-7 timing.
    // Let x = x_hi * 2^16 + x_lo (x_hi signed 16b, x_lo unsigned 16b)
    // Let m = m_hi * 2^16 + m_lo (m_hi signed 16b, m_lo unsigned 16b; note m >= 0)
    reg               v3;
    reg [11:0]        addr3;
    reg [1:0]         lane3;
    reg               ovf3;
    (* use_dsp = "yes" *) reg signed [33:0] pp_hh3; // x_hi * m_hi
    (* use_dsp = "yes" *) reg signed [33:0] pp_hl3; // x_hi * m_lo
    (* use_dsp = "yes" *) reg signed [33:0] pp_lh3; // x_lo * m_hi
    (* use_dsp = "yes" *) reg [31:0]        pp_ll3; // x_lo * m_lo

    wire signed [16:0] x_hi_s = {x_s2[31], x_s2[31:16]};
    wire signed [16:0] x_lo_u = {1'b0,     x_s2[15:0]};
    wire signed [16:0] m_hi_s = {quant_mult_i[31], quant_mult_i[31:16]};
    wire signed [16:0] m_lo_u = {1'b0,             quant_mult_i[15:0]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v3 <= 1'b0;
            addr3 <= 12'd0; lane3 <= 2'd0; ovf3 <= 1'b0;
            pp_hh3 <= 34'sd0; pp_hl3 <= 34'sd0; pp_lh3 <= 34'sd0; pp_ll3 <= 32'd0;
        end else begin
            v3 <= v2;
            if (v2) begin
                addr3  <= addr2;
                lane3  <= lane2;
                ovf3   <= (x_s2 == 32'sh80000000) && (quant_mult_i == 32'sh80000000);
                pp_hh3 <= x_hi_s * m_hi_s;
                pp_hl3 <= x_hi_s * m_lo_u;
                pp_lh3 <= x_lo_u * m_hi_s;
                pp_ll3 <= x_s2[15:0] * quant_mult_i[15:0];
            end
        end
    end

    // Stage 4: Recombine exact 64-bit signed product + SaturatingRoundingDoublingHighMul
    // Identity verified against gemmlowp::SaturatingRoundingDoublingHighMul:
    //   For all signed 64-bit ab_64 (except INT32_MIN * INT32_MIN overflow):
    //   trunc_div(ab_64 + (ab_64 >= 0 ? 2^30 : 1 - 2^30), 2^31) == (ab_64 + 2^30) >>> 31.
    reg               v4;
    reg [11:0]        addr4;
    reg [1:0]         lane4;
    reg signed [31:0] rdhm4;

    wire signed [63:0] term_hh = {{30{pp_hh3[33]}}, pp_hh3} <<< 32;
    wire signed [63:0] term_mid = ({{30{pp_hl3[33]}}, pp_hl3} + {{30{pp_lh3[33]}}, pp_lh3}) <<< 16;
    wire signed [63:0] term_ll = {32'd0, pp_ll3};
    wire signed [63:0] ab_64   = term_hh + term_mid + term_ll;
    wire signed [63:0] ab_rnd  = ab_64 + 64'sd1073741824; // + (1 << 30)

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v4 <= 1'b0;
            addr4 <= 12'd0; lane4 <= 2'd0; rdhm4 <= 32'sd0;
        end else begin
            v4 <= v3;
            if (v3) begin
                addr4 <= addr3;
                lane4 <= lane3;
                rdhm4 <= ovf3 ? 32'sh7FFFFFFF : ab_rnd[62:31];
            end
        end
    end

    // Stage 5: RoundingDivideByPOT(rdhm4, right_shift_i)
    reg               v5;
    reg [11:0]        addr5;
    reg [1:0]         lane5;
    reg signed [31:0] pot5;

    wire [31:0] rmask      = (32'd1 << right_shift_i) - 32'd1;
    wire [31:0] remainder  = rdhm4 & rmask;
    wire [31:0] threshold  = (rmask >> 1) + {31'd0, rdhm4[31]};
    wire        round_up   = (remainder > threshold);
    wire signed [31:0] pot_val = (rdhm4 >>> right_shift_i) + (round_up ? 32'sd1 : 32'sd0);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v5 <= 1'b0;
            addr5 <= 12'd0; lane5 <= 2'd0; pot5 <= 32'sd0;
        end else begin
            v5 <= v4;
            if (v4) begin
                addr5 <= addr4;
                lane5 <= lane4;
                pot5  <= pot_val;
            end
        end
    end

    // Stage 6: Add zpOut and clamp to [act_min_i, act_max_i]
    wire signed [31:0] shifted_out = pot5 + {{16{zpOut_i[15]}}, zpOut_i};
    wire signed [31:0] min_ext     = {{24{act_min_i[7]}}, act_min_i};
    wire signed [31:0] max_ext     = {{24{act_max_i[7]}}, act_max_i};
    wire signed [31:0] clamped_val = (shifted_out < min_ext) ? min_ext :
                                     (shifted_out > max_ext) ? max_ext : shifted_out;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_o       <= 1'b0;
            c_word_addr_o <= 12'd0;
            c_byte_lane_o <= 2'd0;
            byte_o        <= 8'sd0;
        end else begin
            valid_o <= v5;
            if (v5) begin
                c_word_addr_o <= addr5;
                c_byte_lane_o <= lane5;
                byte_o        <= clamped_val[7:0];
            end
        end
    end

    assign busy_o = v1 | v2 | v3 | v4 | v5 | valid_o;
endmodule
