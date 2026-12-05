`default_nettype none

/*
============================================================================
q1_core_unit (Q1-NPU v3 单单元轻量化二值点积与缩放流水线)
----------------------------------------------------------------------------
模块职责：
- 实现单个计算单元的 II = 2 轻量化数据通路，完成 128 维有符号 INT8 激活与
  1-bit 二值权重的点积、权重缩放及可选行反量化乘法，输出私有 uFP32 结果。
  合法激活为 [-127, +127]，在 8-bit 有符号表示内可精确条件取反。
- 数据通路分段结构：
  - 64 路二值点积树：复用 1 棵 64 路有符号 INT8 条件取反加法树（中点插入流水
    寄存器保障高频时序），经低半拍 (phase_hi = 0) 与高半拍 (phase_hi = 1)
    各得到 [-8128, +8128] 的半组和，合并为 16-bit 有符号点积 D (范围 [-16256, +16256])
  - 紧凑 15x11 权重缩放：取 |D|（14 个有效位）与列权重 FP16 缩放因子的 11-bit 有效尾数
    做无符号整数乘法，经前导零计数一步规格化为 uFP32，省去完整 24x24 浮点乘法器
  - 行反量化乘法：当 row_dequant_en == 1 时乘以行共享 row_scale_ufp32（两级流水
    简化浮点乘法），否则直接旁路输出
============================================================================
*/
module q1_core_unit #(
    parameter int unsigned HALF_K = 64
) (
    input  wire                  clock,
    input  wire                  reset,

    // 半拍输入控制与数据接口
    input  wire                  in_valid,
    input  wire                  in_phase_hi,
    input  wire [(HALF_K*8)-1:0] act_slice,
    input  wire [HALF_K-1:0]     wgt_bits,
    input  wire [15:0]           wgt_scale_fp16,
    input  wire [31:0]           row_scale_ufp32,
    input  wire                  row_dequant_en,

    // uFP32 点积缩放结果输出接口
    output wire                  out_valid,
    output wire [31:0]           out_ufp32
);
    import q1_fp_math::*;

    // 第一级组合：将 64 路条件取反激活拆成 8 组 x 8 路求和
    logic signed [11:0] grp_sum_c [0:7];
    always_comb begin
        for (int g = 0; g < 8; g++) begin
            logic signed [11:0] acc;
            acc = 12'sd0;
            for (int i = 0; i < 8; i++) begin
                logic signed [7:0] a_val;
                logic signed [7:0] term;
                a_val = $signed(act_slice[(g*8 + i)*8 +: 8]);
                term  = wgt_bits[g*8 + i] ? a_val : -a_val;
                acc   = acc + {{4{term[7]}}, term};
            end
            grp_sum_c[g] = acc;
        end
    end

    // Stage 1 流水寄存器（加法树中点）
    logic               s1_valid_q;
    logic               s1_phase_hi_q;
    logic signed [11:0] s1_grp_sum_q [0:7];
    logic [15:0]        s1_wgt_scale_q;
    logic [31:0]        s1_row_scale_q;
    logic               s1_row_dequant_q;

    // 第二级组合：合并 8 组得 64 路半组和
    logic signed [14:0] half_sum_c;
    always_comb begin
        half_sum_c = 15'sd0;
        for (int g = 0; g < 8; g++) begin
            half_sum_c = half_sum_c + {{3{s1_grp_sum_q[g][11]}}, s1_grp_sum_q[g]};
        end
    end

    // Stage 2 流水寄存器（两半拍合并得 16-bit 精确点积）
    logic signed [14:0] low_half_sum_q;
    logic               s2_valid_q;
    logic signed [15:0] s2_dot_q;
    logic [15:0]        s2_wgt_scale_q;
    logic [31:0]        s2_row_scale_q;
    logic               s2_row_dequant_q;

    // Stage 3 流水寄存器（15x11 权重缩放归一化为 uFP32）
    logic               s3_valid_q;
    logic [31:0]        s3_ufp32_q;
    logic [31:0]        s3_row_scale_q;
    logic               s3_row_dequant_q;

    // Stage 4 流水寄存器（可选行反量化乘法）
    logic               s4_valid_q;
    logic [31:0]        s4_ufp32_q;

    always_ff @(posedge clock) begin
        if (reset) begin
            s1_valid_q       <= 1'b0;
            s1_phase_hi_q    <= 1'b0;
            s1_wgt_scale_q   <= 16'd0;
            s1_row_scale_q   <= 32'd0;
            s1_row_dequant_q <= 1'b0;
            low_half_sum_q   <= 15'sd0;
            s2_valid_q       <= 1'b0;
            s2_dot_q         <= 16'sd0;
            s2_wgt_scale_q   <= 16'd0;
            s2_row_scale_q   <= 32'd0;
            s2_row_dequant_q <= 1'b0;
            s3_valid_q       <= 1'b0;
            s3_ufp32_q       <= 32'd0;
            s3_row_scale_q   <= 32'd0;
            s3_row_dequant_q <= 1'b0;
            s4_valid_q       <= 1'b0;
            s4_ufp32_q       <= 32'd0;
            for (int g = 0; g < 8; g++) begin
                s1_grp_sum_q[g] <= 12'sd0;
            end
        end else begin
            // Stage 1
            s1_valid_q       <= in_valid;
            s1_phase_hi_q    <= in_phase_hi;
            s1_wgt_scale_q   <= wgt_scale_fp16;
            s1_row_scale_q   <= row_scale_ufp32;
            s1_row_dequant_q <= row_dequant_en;
            for (int g = 0; g < 8; g++) begin
                s1_grp_sum_q[g] <= grp_sum_c[g];
            end

            // Stage 2
            if (s1_valid_q && !s1_phase_hi_q) begin
                low_half_sum_q <= half_sum_c;
            end
            s2_valid_q       <= s1_valid_q && s1_phase_hi_q;
            s2_dot_q         <= {low_half_sum_q[14], low_half_sum_q} + {half_sum_c[14], half_sum_c};
            s2_wgt_scale_q   <= s1_wgt_scale_q;
            s2_row_scale_q   <= s1_row_scale_q;
            s2_row_dequant_q <= s1_row_dequant_q;

            // Stage 3
            s3_valid_q       <= s2_valid_q;
            s3_ufp32_q       <= dot16_scale_fp16_to_ufp32(s2_dot_q, s2_wgt_scale_q);
            s3_row_scale_q   <= s2_row_scale_q;
            s3_row_dequant_q <= s2_row_dequant_q;

            // Stage 4
            s4_valid_q       <= s3_valid_q;
            s4_ufp32_q       <= s3_row_dequant_q ? ufp32_mul(s3_ufp32_q, s3_row_scale_q) : s3_ufp32_q;
        end
    end

    assign out_valid = s4_valid_q;
    assign out_ufp32 = s4_ufp32_q;

endmodule

`default_nettype wire
