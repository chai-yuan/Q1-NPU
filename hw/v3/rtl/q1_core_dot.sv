`default_nettype none

/*
============================================================================
q1_core_dot (Q1-NPU v3 二值点积与列权重缩放流水线)
----------------------------------------------------------------------------
模块职责：
- 实现单个计算单元的 II = 2 轻量化数据通路，完成 128 维有符号 INT8 激活与
   1-bit 二值权重的点积与权重缩放，输出私有 uFP32 结果。
  合法激活为 [-127, +127]，在 8-bit 有符号表示内可精确条件取反。
- 数据通路分段结构：
  - 64 路二值点积树：复用 1 棵 64 路有符号 INT8 条件取反加法树（中点插入流水
    寄存器保障高频时序），经低半拍 (phase_hi = 0) 与高半拍 (phase_hi = 1)
    各得到 [-8128, +8128] 的半组和，合并为 16-bit 有符号点积 D (范围 [-16256, +16256])
  - 紧凑 15x11 权重缩放：取 |D|（14 个有效位）与列权重 FP16 缩放因子的 11-bit 有效尾数
    做无符号整数乘法，经前导零计数一步规格化为 uFP32，省去完整 24x24 浮点乘法器
  - 输出保持到下一笔有效结果，供下游分拍处理同一组数据。
============================================================================
*/
module q1_core_dot #(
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

    // uFP32 点积缩放结果输出接口
    output wire                  out_valid,
    output logic [31:0]          out_ufp32
);
    import q1_fp_math::*;

    // 第一级组合：将 64 路条件取反激活拆成 8 组 x 8 路求和
    logic signed [11:0] grp_sum_c [0:7];
    always_comb begin
        for (int g = 0; g < 8; g++) begin
            logic signed [7:0] term [0:7];
            logic signed [8:0] pair_sum [0:3];
            logic signed [9:0] quad_sum [0:1];
            for (int i = 0; i < 8; i++) begin
                logic signed [7:0] a_val;
                a_val = $signed(act_slice[(g*8 + i)*8 +: 8]);
                term[i] = wgt_bits[g*8 + i] ? a_val : -a_val;
            end
            for (int p = 0; p < 4; p++) begin
                pair_sum[p] = 9'(term[2*p]) + 9'(term[2*p+1]);
            end
            for (int p = 0; p < 2; p++) begin
                quad_sum[p] = 10'(pair_sum[2*p]) + 10'(pair_sum[2*p+1]);
            end
            grp_sum_c[g] = 12'(quad_sum[0]) + 12'(quad_sum[1]);
        end
    end

    // Stage 1 流水寄存器（加法树中点）
    logic               s1_valid_q;
    logic               s1_phase_hi_q;
    logic signed [11:0] s1_grp_sum_q [0:7];
    logic [15:0]        s1_wgt_scale_q;

    // 第二级组合：合并 8 组得 64 路半组和
    logic signed [14:0] half_sum_c;
    always_comb begin
        logic signed [12:0] pair_sum [0:3];
        logic signed [13:0] quad_sum [0:1];
        for (int g = 0; g < 4; g++) begin
            pair_sum[g] = 13'(s1_grp_sum_q[2*g]) + 13'(s1_grp_sum_q[2*g+1]);
        end
        for (int g = 0; g < 2; g++) begin
            quad_sum[g] = 14'(pair_sum[2*g]) + 14'(pair_sum[2*g+1]);
        end
        half_sum_c = 15'(quad_sum[0]) + 15'(quad_sum[1]);
    end

    // Stage 2 流水寄存器（两半拍合并得 16-bit 精确点积）
    logic signed [14:0] low_half_sum_q;
    logic               s2_valid_q;
    logic signed [15:0] s2_dot_q;
    logic [15:0]        s2_wgt_scale_q;

    // 权重尾数乘法与归一化。
    dot16_scale_product_t weight_product_q;
    logic [1:0]           weight_valid_q;

    always_ff @(posedge clock) begin
        if (reset) begin
            s1_valid_q       <= 1'b0;
            s1_phase_hi_q    <= 1'b0;
            s1_wgt_scale_q   <= 16'd0;
            low_half_sum_q   <= 15'sd0;
            s2_valid_q       <= 1'b0;
            s2_dot_q         <= 16'sd0;
            s2_wgt_scale_q   <= 16'd0;
            weight_valid_q   <= '0;
            for (int g = 0; g < 8; g++) begin
                s1_grp_sum_q[g] <= 12'sd0;
            end
        end else begin
            // Stage 1
            s1_valid_q       <= in_valid;
            s1_phase_hi_q    <= in_phase_hi;
            s1_wgt_scale_q   <= wgt_scale_fp16;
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
            weight_valid_q   <= {weight_valid_q[0], s2_valid_q};
        end
        weight_product_q <= dot16_scale_product(s2_dot_q, s2_wgt_scale_q);
        if (weight_valid_q[0]) out_ufp32 <= dot16_scale_finish(weight_product_q);
    end

    assign out_valid = weight_valid_q[1];

endmodule

`default_nettype wire
