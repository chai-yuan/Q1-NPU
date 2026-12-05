`default_nettype none

/*
============================================================================
q1_epilogue_pipe (Q1-NPU v3 四路流式可编程后处理流水线)
----------------------------------------------------------------------------
模块职责：
- 实现 4 通道并行、II = 1 吞吐的流式后处理向量流水线，供 q1_store_engine 在
  写回前完成通道仿射变换、可编程分段线性激活与二元残差/门控融合。
- 流水线各阶段功能：
  - Stage E1 (通道缩放与偏置)：按 scale_en / bias_en 执行 x1 = x0 * s_ch + b_ch，
    未使能时对应乘法置 1.0 或加法置 0.0 直通
  - Stage E2 & E3 (单目激活)：支持 NONE、RELU 与 66 项可编程 PWL_LUT 查表插值；
    PWL 按左闭右开区间寻址 (x < -8 选 64, x >= 8 选 65, [-8, 8) 按步长 0.25 映射
    至 0..63)，纯组合多路复用器无冲突读取 {b_fp16, k_fp16} 并计算 x2 = k * x1 + b
  - Stage E4 (二元残差/门控融合)：支持 NONE、FUSE_ADD (x2 + aux) 与 FUSE_MUL (x2 * aux)
  - Stage E5 (格式出口)：同时输出精简 uFP32（供 Q8_G128 行量化复用）与转换后的
    4x BF16（供 BF16 模式 1:1 零齿轮箱直推外部写 FIFO），透传有效通道掩码与行尾标记
============================================================================
*/
module q1_epilogue_pipe #(
    parameter int unsigned LANES       = 4,
    parameter int unsigned PWL_ENTRIES = 66
) (
    input  wire                        clock,
    input  wire                        reset,

    // 后处理模式静态配置（单条 OP_STORE 期间保持不变）
    input  wire                        cfg_scale_en,
    input  wire                        cfg_bias_en,
    input  wire [1:0]                  cfg_act_mode,
    input  wire [1:0]                  cfg_fuse_mode,

    // 全局常驻 PWL LUT 扁平只读总线 (66 项 x 32-bit {b_fp16, k_fp16})
    input  wire [(PWL_ENTRIES*32)-1:0] pwl_lut_flat,

    // 4 通道输入流接口
    input  wire                        in_valid,
    output wire                        in_ready,
    input  wire [(LANES*32)-1:0]       in_acc_ufp32,
    input  wire [(LANES*16)-1:0]       in_scale_bf16,
    input  wire [(LANES*16)-1:0]       in_bias_bf16,
    input  wire [(LANES*16)-1:0]       in_aux_bf16,
    input  wire [LANES-1:0]            in_lane_mask,
    input  wire                        in_row_last,

    // 4 通道输出流接口
    output wire                        out_valid,
    input  wire                        out_ready,
    output wire [(LANES*32)-1:0]       out_ufp32,
    output wire [(LANES*16)-1:0]       out_bf16,
    output wire [LANES-1:0]            out_lane_mask,
    output wire                        out_row_last
);
    import q1_pkg::*;
    import q1_fp_math::*;

    // PWL 66 项区间寻址（左闭右开区间定义）
    function automatic logic [6:0] pwl_index(input logic [31:0] x);
        logic        sign;
        logic [7:0]  exp;
        logic [22:0] mant;
        logic [23:0] sig;
        int          shift;
        logic [4:0]  q;
        logic        r;
        logic [23:0] rem_mask;
        sign = x[31];
        exp  = x[30:23];
        mant = x[22:0];

        if (exp == 8'h00) begin
            return 7'd32; // +0.0 与 -0.0 均选 32
        end
        if (exp >= 8'd130) begin
            if (sign) begin
                if ((exp == 8'd130) && (mant == 23'd0)) begin
                    return 7'd0;  // 精确 -8.0 选 0
                end else begin
                    return 7'd64; // x < -8.0 选 64
                end
            end else begin
                return 7'd65;     // x >= +8.0 选 65
            end
        end

        sig   = {1'b1, mant};
        shift = 148 - int'(exp);
        if (shift >= 24) begin
            q = 5'd0;
            r = 1'b1;
        end else begin
            q        = 5'(sig >> shift);
            rem_mask = (24'd1 << shift) - 24'd1;
            r        = ((sig & rem_mask) != 24'd0);
        end

        if (!sign) begin
            return 7'd32 + {2'd0, q};
        end else begin
            return 7'd32 - {2'd0, q} - {6'd0, r};
        end
    endfunction

    // 四级流水寄存器（统一全局反压使能，简洁无损）
    logic                    s1_valid_q;
    logic [(LANES*32)-1:0]   s1_x1_q;
    logic [(LANES*16)-1:0]   s1_aux_q;
    logic [LANES-1:0]        s1_mask_q;
    logic                    s1_last_q;

    logic                    s2_valid_q;
    logic [(LANES*32)-1:0]   s2_x1_q;
    logic [(LANES*32)-1:0]   s2_k_q;
    logic [(LANES*32)-1:0]   s2_b_q;
    logic [(LANES*16)-1:0]   s2_aux_q;
    logic [LANES-1:0]        s2_mask_q;
    logic                    s2_last_q;

    logic                    s3_valid_q;
    logic [(LANES*32)-1:0]   s3_x2_q;
    logic [(LANES*16)-1:0]   s3_aux_q;
    logic [LANES-1:0]        s3_mask_q;
    logic                    s3_last_q;

    logic                    s4_valid_q;
    logic [(LANES*32)-1:0]   s4_x3_q;
    logic [(LANES*16)-1:0]   s4_bf16_q;
    logic [LANES-1:0]        s4_mask_q;
    logic                    s4_last_q;

    wire pipe_en = !s4_valid_q || out_ready;

    assign in_ready      = pipe_en;
    assign out_valid     = s4_valid_q;
    assign out_ufp32     = s4_x3_q;
    assign out_bf16      = s4_bf16_q;
    assign out_lane_mask = s4_mask_q;
    assign out_row_last  = s4_last_q;

    always_ff @(posedge clock) begin
        if (reset) begin
            s1_valid_q <= 1'b0;
            s2_valid_q <= 1'b0;
            s3_valid_q <= 1'b0;
            s4_valid_q <= 1'b0;
            s1_x1_q    <= '0;
            s1_aux_q   <= '0;
            s1_mask_q  <= '0;
            s1_last_q  <= 1'b0;
            s2_x1_q    <= '0;
            s2_k_q     <= '0;
            s2_b_q     <= '0;
            s2_aux_q   <= '0;
            s2_mask_q  <= '0;
            s2_last_q  <= 1'b0;
            s3_x2_q    <= '0;
            s3_aux_q   <= '0;
            s3_mask_q  <= '0;
            s3_last_q  <= 1'b0;
            s4_x3_q    <= '0;
            s4_bf16_q  <= '0;
            s4_mask_q  <= '0;
            s4_last_q  <= 1'b0;
        end else if (pipe_en) begin
            // Stage E1: Scale + Bias
            s1_valid_q <= in_valid;
            s1_aux_q   <= in_aux_bf16;
            s1_mask_q  <= in_lane_mask;
            s1_last_q  <= in_row_last;
            for (int l = 0; l < LANES; l++) begin
                logic [31:0] v_acc;
                logic [31:0] v_scaled;
                logic [31:0] v_biased;
                v_acc    = in_acc_ufp32[l*32 +: 32];
                v_scaled = cfg_scale_en
                         ? ufp32_mul(v_acc, bf16_to_ufp32(in_scale_bf16[l*16 +: 16]))
                         : v_acc;
                v_biased = cfg_bias_en
                         ? ufp32_add(v_scaled, bf16_to_ufp32(in_bias_bf16[l*16 +: 16]))
                         : v_scaled;
                s1_x1_q[l*32 +: 32] <= v_biased;
            end

            // Stage E2: PWL 查表与系数解包
            s2_valid_q <= s1_valid_q;
            s2_x1_q    <= s1_x1_q;
            s2_aux_q   <= s1_aux_q;
            s2_mask_q  <= s1_mask_q;
            s2_last_q  <= s1_last_q;
            for (int l = 0; l < LANES; l++) begin
                logic [6:0]  idx;
                logic [31:0] entry;
                idx   = pwl_index(s1_x1_q[l*32 +: 32]);
                entry = pwl_lut_flat[idx*32 +: 32];
                s2_k_q[l*32 +: 32] <= fp16_to_ufp32(entry[15:0]);
                s2_b_q[l*32 +: 32] <= fp16_to_ufp32(entry[31:16]);
            end

            // Stage E3: 单目激活 (NONE / RELU / PWL)
            s3_valid_q <= s2_valid_q;
            s3_aux_q   <= s2_aux_q;
            s3_mask_q  <= s2_mask_q;
            s3_last_q  <= s2_last_q;
            for (int l = 0; l < LANES; l++) begin
                logic [31:0] x1_v;
                logic [31:0] x2_v;
                x1_v = s2_x1_q[l*32 +: 32];
                case (cfg_act_mode)
                    Q1_ACT_MODE_RELU:    x2_v = x1_v[31] ? UFP32_ZERO : x1_v;
                    Q1_ACT_MODE_PWL_LUT: x2_v = ufp32_add(
                                                    ufp32_mul(s2_k_q[l*32 +: 32], x1_v),
                                                    s2_b_q[l*32 +: 32]
                                                );
                    default:             x2_v = x1_v;
                endcase
                s3_x2_q[l*32 +: 32] <= x2_v;
            end

            // Stage E4 & E5: 二元融合 + BF16 出口转换
            s4_valid_q <= s3_valid_q;
            s4_mask_q  <= s3_mask_q;
            s4_last_q  <= s3_last_q;
            for (int l = 0; l < LANES; l++) begin
                logic [31:0] x2_v;
                logic [31:0] aux_v;
                logic [31:0] x3_v;
                x2_v  = s3_x2_q[l*32 +: 32];
                aux_v = bf16_to_ufp32(s3_aux_q[l*16 +: 16]);
                case (cfg_fuse_mode)
                    Q1_FUSE_ADD: x3_v = ufp32_add(x2_v, aux_v);
                    Q1_FUSE_MUL: x3_v = ufp32_mul(x2_v, aux_v);
                    default:     x3_v = x2_v;
                endcase
                s4_x3_q[l*32 +: 32]   <= x3_v;
                s4_bf16_q[l*16 +: 16] <= ufp32_to_bf16(x3_v);
            end
        end
    end

endmodule

`default_nettype wire
