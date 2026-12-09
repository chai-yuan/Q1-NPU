`default_nettype none

/*
============================================================================
q1_epilogue_pipe (Q1-NPU v3 四路流式可编程后处理流水线)
----------------------------------------------------------------------------
模块职责：
- 实现 4 通道并行、II = 1 吞吐的流式后处理向量流水线，供 q1_store_engine 在
  写回前完成通道仿射变换、可编程分段线性激活与二元残差/门控融合。
- 缩放/偏置、单目激活、融合/格式转换分别使用可停顿的流水段。
- PWL 按左闭右开区间寻址，读出 {b_fp16, k_fp16} 后分拍计算 x2 = k * x1 + b。
- 输出 uFP32 与 BF16，并透传有效通道掩码与行尾标记。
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
        logic [4:0]  q;
        logic        r;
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

        // q = floor(|x| * 4), r indicates a nonzero remainder.
        case (exp)
            8'd125: begin q = 5'd1;                r = |mant;       end
            8'd126: begin q = {3'b000, 1'b1, mant[22]};   r = |mant[21:0]; end
            8'd127: begin q = {2'b00, 1'b1, mant[22:21]}; r = |mant[20:0]; end
            8'd128: begin q = {1'b0, 1'b1, mant[22:20]};  r = |mant[19:0]; end
            8'd129: begin q = {1'b1, mant[22:19]};        r = |mant[18:0]; end
            default: begin q = 5'd0;               r = 1'b1;        end
        endcase

        if (!sign) begin
            return {2'b01, q};
        end else begin
            return 7'd32 - {2'd0, q} - {6'd0, r};
        end
    endfunction

    localparam int MUL_STAGES = 3;
    localparam int ADD_STAGES = 5;
    localparam int AFFINE_STAGES = 1 + MUL_STAGES + ADD_STAGES;
    localparam int ACT_STAGES    = 3 + MUL_STAGES + ADD_STAGES;
    localparam int FUSE_STAGES   = 1 + ADD_STAGES + 2;

    typedef struct packed {
        logic [(LANES*16)-1:0] aux;
        logic [LANES-1:0]      mask;
        logic                  last;
    } ep_meta_t;

    ep_meta_t affine_meta_q [0:AFFINE_STAGES-1];
    ep_meta_t act_meta_q    [0:ACT_STAGES-1];
    logic [LANES:0] fuse_meta_q [0:FUSE_STAGES-1];
    logic [AFFINE_STAGES-1:0] affine_valid_q;
    logic [ACT_STAGES-1:0]    act_valid_q;
    logic [FUSE_STAGES-1:0]   fuse_valid_q;
    wire fuse_advance   = !fuse_valid_q[FUSE_STAGES-1] || out_ready;
    wire act_advance    = !act_valid_q[ACT_STAGES-1] || fuse_advance;
    wire affine_advance = !affine_valid_q[AFFINE_STAGES-1] || act_advance;

    assign in_ready = affine_advance;
    assign out_valid = fuse_valid_q[FUSE_STAGES-1];
    assign {out_lane_mask, out_row_last} = fuse_meta_q[FUSE_STAGES-1];

    always_ff @(posedge clock) begin
        if (reset) begin
            affine_valid_q <= '0;
            act_valid_q    <= '0;
            fuse_valid_q   <= '0;
        end else begin
            if (affine_advance) affine_valid_q <= {affine_valid_q[AFFINE_STAGES-2:0], in_valid};
            if (act_advance)    act_valid_q    <= {act_valid_q[ACT_STAGES-2:0], affine_valid_q[AFFINE_STAGES-1]};
            if (fuse_advance)   fuse_valid_q   <= {fuse_valid_q[FUSE_STAGES-2:0], act_valid_q[ACT_STAGES-1]};
        end
        if (affine_advance) begin
            affine_meta_q[0] <= {in_aux_bf16, in_lane_mask, in_row_last};
            for (int s = 1; s < AFFINE_STAGES; s++) affine_meta_q[s] <= affine_meta_q[s-1];
        end
        if (act_advance) begin
            act_meta_q[0] <= affine_meta_q[AFFINE_STAGES-1];
            for (int s = 1; s < ACT_STAGES; s++) act_meta_q[s] <= act_meta_q[s-1];
        end
        if (fuse_advance) begin
            fuse_meta_q[0] <= {act_meta_q[ACT_STAGES-1].mask, act_meta_q[ACT_STAGES-1].last};
            for (int s = 1; s < FUSE_STAGES; s++) fuse_meta_q[s] <= fuse_meta_q[s-1];
        end
    end

    // Capture SRAM data and parameters before entering the floating-point stages.
    for (genvar l = 0; l < LANES; l++) begin : g_lane
        logic [23:0] acc_q, scale_q;
        logic [15:0] bias_q [0:MUL_STAGES];
        wire [23:0] scaled, affine_result;

        always_ff @(posedge clock) begin
            if (affine_advance) begin
                acc_q     <= ufp32_to_ufp24(in_acc_ufp32[l*32 +: 32]);
                scale_q   <= ufp32_to_ufp24(bf16_to_ufp32(in_scale_bf16[l*16 +: 16]));
                bias_q[0] <= in_bias_bf16[l*16 +: 16];
                for (int s = 1; s <= MUL_STAGES; s++) bias_q[s] <= bias_q[s-1];
            end
        end

        q1_ufp24_mul_pipe u_scale (
            .clock(clock), .advance(affine_advance), .bypass(!cfg_scale_en),
            .a(acc_q), .b(scale_q), .result(scaled)
        );
        q1_ufp24_add_pipe u_bias (
            .clock(clock), .advance(affine_advance), .bypass(!cfg_bias_en),
            .a(scaled),
            .b(ufp32_to_ufp24(bf16_to_ufp32(bias_q[MUL_STAGES]))),
            .result(affine_result)
        );

        logic [6:0] index_q;
        logic [31:0] entry_q;
        logic [23:0] pwl_arg_q, pwl_k_q;
        logic [23:0] act_arg_q [0:1];
        logic [15:0] pwl_b_q [0:MUL_STAGES];
        wire [23:0] pwl_product, act_result;
        wire pwl_en = cfg_act_mode == Q1_ACT_MODE_PWL_LUT;

        always_ff @(posedge clock) begin
            if (act_advance) begin
                index_q      <= pwl_index(ufp24_to_ufp32(affine_result));
                act_arg_q[0] <= affine_result;
                act_arg_q[1] <= act_arg_q[0];
                entry_q      <= pwl_lut_flat[index_q*32 +: 32];
                pwl_arg_q    <= (cfg_act_mode == Q1_ACT_MODE_RELU && act_arg_q[1][23])
                             ? 24'd0 : act_arg_q[1];
                pwl_k_q      <= ufp32_to_ufp24(fp16_to_ufp32(entry_q[15:0]));
                pwl_b_q[0]   <= entry_q[31:16];
                for (int s = 1; s <= MUL_STAGES; s++) pwl_b_q[s] <= pwl_b_q[s-1];
            end
        end

        q1_ufp24_mul_pipe u_pwl_mul (
            .clock(clock), .advance(act_advance), .bypass(!pwl_en),
            .a(pwl_arg_q), .b(pwl_k_q), .result(pwl_product)
        );
        q1_ufp24_add_pipe u_pwl_add (
            .clock(clock), .advance(act_advance), .bypass(!pwl_en),
            .a(pwl_product),
            .b(ufp32_to_ufp24(fp16_to_ufp32(pwl_b_q[MUL_STAGES]))),
            .result(act_result)
        );

        wire [(LANES*16)-1:0] act_aux = act_meta_q[ACT_STAGES-1].aux;
        logic [23:0] fuse_arg_q, fuse_aux_q;
        logic [23:0] fuse_mul_delay_q [0:ADD_STAGES-MUL_STAGES-1];
        logic [23:0] fused_q, result_q;
        logic [15:0] bf16_q;
        wire [23:0] fuse_add, fuse_mul;

        always_ff @(posedge clock) begin
            if (fuse_advance) begin
                fuse_arg_q <= act_result;
                fuse_aux_q <= ufp32_to_ufp24(bf16_to_ufp32(act_aux[l*16 +: 16]));
                fuse_mul_delay_q[0] <= fuse_mul;
                for (int s = 1; s < ADD_STAGES-MUL_STAGES; s++) begin
                    fuse_mul_delay_q[s] <= fuse_mul_delay_q[s-1];
                end
                fused_q  <= (cfg_fuse_mode == Q1_FUSE_MUL) ? fuse_mul_delay_q[ADD_STAGES-MUL_STAGES-1] : fuse_add;
                result_q <= fused_q;
                bf16_q   <= ufp32_to_bf16(ufp24_to_ufp32(fused_q));
            end
        end

        q1_ufp24_add_pipe u_fuse_add (
            .clock(clock), .advance(fuse_advance), .bypass(cfg_fuse_mode != Q1_FUSE_ADD),
            .a(fuse_arg_q), .b(fuse_aux_q), .result(fuse_add)
        );
        q1_ufp24_mul_pipe u_fuse_mul (
            .clock(clock), .advance(fuse_advance), .bypass(1'b0),
            .a(fuse_arg_q), .b(fuse_aux_q), .result(fuse_mul)
        );

        assign out_ufp32[l*32 +: 32] = ufp24_to_ufp32(result_q);
        assign out_bf16[l*16 +: 16]  = bf16_q;
    end

endmodule

`default_nettype wire
