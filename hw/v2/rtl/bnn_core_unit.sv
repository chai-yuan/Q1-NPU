`default_nettype none

/*
============================================================================
bnn_core_unit (II = 2 全流水二值点积 + 权重缩放 + 可选激活反量化单元)
----------------------------------------------------------------------------
关键架构与时序优化：
1. 移除冗余 1024-bit data_reg（省去全核 ~1/3 DFF），改由上层 bnn_core_array
   按拍广播 512-bit (64 × INT8) 切片 idata_slice。
2. 切断 32-bit 点积树与累加进位链：
   - 单拍复用同一棵 15-bit 有符号平衡加法树 + 7-bit popcount 小树：
     第 0 拍算低 64 路锁存 dot_lo_s1，第 1 拍算高 64 路并做 16-bit 求和锁存 dot_s2。
3. 全前馈高频浮点后处理（目标 >200 MHz SS）：
   - S2->S3：紧凑 16-bit int16_to_fp32(dot_s2) 与 fp16_to_fp32(w_scale)；
   - S3->S4->S5：两级流水 FP32 乘法（S3 并行求两路 24×12 部分积，S4 归约规格化）算 w_scale；
   - S5->S6->S7：两级流水 FP32 乘法算 row_scale（!dequant 时精确旁路），末端配 2 深度弹性缓冲。
============================================================================
*/
module bnn_core_unit #(
    parameter int unsigned WEIGHT_WIDTH  = 144,
    parameter int unsigned IDMA_INT8_NUM = 128,
    parameter int unsigned DOT_LANES     = 64
) (
    input  wire                        clock,
    input  wire                        reset,

    input  wire [(DOT_LANES*8)-1:0]    idata_slice,
    input  wire [31:0]                 idata_scale,
    input  wire                        idata_dequant_en,
    input  wire [WEIGHT_WIDTH-1:0]     w_data,
    input  wire                        idata_valid,
    output wire                        idata_ready,

    output wire [31:0]                 odata_data,
    output wire                        odata_valid,
    input  wire                        odata_ready
);
    import bnn_fp_math::*;

    // 保留与仿真探针兼容的状态枚举编码
    typedef enum logic [2:0] {
        IDLE,
        DOT,
        FP_CONV,
        WEIGHT_SCALE,
        ROW_SCALE,
        OUTPUT_DATA
    } state_t;

    // ------------------------------------------------------------------------
    // 两级流水 FP32 FTZ 乘法拆分函数（S1: 24x12 双路并行部分积；S2: 37b 归约 + 规格化）
    // 逐比特与 bnn_fp_math::fp32_mul_ftz 完全一致
    // ------------------------------------------------------------------------
    typedef struct packed {
        logic        sign;
        logic        is_nan;
        logic        is_inf;
        logic        is_zero;
        logic [9:0]  exp_sum;
        logic [35:0] prod_lo;
        logic [35:0] prod_hi;
    } mul_s1_t;

    function automatic mul_s1_t fp32_mul_stage1(input logic [31:0] a, input logic [31:0] b);
        mul_s1_t r;
        logic a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;
        logic [23:0] sig_a, sig_b;
        a_nan  = (a[30:23] == 8'hff) && (a[22:0] != 23'd0);
        b_nan  = (b[30:23] == 8'hff) && (b[22:0] != 23'd0);
        a_inf  = (a[30:23] == 8'hff) && (a[22:0] == 23'd0);
        b_inf  = (b[30:23] == 8'hff) && (b[22:0] == 23'd0);
        a_zero = (a[30:23] == 8'h00);
        b_zero = (b[30:23] == 8'h00);

        r.sign    = a[31] ^ b[31];
        r.is_nan  = a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero);
        r.is_inf  = !r.is_nan && (a_inf || b_inf);
        r.is_zero = !r.is_nan && !r.is_inf && (a_zero || b_zero);
        r.exp_sum = {2'b00, a[30:23]} + {2'b00, b[30:23]};
        sig_a     = {1'b1, a[22:0]};
        sig_b     = {1'b1, b[22:0]};
        r.prod_lo = sig_a * sig_b[11:0];
        r.prod_hi = sig_a * sig_b[23:12];
        return r;
    endfunction

    function automatic logic [31:0] fp32_mul_stage2(input mul_s1_t s);
        logic [47:0] product;
        logic [22:0] fraction;
        int          exponent;
        if (s.is_nan)  return CANONICAL_NAN;
        if (s.is_inf)  return {s.sign, 8'hff, 23'd0};
        if (s.is_zero) return {s.sign, 31'd0};

        product  = {12'd0, s.prod_lo} + {s.prod_hi, 12'd0};
        if (&product[22:0]) begin end
        exponent = int'(s.exp_sum) - 127 + (product[47] ? 1 : 0);
        fraction = product[47] ? product[46:24] : product[45:23];

        if (exponent >= 255) return {s.sign, 8'hff, 23'd0};
        if (exponent <= 0)   return {s.sign, 31'd0};
        return {s.sign, 8'(exponent), fraction};
    endfunction

    // ------------------------------------------------------------------------
    // 流水线寄存器与背压控制
    // ------------------------------------------------------------------------
    // S1: 高 64 位权重与元数据锁存（驱动第 2 拍高 64 路计算）
    logic               s1_valid;
    logic [63:0]        s1_w_hi;
    logic [15:0]        s1_w_scale;
    logic [31:0]        s1_row_scale;
    logic               s1_dequant;

    // S1a: 64 路加法树中点切拍（8 路 11-bit 部分和 + 8 路 4-bit popcount），彻底切断 8.7ns 关键路径
    logic               s1a_valid;
    logic               s1a_is_hi;
    logic signed [10:0] s1a_t3 [0:7];
    logic [3:0]         s1a_p3 [0:7];
    logic [15:0]        s1a_w_scale;
    logic [31:0]        s1a_row_scale;
    logic               s1a_dequant;
    logic signed [15:0] dot_lo_hold;

    // S2: 完整 128 路 16-bit 点积
    logic               s2_valid;
    logic signed [15:0] s2_dot;
    logic [15:0]        s2_w_scale;
    logic [31:0]        s2_row_scale;
    logic               s2_dequant;

    // S3: 转 FP32
    logic               s3_valid;
    logic [31:0]        s3_dot_fp;
    logic [31:0]        s3_wscale_fp;
    logic [31:0]        s3_row_scale;
    logic               s3_dequant;

    // S4: 权重 scale 乘法 S1
    logic               s4_valid;
    mul_s1_t            s4_mul1;
    logic [31:0]        s4_row_scale;
    logic               s4_dequant;

    // S5: 权重 scale 乘法 S2 输出
    logic               s5_valid;
    logic [31:0]        s5_wscaled;
    logic [31:0]        s5_row_scale;
    logic               s5_dequant;

    // S6: 行激活 scale 乘法 S1（含直通旁路保存）
    logic               s6_valid;
    mul_s1_t            s6_mul2;
    logic [31:0]        s6_bypass;
    logic               s6_dequant;

    // 末端 2 深度弹性输出 FIFO（消除 odata_ready 对内部流水的组合耦合）
    logic [31:0]        out_fifo [0:1];
    logic               out_wptr;
    logic               out_rptr;
    logic [1:0]         out_cnt;

    wire out_pop    = odata_valid && odata_ready;
    wire pipe_stall = (out_cnt == 2'd2) && !out_pop;
    wire step0_fire = idata_valid && !pipe_stall && !s1_valid;

    assign idata_ready = !reset && !pipe_stall;
    assign odata_valid = !reset && (out_cnt != 2'd0);
    assign odata_data  = reset ? 32'd0 : out_fifo[out_rptr];

    // ------------------------------------------------------------------------
    // 64 路平衡 15-bit 有符号点积树拆为两级（Stage A: L1..L3；Stage B: L4..L6 + 累加）
    // ------------------------------------------------------------------------
    wire [63:0] active_w_bits = s1_valid ? s1_w_hi : w_data[16 +: 64];

    logic signed [8:0]  t_l1 [0:31];
    logic signed [9:0]  t_l2 [0:15];
    logic signed [10:0] t_l3 [0:7];
    logic signed [11:0] t_l4 [0:3];
    logic signed [12:0] t_l5 [0:1];
    logic signed [14:0] xor_sum_64;

    logic [1:0]         p_l1 [0:31];
    logic [2:0]         p_l2 [0:15];
    logic [3:0]         p_l3 [0:7];
    logic [4:0]         p_l4 [0:3];
    logic [5:0]         p_l5 [0:1];
    logic [6:0]         inv_pop_64;
    logic signed [15:0] half_dot_sum;

    always_comb begin
        // Stage A: XOR + 前 3 级窄位宽归约 (8b -> 11b)
        for (int i = 0; i < 32; i++) begin
            logic              inv0, inv1;
            logic signed [7:0] x0, x1;
            inv0    = ~active_w_bits[2*i];
            inv1    = ~active_w_bits[2*i + 1];
            x0      = signed'(idata_slice[(2*i)*8 +: 8]     ^ {8{inv0}});
            x1      = signed'(idata_slice[(2*i + 1)*8 +: 8] ^ {8{inv1}});
            t_l1[i] = 9'(x0) + 9'(x1);
            p_l1[i] = {1'b0, inv0} + {1'b0, inv1};
        end
        for (int i = 0; i < 16; i++) begin
            t_l2[i] = 10'(t_l1[2*i]) + 10'(t_l1[2*i + 1]);
            p_l2[i] = {1'b0, p_l1[2*i]} + {1'b0, p_l1[2*i + 1]};
        end
        for (int i = 0; i < 8; i++) begin
            t_l3[i] = 11'(t_l2[2*i]) + 11'(t_l2[2*i + 1]);
            p_l3[i] = {1'b0, p_l2[2*i]} + {1'b0, p_l2[2*i + 1]};
        end

        // Stage B: 从纯触发器 s1a_t3 / s1a_p3 完成后 3 级归约与 popcount 合并
        for (int i = 0; i < 4; i++) begin
            t_l4[i] = 12'(s1a_t3[2*i]) + 12'(s1a_t3[2*i + 1]);
            p_l4[i] = {1'b0, s1a_p3[2*i]} + {1'b0, s1a_p3[2*i + 1]};
        end
        for (int i = 0; i < 2; i++) begin
            t_l5[i] = 13'(t_l4[2*i]) + 13'(t_l4[2*i + 1]);
            p_l5[i] = {1'b0, p_l4[2*i]} + {1'b0, p_l4[2*i + 1]};
        end
        xor_sum_64   = 15'(t_l5[0]) + 15'(t_l5[1]);
        inv_pop_64   = {1'b0, p_l5[0]} + {1'b0, p_l5[1]};
        half_dot_sum = 16'(xor_sum_64) + 16'(signed'({1'b0, inv_pop_64}));
    end

    wire [31:0] s5_mul1_comb = fp32_mul_stage2(s4_mul1);
    wire [31:0] s7_mul2_comb = fp32_mul_stage2(s6_mul2);
    wire [31:0] s7_final_out = s6_dequant ? s7_mul2_comb : s6_bypass;
    wire        out_push     = !pipe_stall && s6_valid;

    always_ff @(posedge clock) begin
        if (reset) begin
            s1_valid      <= 1'b0;
            s1_w_hi       <= '0;
            s1_w_scale    <= '0;
            s1_row_scale  <= '0;
            s1_dequant    <= 1'b0;

            s1a_valid     <= 1'b0;
            s1a_is_hi     <= 1'b0;
            for (int i = 0; i < 8; i++) begin
                s1a_t3[i] <= '0;
                s1a_p3[i] <= '0;
            end
            s1a_w_scale   <= '0;
            s1a_row_scale <= '0;
            s1a_dequant   <= 1'b0;
            dot_lo_hold   <= '0;

            s2_valid      <= 1'b0;
            s2_dot       <= '0;
            s2_w_scale   <= '0;
            s2_row_scale <= '0;
            s2_dequant   <= 1'b0;

            s3_valid     <= 1'b0;
            s3_dot_fp    <= '0;
            s3_wscale_fp <= '0;
            s3_row_scale <= '0;
            s3_dequant   <= 1'b0;

            s4_valid     <= 1'b0;
            s4_mul1      <= '0;
            s4_row_scale <= '0;
            s4_dequant   <= 1'b0;

            s5_valid     <= 1'b0;
            s5_wscaled   <= '0;
            s5_row_scale <= '0;
            s5_dequant   <= 1'b0;

            s6_valid     <= 1'b0;
            s6_mul2      <= '0;
            s6_bypass    <= '0;
            s6_dequant   <= 1'b0;

            out_wptr     <= 1'b0;
            out_rptr     <= 1'b0;
            out_cnt      <= 2'd0;
            out_fifo[0]  <= 32'd0;
            out_fifo[1]  <= 32'd0;
        end else begin
            if (!pipe_stall) begin
                // Stage A: 低 64 路 (step0_fire) / 高 64 路 (s1_valid) -> s1a
                if (step0_fire) begin
                    s1_valid     <= 1'b1;
                    s1_w_hi      <= w_data[80 +: 64];
                    s1_w_scale   <= w_data[15:0];
                    s1_row_scale <= idata_scale;
                    s1_dequant   <= idata_dequant_en;

                    s1a_valid    <= 1'b1;
                    s1a_is_hi    <= 1'b0;
                    for (int i = 0; i < 8; i++) begin
                        s1a_t3[i] <= t_l3[i];
                        s1a_p3[i] <= p_l3[i];
                    end
                end else if (s1_valid) begin
                    s1_valid      <= 1'b0;

                    s1a_valid     <= 1'b1;
                    s1a_is_hi     <= 1'b1;
                    for (int i = 0; i < 8; i++) begin
                        s1a_t3[i] <= t_l3[i];
                        s1a_p3[i] <= p_l3[i];
                    end
                    s1a_w_scale   <= s1_w_scale;
                    s1a_row_scale <= s1_row_scale;
                    s1a_dequant   <= s1_dequant;
                end else begin
                    s1a_valid <= 1'b0;
                end

                // Stage B: s1a -> dot_lo_hold (低半拍) / s2_dot (高半拍)
                if (s1a_valid && !s1a_is_hi) begin
                    dot_lo_hold <= half_dot_sum;
                end
                s2_valid <= s1a_valid && s1a_is_hi;
                if (s1a_valid && s1a_is_hi) begin
                    s2_dot       <= dot_lo_hold + half_dot_sum;
                    s2_w_scale   <= s1a_w_scale;
                    s2_row_scale <= s1a_row_scale;
                    s2_dequant   <= s1a_dequant;
                end

                // S2 -> S3
                s3_valid <= s2_valid;
                if (s2_valid) begin
                    s3_dot_fp    <= int16_to_fp32(s2_dot);
                    s3_wscale_fp <= fp16_to_fp32(s2_w_scale);
                    s3_row_scale <= s2_row_scale;
                    s3_dequant   <= s2_dequant;
                end

                // S3 -> S4
                s4_valid <= s3_valid;
                if (s3_valid) begin
                    s4_mul1      <= fp32_mul_stage1(s3_dot_fp, s3_wscale_fp);
                    s4_row_scale <= s3_row_scale;
                    s4_dequant   <= s3_dequant;
                end

                // S4 -> S5
                s5_valid <= s4_valid;
                if (s4_valid) begin
                    s5_wscaled   <= s5_mul1_comb;
                    s5_row_scale <= s4_row_scale;
                    s5_dequant   <= s4_dequant;
                end

                // S5 -> S6
                s6_valid <= s5_valid;
                if (s5_valid) begin
                    s6_mul2    <= fp32_mul_stage1(s5_wscaled, s5_row_scale);
                    s6_bypass  <= s5_wscaled;
                    s6_dequant <= s5_dequant;
                end
            end

            // S6 -> Output FIFO
            if (out_push) begin
                out_fifo[out_wptr] <= s7_final_out;
                out_wptr           <= ~out_wptr;
            end
            if (out_pop) begin
                out_rptr <= ~out_rptr;
            end
            case ({out_push, out_pop})
                2'b10:   out_cnt <= out_cnt + 2'd1;
                2'b01:   out_cnt <= out_cnt - 2'd1;
                default: ;
            endcase
        end
    end

    // 合成观测状态（供 remote_sim / simple_test 探针准确统计点积活跃率）
    state_t state /* verilator public_flat_rd */;
    always_comb begin
        if (reset)
            state = IDLE;
        else if (step0_fire || s1_valid)
            state = DOT;
        else if (s2_valid)
            state = FP_CONV;
        else if (s3_valid || s4_valid)
            state = WEIGHT_SCALE;
        else if (s5_valid || s6_valid)
            state = ROW_SCALE;
        else if (out_cnt != 2'd0)
            state = OUTPUT_DATA;
        else
            state = IDLE;
    end
    wire _unused_state = &{1'b0, state};

`ifndef SYNTHESIS
    initial begin
        assert (IDMA_INT8_NUM == 128 && DOT_LANES == 64 && WEIGHT_WIDTH == 144)
            else $fatal(1, "bnn_core_unit expects IDMA_INT8_NUM=128, DOT_LANES=64, WEIGHT_WIDTH=144");
    end
`endif
endmodule

`default_nettype wire
