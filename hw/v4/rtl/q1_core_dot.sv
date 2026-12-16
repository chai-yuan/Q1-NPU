`default_nettype none

/*
============================================================================
q1_core_dot (Q1-NPU v4 单个 PE：64 路三值点积树与并行组合缩放器)
----------------------------------------------------------------------------
模块职责与设计边界：
- 执行 64 路三值 {-1, 0, +1} × INT8（激活范围 [-127, +127]）无乘法点积，内部
  引出低/高各 32 路独立子树和，禁止在整数域合并不同 scale 的分组。
- 多轮定点归约：
  - W_Q1 / W_TQ1 配 G128（split32=0）时两拍整数相加；配 G32（split32=1）时单拍
    直送两路子树和；
  - W_W2 / W_Q4 / W_FP4 按 radix3（×3 或 ×2）做霍纳递推；
  - W_I8 先完成高半 3 轮（单组 16b 有符号）、再完成低半 3 轮，最后按
    (acc_hi << 4) + acc_lo 合并为 20-bit 有符号整数和（最大幅值 520,192）。
- 并行缩放与输出：
  - a_scale 与 w_scale 在归约 step==0 即有效并保持稳定，本 PE 与点积树并行
    解包（按 scale_bf16 统一至内部浮点格式，叠加 exp_bias）并预乘组合缩放
    S_comb = w_scale × a_scale；
  - 出口共享单套最终缩放与规格化单元：split32==1 时按低、高顺序连续两拍输出
    uFP24（由上游预约保证两拍间隔不撞车），否则输出一拍，product_last 结束；
- 流水控制：四行四列严格锁步，数据通路只清有效位，abort 丢弃未输出结果。
============================================================================
*/
module q1_core_dot import q1_pkg::*; (
    input  wire                  clock,
    input  wire                  reset,
    input  wire                  abort,
    input  wire                  step_valid,
    input  wire dot_step_t       step,
    input  wire                  radix3,
    input  wire act_slice_t      act,
    input  wire trits_t          trits,
    input  wire bf16_t [1:0]     a_scale,
    input  wire [1:0][15:0]      w_scale,
    input  wire                  scale_bf16,
    input  wire signed [3:0]     exp_bias,

    output wire                  product_valid,
    output wire                  product_last,
    output wire ufp24_t          product
);
    typedef struct packed {
        logic sign;
        logic signed [10:0] exp;
        logic [18:0] mant;
    } scale_t;
    function automatic scale_t combine(input bf16_t a, input logic [15:0] w);
        logic [10:0] wm;
        logic signed [10:0] we;
        scale_t s;
        wm = scale_bf16 ? {1'b1,w[6:0],3'b0} : {1'b1,w[9:0]};
        we = scale_bf16 ? 11'(w[14:7]) : 11'(w[14:10])+11'd112;
        if (!scale_bf16 && w[14:10] == 0) begin
            // FP16 次正规数也在 uFP24 的正规范围内。
            wm = {1'b0,w[9:0]};
            we = 113;
        end
        s.sign = a[15]^w[15];
        s.exp = $signed({3'b0,a[14:7]}) + we - 11'sd144 + 11'($signed(exp_bias));
        s.mant = a[14:7] == 0 || we == 0 ? 0 : {1'b1,a[6:0]} * wm;
        return s;
    endfunction

    logic signed [10:0] groups [8];
    logic signed [12:0] halves [2];
    for (genvar g = 0; g < 8; g++) begin : g_tree
        logic signed [7:0] term [8];
        logic signed [8:0] pair_sum [4];
        logic signed [9:0] quad [2];
        always_comb begin
            for (int i = 0; i < 8; i++) begin
                case (trits[g*8+i])
                    1: term[i] = $signed(act[g*8+i]);
                    2: term[i] = -$signed(act[g*8+i]);
                    default: term[i] = 0;
                endcase
            end
            for (int i = 0; i < 4; i++) pair_sum[i] = term[i*2] + term[i*2+1];
            for (int i = 0; i < 2; i++) quad[i] = pair_sum[i*2] + pair_sum[i*2+1];
        end
        always_ff @(posedge clock) if (step_valid) groups[g] <= quad[0] + quad[1];
    end
    dot_step_t s1, s2;
    logic r1, r2, v1, v2;
    scale_t [1:0] scale1, scale2, scale3;
    // 码本最多 13 * 32 * 127，需 17 位。I8 的单半最多 8 * 32 * 127。
    logic signed [15:0] high [2];
    logic signed [16:0] partial [2], next_sum [2];
    logic signed [19:0] result_q [2], reduced [2];
    for (genvar h = 0; h < 2; h++) begin : g_half
        always_comb begin
            next_sum[h] = 17'($signed(halves[h]));
            if (s2.step != 0 && !(s2.fmt == W_I8 && s2.step == 3)) begin
                if (s2.fmt == W_Q1 || s2.fmt == W_TQ1)
                    next_sum[h] += partial[h];
                else
                    next_sum[h] += (partial[h] <<< 1) + (r2 ? partial[h] : 17'sd0);
            end
            reduced[h] = 20'($signed(next_sum[h]));
            if (s2.fmt == W_I8) reduced[h] += 20'($signed(high[h])) <<< 4;
        end
        always_ff @(posedge clock) begin
            if (step_valid && step.step == 0) scale1[h] <= combine(a_scale[h],w_scale[h]);
            if (v1) halves[h] <= (13'(groups[4*h])+13'(groups[4*h+1])) +
                                 (13'(groups[4*h+2])+13'(groups[4*h+3]));
            if (v2) begin
                partial[h] <= next_sum[h];
                if (s2.step == 2) high[h] <= next_sum[h][15:0];
            end
        end
    end
    logic first, split_q, second, scaling, last_mul, valid_q, last_q;
    logic [38:0] magnitude;
    logic sign_q;
    logic signed [10:0] exp_q;
    ufp24_t product_q;
    wire [19:0] integer_sum = second ? result_q[1] : result_q[0];
    wire [19:0] abs_sum = integer_sum[19] ? -integer_sum : integer_sum;
    wire scale_t factor = scale3[second];
    function automatic ufp24_t normalize(input logic [38:0] mag);
        logic [5:0] lead;
        logic [38:0] norm;
        lead = 0;
        for (int i = 0; i < 39; i++) if (mag[i]) lead = 6'(i);
        norm = mag << (38-lead);
        return mag == 0 ? 0 : fp_pack(sign_q, exp_q + $signed({5'b0,lead}),norm[37:23]);
    endfunction
    always_ff @(posedge clock) begin
        s1 <= step;
        s2 <= s1;
        r1 <= radix3;
        r2 <= r1;
        scale2 <= scale1;
        if (v2 && s2.last) begin
            result_q[0] <= s2.split32 ? reduced[0] : reduced[0]+reduced[1];
            result_q[1] <= reduced[1];
            split_q <= s2.split32;
            scale3 <= scale2;
        end
        if (first || second) begin
            magnitude <= abs_sum * factor.mant;
            sign_q <= integer_sum[19]^factor.sign;
            exp_q <= factor.exp;
            last_mul <= second || !split_q;
        end
        product_q <= normalize(magnitude);
        last_q <= last_mul;
        if (reset || abort) begin
            v1 <= 0;
            v2 <= 0;
            first <= 0;
            second <= 0;
            scaling <= 0;
            valid_q <= 0;
        end else begin
            v1 <= step_valid;
            v2 <= v1;
            first <= v2 && s2.last;
            second <= first && split_q;
            scaling <= first || second;
            valid_q <= scaling;
        end
    end
    assign product_valid = valid_q && !abort;
    assign product_last = product_valid && last_q;
    assign product = product_q;
endmodule

`default_nettype wire
