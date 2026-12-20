`default_nettype none

/*
============================================================================
q1_core_dot (Q1-NPU v4 单个 PE：64 路三值点积树与单路并行组合缩放器)
----------------------------------------------------------------------------
模块职责与设计边界：
- 执行 64 路三值 {-1, 0, +1} × INT8（裸 INT8 和 Q8 激活均限 [-127,+127]）
  无乘法点积。每 8 路合并负权补偿，首级直接归约为单路 64 元素整数和。
- 多轮定点归约：
  - W_Q1 / W_TQ1 配 Act G128 时两拍整数相加（K128 单次缩放），配 Act G64 时
    单拍直出；
  - W_W2 / W_4B 按 radix3（×3 或 ×2）做霍纳递推（W_4B G32 由列译码端半路置零
    分两轮调用，PE 内零额外硬件）；
  - W_I8 先完成高半 3 轮、再完成低半 3 轮，最后按 (high << 4) + lo 合并为
    22-bit 有符号整数和（覆盖 I8 权重与激活的极端值 ±1,040,384）。
- 并行缩放与单拍输出：
  - a_scale 与 w_scale 在归约 step==0 即有效并保持稳定，本 PE 与点积树并行
    解包（按 scale_bf16 统一至内部浮点格式，叠加 exp_bias）并预乘单路组合缩放
    S_comb = w_scale × a_scale；
  - 从 step_valid && step.last 到 product_valid 固定为 4 拍；加上 q1_core_array
    的共享入口寄存级，阵列总延迟为 DOT_LATENCY=5 拍；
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
    input  wire bf16_t           a_scale,
    input  wire [15:0]           w_scale,
    input  wire                  scale_bf16,
    input  wire signed [3:0]     exp_bias,

    output wire                  product_valid,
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

    // 激活不含 -128，8 路与 64 路三值和的绝对值上限分别为 1016 和 8128。
    logic signed [10:0] groups [8];
    logic signed [13:0] sum64;
    for (genvar g = 0; g < 8; g++) begin : g_tree
        logic signed [7:0] term [8];
        logic signed [8:0] pair_sum [4];
        logic signed [9:0] quad [2];
        logic [3:0] correction;
        always_comb begin
            // -x = ~x + 1。每组只补一次负权路数，避免逐元素取负的进位链。
            correction = 0;
            for (int i = 0; i < 8; i++) begin
                correction += 4'(trits[g*8+i] == 2);
                case (trits[g*8+i])
                    1: term[i] = act[g*8+i];
                    2: term[i] = ~act[g*8+i];
                    default: term[i] = 0;
                endcase
            end
            for (int i = 0; i < 4; i++) pair_sum[i] = term[i*2] + term[i*2+1];
            for (int i = 0; i < 2; i++) quad[i] = pair_sum[i*2] + pair_sum[i*2+1];
        end
        assign groups[g] = quad[0] + quad[1] + $signed({7'b0,correction});
    end

    dot_step_t s2;
    logic r2, v2;
    scale_t scale2, scale3;
    // 码本 64 路最多 13 * 64 * 127 = 105,664。
    // I8 合并后最多 128 * 64 * 127 = 1,040,384。
    logic signed [17:0] high, partial, next_sum;
    logic signed [21:0] reduced, result_q;
    always_comb begin
        next_sum = 18'($signed(sum64));
        if (s2.step != 0 && !(s2.fmt == W_I8 && s2.step == 3)) begin
            if (s2.fmt == W_Q1 || s2.fmt == W_TQ1)
                next_sum += partial;
            else
                next_sum += (partial <<< 1) + (r2 ? partial : 18'sd0);
        end
        reduced = 22'($signed(next_sum));
        if (s2.fmt == W_I8) reduced += 22'($signed(high)) <<< 4;
    end

    logic mul_v, norm_v, valid_q;
    logic [39:0] magnitude;
    logic sign_q;
    logic signed [10:0] exp_q;
    ufp24_t product_q;
    wire [21:0] abs_sum = result_q[21] ? -result_q : result_q;
    function automatic ufp24_t normalize(input logic [39:0] mag);
        logic [5:0] lead;
        logic [39:0] norm;
        lead = 0;
        for (int i = 0; i < 40; i++) if (mag[i]) lead = 6'(i);
        norm = mag << (39 - lead);
        return mag == 0 ? 0 : fp_pack(sign_q, exp_q + $signed({5'b0,lead}), norm[38:24]);
    endfunction

    always_ff @(posedge clock) begin
        s2 <= step;
        r2 <= radix3;
        if (step_valid && step.step == 0) scale2 <= combine(a_scale, w_scale);
        if (step_valid) sum64 <= ((14'(groups[0]) + 14'(groups[1])) + (14'(groups[2]) + 14'(groups[3]))) +
                                 ((14'(groups[4]) + 14'(groups[5])) + (14'(groups[6]) + 14'(groups[7])));
        if (v2) begin
            partial <= next_sum;
            if (s2.step == 2) high <= next_sum;
            if (s2.last) begin
                result_q <= reduced;
                scale3 <= scale2;
            end
        end
        if (mul_v) begin
            magnitude <= abs_sum[20:0] * scale3.mant;
            sign_q <= result_q[21] ^ scale3.sign;
            exp_q <= scale3.exp;
        end
        product_q <= normalize(magnitude);
        if (reset || abort) begin
            v2 <= 0;
            mul_v <= 0;
            norm_v <= 0;
            valid_q <= 0;
        end else begin
            v2 <= step_valid;
            mul_v <= v2 && s2.last;
            norm_v <= mul_v;
            valid_q <= norm_v;
        end
    end
    assign product_valid = valid_q && !abort;
    assign product = product_q;
endmodule

`default_nettype wire
