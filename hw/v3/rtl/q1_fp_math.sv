`default_nettype none

/*
============================================================================
q1_fp_math (Q1-NPU v3 内部私有简化浮点算术函数包)
----------------------------------------------------------------------------
模块职责：
- 封装 Q1-NPU v3 核心内部私有的简化浮点格式 (uFP32 / uFP24) 与外部数据格式
  (BF16 / FP16) 之间的解包、打包与基础算术函数接口。
- 遵循外部无 FP32 边界契约：内部不设 NaN / Inf / 0*Inf 异常检测与传播电路，
  统一采用直接截断 (RTZ)、下溢冲零 (FTZ) 与上溢钳位至最大有限数策略。
- 提供的核心算术原语：
  - bf16_to_ufp32：低位补零并在指数全零时顺手将次正规数清零
  - fp16_to_ufp32：将权重缩放因子或 PWL 系数从 FP16 展开至 uFP32
  - ufp32_to_bf16：带最近偶数舍入并上溢钳位至最大有限 BF16
  - ufp32_add / ufp32_mul：无异常判别简化浮点加乘原语
  - dot16_scale_fp16_to_ufp32：15x11 无符号尾数乘与前导零规格化原语
============================================================================
*/
package q1_fp_math;

    localparam logic [31:0] UFP32_ZERO    = 32'h0000_0000;
    localparam logic [31:0] UFP32_ONE     = 32'h3F80_0000;
    localparam logic [30:0] UFP32_MAX_MAG = 31'h7F7F_FFFF;
    localparam logic [14:0] BF16_MAX_MAG  = 15'h7F7F;

    function automatic logic [31:0] bf16_to_ufp32(input logic [15:0] val);
        if (val[14:7] == 8'h00) begin
            return UFP32_ZERO;
        end else if (val[14:7] == 8'hFF) begin
            return {val[15], UFP32_MAX_MAG};
        end else begin
            return {val[15:0], 16'd0};
        end
    endfunction

    function automatic logic [31:0] fp16_to_ufp32(input logic [15:0] val);
        logic [7:0]  exponent;
        logic [22:0] fraction;
        int          leading;
        if (val[14:10] == 5'h1F) begin
            return {val[15], UFP32_MAX_MAG};
        end else if (val[14:10] != 5'h00) begin
            exponent = 8'(int'(val[14:10]) + 112);
            return {val[15], exponent, val[9:0], 13'd0};
        end else if (val[9:0] == 10'd0) begin
            return UFP32_ZERO;
        end else begin
            leading = 0;
            for (int i = 0; i < 10; i++) begin
                if (val[i]) leading = i;
            end
            exponent = 8'(leading + 103);
            fraction = 23'(val[9:0]) << (23 - leading);
            return {val[15], exponent, fraction};
        end
    endfunction

    function automatic logic [15:0] ufp32_to_bf16(input logic [31:0] val);
        logic [31:0] rounded;
        if (val[30:23] == 8'h00) begin
            return 16'h0000;
        end else if (val[30:23] == 8'hFF) begin
            return {val[31], BF16_MAX_MAG};
        end else begin
            rounded = {1'b0, val[30:0]} + 32'h0000_7FFF + {31'd0, val[16]};
            if (rounded[30:23] == 8'hFF) begin
                return {val[31], BF16_MAX_MAG};
            end else begin
                return {val[31], rounded[30:16]};
            end
        end
    endfunction

    function automatic logic [31:0] ufp32_mul(
        input logic [31:0] a,
        input logic [31:0] b
    );
        logic              sign_res;
        logic [47:0]       prod;
        logic signed [9:0] exp_sum;
        logic [22:0]       mant_res;
        if (a[30:23] == 8'h00 || b[30:23] == 8'h00) begin
            return UFP32_ZERO;
        end
        sign_res = a[31] ^ b[31];
        prod     = {24'd0, 1'b1, a[22:0]} * {24'd0, 1'b1, b[22:0]};
        exp_sum  = $signed({2'b00, a[30:23]}) + $signed({2'b00, b[30:23]})
                   - 10'sd127 + $signed({9'd0, prod[47]});
        if (exp_sum <= 10'sd0) begin
            return UFP32_ZERO;
        end else if (exp_sum >= 10'sd255) begin
            return {sign_res, UFP32_MAX_MAG};
        end else begin
            mant_res = prod[47] ? prod[46:24] : prod[45:23];
            return {sign_res, exp_sum[7:0], mant_res};
        end
    endfunction

    function automatic logic [31:0] ufp32_add(
        input logic [31:0] a,
        input logic [31:0] b
    );
        logic              a_ge_b;
        logic              sign_hi, sign_lo;
        logic [7:0]        exp_hi, exp_lo;
        logic [22:0]       mant_hi, mant_lo;
        logic [7:0]        exp_diff;
        logic [26:0]       sig_hi, sig_lo, sub_sig, norm_sig;
        logic [27:0]       sum_sig;
        logic signed [9:0] exp_res;
        int                msb_pos;
        int                lz;

        if (a[30:23] == 8'h00) begin
            return (b[30:23] == 8'h00) ? UFP32_ZERO : b;
        end
        if (b[30:23] == 8'h00) begin
            return a;
        end

        a_ge_b  = (a[30:0] >= b[30:0]);
        sign_hi = a_ge_b ? a[31]    : b[31];
        sign_lo = a_ge_b ? b[31]    : a[31];
        exp_hi  = a_ge_b ? a[30:23] : b[30:23];
        exp_lo  = a_ge_b ? b[30:23] : a[30:23];
        mant_hi = a_ge_b ? a[22:0]  : b[22:0];
        mant_lo = a_ge_b ? b[22:0]  : a[22:0];

        exp_diff = exp_hi - exp_lo;
        sig_hi   = {1'b1, mant_hi, 3'b000};
        sig_lo   = (exp_diff >= 8'd27) ? 27'd0 : ({1'b1, mant_lo, 3'b000} >> exp_diff);

        if (sign_hi == sign_lo) begin
            sum_sig = {1'b0, sig_hi} + {1'b0, sig_lo};
            if (sum_sig[27]) begin
                exp_res = $signed({2'b00, exp_hi}) + 10'sd1;
                if (exp_res >= 10'sd255) begin
                    return {sign_hi, UFP32_MAX_MAG};
                end
                return {sign_hi, exp_res[7:0], sum_sig[26:4]};
            end else begin
                return {sign_hi, exp_hi, sum_sig[25:3]};
            end
        end else begin
            sub_sig = sig_hi - sig_lo;
            if (sub_sig == 27'd0) begin
                return UFP32_ZERO;
            end
            msb_pos = 0;
            for (int i = 0; i < 27; i++) begin
                if (sub_sig[i]) msb_pos = i;
            end
            lz      = 26 - msb_pos;
            exp_res = $signed({2'b00, exp_hi}) - 10'(lz);
            if (exp_res <= 10'sd0) begin
                return UFP32_ZERO;
            end
            norm_sig = sub_sig << lz;
            return {sign_hi, exp_res[7:0], norm_sig[25:3]};
        end
    endfunction

    function automatic logic [31:0] dot16_scale_fp16_to_ufp32(
        input logic signed [15:0] dot_val,
        input logic [15:0]        w_scale_fp16
    );
        logic              sign_res;
        logic [15:0]       abs_dot;
        logic [10:0]       w_sig;
        logic signed [9:0] w_exp_unbiased;
        logic [25:0]       prod;
        logic [25:0]       norm;
        int                msb_pos;
        logic signed [9:0] exp_res;

        if (dot_val == 16'sd0 || w_scale_fp16[14:0] == 15'd0) begin
            return UFP32_ZERO;
        end
        sign_res = dot_val[15] ^ w_scale_fp16[15];
        if (w_scale_fp16[14:10] == 5'h1F) begin
            return {sign_res, UFP32_MAX_MAG};
        end

        abs_dot = dot_val[15] ? (~$unsigned(dot_val) + 16'd1) : $unsigned(dot_val);
        if (w_scale_fp16[14:10] != 5'h00) begin
            w_sig          = {1'b1, w_scale_fp16[9:0]};
            w_exp_unbiased = $signed({5'd0, w_scale_fp16[14:10]}) - 10'sd25;
        end else begin
            w_sig          = {1'b0, w_scale_fp16[9:0]};
            w_exp_unbiased = -10'sd24;
        end

        prod = {11'd0, abs_dot[14:0]} * {15'd0, w_sig};
        if (prod == 26'd0) begin
            return UFP32_ZERO;
        end

        msb_pos = 0;
        for (int i = 0; i < 26; i++) begin
            if (prod[i]) msb_pos = i;
        end

        exp_res = 10'sd127 + 10'(msb_pos) + w_exp_unbiased;
        if (exp_res <= 10'sd0) begin
            return UFP32_ZERO;
        end else if (exp_res >= 10'sd255) begin
            return {sign_res, UFP32_MAX_MAG};
        end

        if (msb_pos >= 23) begin
            norm = prod >> (msb_pos - 23);
        end else begin
            norm = prod << (23 - msb_pos);
        end
        return {sign_res, exp_res[7:0], norm[22:0]};
    endfunction

endpackage

`default_nettype wire
