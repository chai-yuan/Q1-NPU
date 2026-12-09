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
        logic [14:0] rounded;
        logic        round_up;
        if (val[30:23] == 8'h00) begin
            return 16'h0000;
        end else if (val[30:23] == 8'hFF) begin
            return {val[31], BF16_MAX_MAG};
        end else begin
            round_up = val[15] && ((|val[14:0]) || val[16]);
            rounded  = val[30:16] + {14'd0, round_up};
            if (rounded[14:7] == 8'hFF) begin
                return {val[31], BF16_MAX_MAG};
            end else begin
                return {val[31], rounded};
            end
        end
    endfunction

    typedef struct packed {
        logic [35:0] hi;
        logic [35:0] lo;
        logic signed [9:0] exponent;
        logic sign;
        logic is_zero;
    } ufp32_mul_parts_t;

    typedef struct packed {
        logic [24:0] significand;
        logic signed [9:0] exponent;
        logic sign;
        logic is_zero;
    } ufp32_mul_product_t;

    function automatic ufp32_mul_parts_t ufp32_mul_parts(
        input logic [31:0] a,
        input logic [31:0] b
    );
        ufp32_mul_parts_t parts;
        logic [23:0] a_sig;
        a_sig          = {1'b1, a[22:0]};
        parts.hi       = a_sig * {1'b1, b[22:12]};
        parts.lo       = a_sig * b[11:0];
        parts.exponent = $signed({2'b00, a[30:23]}) + $signed({2'b00, b[30:23]}) - 10'sd127;
        parts.sign     = a[31] ^ b[31];
        parts.is_zero  = (a[30:23] == 8'd0) || (b[30:23] == 8'd0);
        return parts;
    endfunction

    function automatic ufp32_mul_product_t ufp32_mul_combine(input ufp32_mul_parts_t parts);
        ufp32_mul_product_t product;
        logic [35:0] upper_product;
        upper_product       = parts.hi + {12'd0, parts.lo[35:12]};
        product.significand = upper_product[35:11];
        product.exponent    = parts.exponent;
        product.sign        = parts.sign;
        product.is_zero     = parts.is_zero;
        return product;
    endfunction

    function automatic logic [31:0] ufp32_mul_finish(input ufp32_mul_product_t product);
        logic signed [9:0] exp_sum;
        logic [22:0] mant_res;
        exp_sum = $signed(product.exponent) + $signed({9'd0, product.significand[24]});
        if (product.is_zero || exp_sum <= 10'sd0) begin
            return UFP32_ZERO;
        end else if (exp_sum >= 10'sd255) begin
            return {product.sign, UFP32_MAX_MAG};
        end else begin
            mant_res = product.significand[24] ? product.significand[23:1] : product.significand[22:0];
            return {product.sign, exp_sum[7:0], mant_res};
        end
    endfunction

    function automatic logic [31:0] ufp32_mul(input logic [31:0] a, input logic [31:0] b);
        return ufp32_mul_finish(ufp32_mul_combine(ufp32_mul_parts(a, b)));
    endfunction

    typedef struct packed {
        logic [7:0] exponent;
        logic sign;
        logic subtract;
        logic passthrough;
    } ufp32_add_control_t;

    typedef struct packed {
        ufp32_add_control_t control;
        logic [26:0] hi;
        logic [26:0] lo;
        logic [7:0]  distance;
    } ufp32_add_prepare_t;

    typedef struct packed {
        ufp32_add_control_t control;
        logic [26:0] hi;
        logic [26:0] lo;
    } ufp32_add_align_t;

    typedef struct packed {
        ufp32_add_control_t control;
        logic [27:0] magnitude;
    } ufp32_add_sum_t;

    typedef struct packed {
        ufp32_add_sum_t sum;
        logic [4:0] leading_zeros;
    } ufp32_add_normal_t;

    function automatic ufp32_add_prepare_t ufp32_add_prepare(
        input logic [31:0] a,
        input logic [31:0] b,
        input logic        bypass
    );
        ufp32_add_prepare_t prepared;
        logic [31:0] hi, lo;
        logic a_ge_b;

        a_ge_b  = (a[30:0] >= b[30:0]);
        hi = a_ge_b ? a : b;
        lo = a_ge_b ? b : a;
        if (bypass) begin
            hi = a;
        end else if ((a[30:23] == 8'd0) && (b[30:23] == 8'd0)) begin
            hi = UFP32_ZERO;
        end
        prepared.control.exponent    = hi[30:23];
        prepared.control.sign        = hi[31];
        prepared.control.subtract    = a[31] ^ b[31];
        prepared.control.passthrough = bypass || (a[30:23] == 8'd0) || (b[30:23] == 8'd0);
        prepared.hi       = {1'b1, hi[22:0], 3'b000};
        prepared.lo       = {1'b1, lo[22:0], 3'b000};
        prepared.distance = a_ge_b ? a[30:23] - b[30:23] : b[30:23] - a[30:23];
        return prepared;
    endfunction

    function automatic ufp32_add_align_t ufp32_add_align(input ufp32_add_prepare_t prepared);
        ufp32_add_align_t aligned;
        aligned.control = prepared.control;
        aligned.hi      = prepared.hi;
        aligned.lo      = (prepared.distance >= 8'd27) ? 27'd0 : (prepared.lo >> prepared.distance[4:0]);
        return aligned;
    endfunction

    function automatic ufp32_add_sum_t ufp32_add_sum(input ufp32_add_align_t aligned);
        ufp32_add_sum_t sum;
        sum.control = aligned.control;
        if (aligned.control.passthrough) begin
            sum.magnitude = {1'b0, aligned.hi};
        end else if (aligned.control.subtract) begin
            sum.magnitude = {1'b0, aligned.hi} - {1'b0, aligned.lo};
        end else begin
            sum.magnitude = {1'b0, aligned.hi} + {1'b0, aligned.lo};
        end
        return sum;
    endfunction

    // Select the highest nonzero nibble, then count the leading zeros in it.
    function automatic logic [4:0] leading_zeros32(input logic [31:0] value);
        logic [15:0] half;
        logic [7:0] byte_val;
        logic [3:0] nibble;
        logic [4:0] count;
        count[4] = !(|value[31:16]);
        half     = count[4] ? value[15:0] : value[31:16];
        count[3] = !(|half[15:8]);
        byte_val = count[3] ? half[7:0] : half[15:8];
        count[2] = !(|byte_val[7:4]);
        nibble   = count[2] ? byte_val[3:0] : byte_val[7:4];
        count[1] = !(|nibble[3:2]);
        count[0] = count[1] ? !nibble[1] : !nibble[3];
        return count;
    endfunction

    function automatic ufp32_add_normal_t ufp32_add_normal(input ufp32_add_sum_t sum);
        ufp32_add_normal_t normal;
        normal.sum           = sum;
        normal.leading_zeros = leading_zeros32({sum.magnitude[26:0], 5'd0});
        return normal;
    endfunction

    function automatic logic [31:0] ufp32_add_finish(input ufp32_add_normal_t normal);
        logic [7:0] exp_hi;
        logic [8:0] exp_sub;
        logic [26:0] norm_sig;
        logic [27:0] magnitude;
        logic sign_hi;
        exp_hi    = normal.sum.control.exponent;
        sign_hi   = normal.sum.control.sign;
        magnitude = normal.sum.magnitude;

        if (normal.sum.control.passthrough) begin
            return {sign_hi, exp_hi, magnitude[25:3]};
        end else if (normal.sum.control.subtract) begin
            exp_sub  = {1'b0, exp_hi} - {4'd0, normal.leading_zeros};
            norm_sig = magnitude[26:0] << normal.leading_zeros;
            return (magnitude == 28'd0 || exp_sub[8] || exp_sub[7:0] == 8'd0)
                 ? UFP32_ZERO : {sign_hi, exp_sub[7:0], norm_sig[25:3]};
        end else if (magnitude[27]) begin
            return (exp_hi >= 8'd254) ? {sign_hi, UFP32_MAX_MAG}
                                    : {sign_hi, exp_hi + 8'd1, magnitude[26:4]};
        end else begin
            return {sign_hi, exp_hi, magnitude[25:3]};
        end
    endfunction

    function automatic logic [31:0] ufp32_add(input logic [31:0] a, input logic [31:0] b);
        return ufp32_add_finish(ufp32_add_normal(ufp32_add_sum(ufp32_add_align(ufp32_add_prepare(a, b, 1'b0)))));
    endfunction

    // Epilogue-only uFP24: 1 sign, 8 exponent, and 15 fraction bits.
    typedef struct packed {
        logic [7:0] exponent;
        logic sign;
        logic subtract;
        logic passthrough;
    } ufp24_add_control_t;

    typedef struct packed {
        ufp24_add_control_t control;
        logic [18:0] hi;
        logic [18:0] lo;
        logic [7:0] distance;
    } ufp24_add_prepare_t;

    typedef struct packed {
        ufp24_add_control_t control;
        logic [18:0] hi;
        logic [18:0] lo;
    } ufp24_add_align_t;

    typedef struct packed {
        ufp24_add_control_t control;
        logic [19:0] magnitude;
    } ufp24_add_sum_t;

    typedef struct packed {
        ufp24_add_sum_t sum;
        logic [4:0] leading_zeros;
    } ufp24_add_normal_t;

    function automatic logic [23:0] ufp32_to_ufp24(input logic [31:0] value);
        return {value[31:23], value[22:8]};
    endfunction

    function automatic logic [31:0] ufp24_to_ufp32(input logic [23:0] value);
        return {value[23:15], value[14:0], 8'd0};
    endfunction

    function automatic ufp24_add_prepare_t ufp24_add_prepare(
        input logic [23:0] a,
        input logic [23:0] b,
        input logic        bypass
    );
        ufp24_add_prepare_t prepared;
        logic [23:0] hi, lo;
        logic a_ge_b;

        a_ge_b = a[22:0] >= b[22:0];
        if (a[22:15] != b[22:15])
            a_ge_b = a[22:15] > b[22:15];
        hi = a_ge_b ? a : b;
        lo = a_ge_b ? b : a;
        if (bypass)
            hi = a;
        else if ((a[22:15] == 8'd0) && (b[22:15] == 8'd0))
            hi = '0;

        prepared.control.exponent    = hi[22:15];
        prepared.control.sign        = hi[23];
        prepared.control.subtract    = a[23] ^ b[23];
        prepared.control.passthrough = bypass || (a[22:15] == 8'd0) ||
                                       (b[22:15] == 8'd0);
        prepared.hi       = {1'b1, hi[14:0], 3'b000};
        prepared.lo       = {1'b1, lo[14:0], 3'b000};
        prepared.distance = a_ge_b ? a[22:15] - b[22:15] : b[22:15] - a[22:15];
        return prepared;
    endfunction

    function automatic ufp24_add_align_t ufp24_add_align(input ufp24_add_prepare_t prepared);
        ufp24_add_align_t aligned;
        aligned.control = prepared.control;
        aligned.hi = prepared.hi;
        aligned.lo = (prepared.distance >= 8'd19) ? 19'd0
                                                  : (prepared.lo >> prepared.distance[4:0]);
        return aligned;
    endfunction

    function automatic ufp24_add_sum_t ufp24_add_sum(input ufp24_add_align_t aligned);
        ufp24_add_sum_t sum;
        sum.control = aligned.control;
        if (aligned.control.passthrough)
            sum.magnitude = {1'b0, aligned.hi};
        else if (aligned.control.subtract)
            sum.magnitude = {1'b0, aligned.hi} - {1'b0, aligned.lo};
        else
            sum.magnitude = {1'b0, aligned.hi} + {1'b0, aligned.lo};
        return sum;
    endfunction

    function automatic ufp24_add_normal_t ufp24_add_normal(input ufp24_add_sum_t sum);
        ufp24_add_normal_t normal;
        logic [18:0] magnitude;
        logic [4:0] leading;
        logic found;
        magnitude = sum.magnitude[18:0];
        leading = 5'd19;
        found = 1'b0;
        for (int i = 18; i >= 0; i--) begin
            if (!found && magnitude[i]) begin
                leading = 5'(18 - i);
                found = 1'b1;
            end
        end
        normal.sum = sum;
        normal.leading_zeros = leading;
        return normal;
    endfunction

    function automatic logic [23:0] ufp24_add_finish(input ufp24_add_normal_t normal);
        logic [7:0] exponent;
        logic [8:0] exp_sub;
        logic [18:0] magnitude;
        logic [18:0] normalized;
        magnitude = normal.sum.magnitude[18:0];
        exponent = normal.sum.control.exponent;

        if (normal.sum.control.passthrough)
            return {normal.sum.control.sign, exponent, magnitude[17:3]};
        if (normal.sum.control.subtract) begin
            exp_sub = {1'b0, exponent} - {4'd0, normal.leading_zeros};
            normalized = magnitude << normal.leading_zeros;
            if (magnitude == 19'd0 || exp_sub[8] || exp_sub[7:0] == 8'd0)
                return 24'd0;
            return {normal.sum.control.sign, exp_sub[7:0], normalized[17:3]};
        end
        if (normal.sum.magnitude[19]) begin
            if (exponent >= 8'd254)
                return {normal.sum.control.sign, 8'hFE, 15'h7FFF};
            return {normal.sum.control.sign, exponent + 8'd1,
                    normal.sum.magnitude[18:4]};
        end
        return {normal.sum.control.sign, exponent, magnitude[17:3]};
    endfunction

    typedef struct packed {
        logic [31:0] product;
        logic signed [9:0] exponent;
        logic sign;
        logic is_zero;
    } ufp24_mul_product_t;

    function automatic ufp24_mul_product_t ufp24_mul_product(
        input logic [23:0] a,
        input logic [23:0] b
    );
        ufp24_mul_product_t product;
        product.product  = {1'b1, a[14:0]} * {1'b1, b[14:0]};
        product.exponent = $signed({2'b00, a[22:15]}) +
                           $signed({2'b00, b[22:15]}) - 10'sd127;
        product.sign     = a[23] ^ b[23];
        product.is_zero  = (a[22:15] == 8'd0) || (b[22:15] == 8'd0);
        return product;
    endfunction

    function automatic logic [23:0] ufp24_mul_finish(input ufp24_mul_product_t product);
        logic signed [9:0] exponent;
        logic [14:0] fraction;
        exponent = product.exponent + $signed({9'd0, product.product[31]});
        if (product.is_zero || exponent <= 10'sd0)
            return 24'd0;
        if (exponent >= 10'sd255)
            return {product.sign, 8'hFE, 15'h7FFF};
        fraction = product.product[31] ? product.product[30:16]
                                        : product.product[29:15];
        return {product.sign, exponent[7:0], fraction};
    endfunction

    typedef struct packed {
        logic [25:0] product;
        logic signed [9:0] exponent;
        logic sign;
        logic clamp;
    } dot16_scale_product_t;

    function automatic dot16_scale_product_t dot16_scale_product(
        input logic signed [15:0] dot_val,
        input logic [15:0]        w_scale_fp16
    );
        dot16_scale_product_t scaled;
        logic [14:0] abs_dot;
        logic [4:0] w_exp;
        abs_dot = dot_val[15] ? (~dot_val[14:0] + 15'd1) : dot_val[14:0];
        w_exp   = w_scale_fp16[14:10];
        scaled.product  = abs_dot * {w_exp != 5'd0, w_scale_fp16[9:0]};
        scaled.exponent = w_exp == 5'd0 ? 10'sd128 : 10'sd127 + $signed({5'd0, w_exp});
        scaled.sign     = dot_val[15] ^ w_scale_fp16[15];
        scaled.clamp    = (dot_val != 16'sd0) && (w_exp == 5'h1F);
        return scaled;
    endfunction

    function automatic logic [31:0] dot16_scale_finish(input dot16_scale_product_t scaled);
        logic [4:0] lz;
        logic [25:0] norm;
        logic signed [9:0] exp_res;
        if (scaled.clamp) begin
            return {scaled.sign, UFP32_MAX_MAG};
        end else if (scaled.product == 26'd0) begin
            return UFP32_ZERO;
        end

        lz      = leading_zeros32({scaled.product, 6'd0});
        exp_res = $signed(scaled.exponent) - $signed({5'd0, lz});
        if (exp_res <= 10'sd0) begin
            return UFP32_ZERO;
        end else if (exp_res >= 10'sd255) begin
            return {scaled.sign, UFP32_MAX_MAG};
        end

        norm = scaled.product << lz;
        return {scaled.sign, exp_res[7:0], norm[24:2]};
    endfunction

    function automatic logic [31:0] dot16_scale_fp16_to_ufp32(
        input logic signed [15:0] dot_val, input logic [15:0] w_scale_fp16
    );
        return dot16_scale_finish(dot16_scale_product(dot_val, w_scale_fp16));
    endfunction

endpackage

`default_nettype wire
