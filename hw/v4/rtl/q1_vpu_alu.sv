`default_nettype none

/*
============================================================================
q1_vpu_alu (Q1-NPU v4 共享 8 路 uFP24 向量算术、归约与非线性执行单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 共享单套 8 路 uFP24 乘加数据通路，统一承载向量算术（VADD/VSUB/VMUL/VFMA/
  VMAX/VMIN/VABS/VRELU）、归约（VRED_SUM/VRED_MAX）、非线性（VPWL/VEXP2_PREP/
  VLDEXP）以及标量算术与 SFU（SALU/SRECIP/SRSQRT 牛顿迭代）。
- 操作数与多拍占用契约：
  - a / b / c 由上游 q1_vpu_engine 读取、广播或选通立即数后送入（VFMA 的 c 为
    旧目的值）；
  - 多拍占用指令（如标量迭代）通过 in_ready 限流；VEXP2_PREP 内部暂存 8 路
    整数指数偏移，在配对 VLDEXP 消费前不可被新 VEXP2_PREP 覆盖；
  - 内置 PWL 查找表由 pwl_wr 直接装填，装填与查表互斥由外部主指令依赖保证。
- 结果返回与双行归约：
  - 结果严格按发射顺序经 out_valid / out_uop / result 返回，无写回反压；
  - 标量运算或整行 8 路归约结果置于 lane 0；dual_row == 1 时执行两组独立 4 路
    归约，结果分别置于 lane 0（低半行）与 lane 4（高半行）。
- 状态与中止：idle 表示无任何在途未返回运算；abort 当拍清流水有效位并丢弃
  未输出结果，不触发新写回。
============================================================================
*/
module q1_vpu_alu import q1_pkg::*; (
    input  wire          clock,
    input  wire          reset,
    input  wire          abort,
    input  wire pwl_wr_t pwl_wr,
    input  wire          dual_row,
    input  wire          in_valid,
    output wire          in_ready,
    input  wire uop_t    in_uop,
    input  wire vec_t    a,
    input  wire vec_t    b,
    input  wire vec_t    c,
    output wire          out_valid,
    output wire uop_t    out_uop,
    output wire vec_t    result,
    output wire          idle
);
    logic [31:0] pwl [0:255];
    typedef enum logic [2:0] {NORMAL, REDUCE, SQUARE, CORRECT, REFINE} phase_e;
    phase_e phase;
    logic out_valid_q;
    uop_t uop_q;
    vec_t result_q;
    logic signed [8:0] exp_shift [0:7];
    logic exp_busy;
    wire uopcode_e op = uopcode_e'(in_uop[15:11]);
    wire uopcode_e current = phase == NORMAL ? op : uopcode_e'(uop_q[15:11]);
    wire reduce_op = current == VRED_SUM || current == VRED_MAX;
    wire root = current == SRSQRT;
    logic [1:0] level_q;
    logic dual_q, negative;
    logic signed [10:0] adjust;
    ufp24_t estimate, argument;

    function automatic logic signed [8:0] floor_int(input ufp24_t x);
        logic [23:0] fixed_mag;
        logic [8:0] mag;
        if (x[22:15] == 0) return 0;
        if (x[22:15] < 127) return x[23] ? -9'sd1 : 0;
        if (x[22:15] >= 135) return x[23] ? 9'sh100 : 9'sd255;
        fixed_mag = {8'b0,1'b1,x[14:0]} << (x[22:15]-127);
        mag = fixed_mag[23:15];
        return x[23] ? -mag - 9'(|fixed_mag[14:0]) : mag;
    endfunction
    function automatic ufp24_t negate_int(input logic signed [8:0] value);
        logic [8:0] mag;
        logic [3:0] lead;
        logic [15:0] norm;
        mag = value[8] ? -value : value;
        lead = 0;
        for (int j = 0; j < 9; j++) if (mag[j]) lead = 4'(j);
        norm = 16'(mag) << (15-lead);
        return mag == 0 ? 0 : {~value[8],8'd127+8'(lead),norm[14:0]};
    endfunction
    function automatic logic [7:0] segment(input ufp24_t x);
        logic signed [8:0] idx;
        idx = floor_int(fp_shift(x,4));
        if (idx < -128) return 0;
        if (idx > 127) return 255;
        return idx[7:0]^8'h80;
    endfunction
    // 区间中点初值，按尾数高三位选择。根号参数归一到 [1,4)。
    function automatic ufp24_t seed(input logic [2:0] idx, input logic rsqrt, odd);
        logic [71:0] entry;
        case (idx)
            0: entry = 72'h3f70f0_3f785b_3f2f9d;
            1: entry = 72'h3f5794_3f6aeb_3f261d;
            2: entry = 72'h3f430c_3f5f74_3f1e01;
            3: entry = 72'h3f3216_3f5584_3f16fb;
            4: entry = 72'h3f23d7_3f4ccc_3f10d0;
            5: entry = 72'h3f17b4_3f4511_3f0b59;
            6: entry = 72'h3f0d3d_3f3e26_3f0675;
            default: entry = 72'h3f0421_3f37ea_3f020c;
        endcase
        return !rsqrt ? entry[71:48] : odd ? entry[23:0] : entry[47:24];
    endfunction
    wire signed [10:0] exponent = $signed({3'b0,a[0][22:15]}) - 11'sd127;
    wire vec_t computed;
    for (genvar i = 0; i < 8; i++) begin : g_lane
        wire [31:0] line = pwl[segment(a[i])];
        wire signed [8:0] offset = floor_int(a[i]);
        wire ufp24_t minus_offset = negate_int(offset);
        ufp24_t x, y, z, value;
        logic multiply;
        always_comb begin
            x = a[i];
            y = b[i];
            z = 0;
            multiply = 0;
            if (reduce_op) begin
                if (phase == NORMAL) begin
                    x = a[i & 6];
                    y = a[i | 1];
                end else begin
                    x = result_q[i & 4];
                    y = result_q[(i & 4)+2];
                    if (level_q == 2) begin
                        x = result_q[0];
                        y = result_q[4];
                    end
                end
            end else if (i == 0 && phase != NORMAL) begin
                multiply = 1;
                x = estimate;
                y = estimate;
                if (phase == CORRECT) begin
                    x = {1'b1,argument[22:0]};
                    y = root ? result_q[0] : estimate;
                    z = root ? 24'h404000 : 24'h400000;
                end else if (phase == REFINE) y = result_q[0];
            end else case (current)
                VSUB: y[23] = ~b[i][23];
                VMUL: multiply = 1;
                VFMA: begin multiply = 1; z = c[i]; end
                VPWL: begin
                    multiply = 1;
                    y = from_bf16(line[15:0]);
                    z = from_bf16(line[31:16]);
                end
                VEXP2_PREP: y = minus_offset;
                SALU: multiply = in_uop[1:0] == 1;
                default: ;
            endcase
        end
        wire ufp24_t add = fp_fma(x, multiply ? y : FP_ONE, multiply ? z : y);
        always_comb begin
            value = add;
            case (current)
                VMAX, VRED_MAX: value = fp_less(x,y) ? y : x;
                VMIN: value = fp_less(x,y) ? x : y;
                VABS: value = {1'b0,x[22:0]};
                VRELU: value = x[23] ? 0 : x;
                VLDEXP: value = fp_shift(x,11'(exp_shift[i]));
                VEXP2_PREP: if (x[22:15] >= 135) value = 0;
                SALU: if (in_uop[1]) value = y;
                SRECIP, SRSQRT: begin
                    if (phase == NORMAL) value = 0;
                    else if (phase == CORRECT && root) value = fp_shift(add,-1);
                    else if (phase == REFINE && level_q == 2)
                        value = fp_shift({negative,add[22:0]},adjust);
                end
                default: ;
            endcase
        end
        assign computed[i] = value;
        always_ff @(posedge clock)
            if (in_valid && in_ready && op == VEXP2_PREP) exp_shift[i] <= offset;
    end
    assign in_ready = phase == NORMAL && !abort && !reset &&
        !(op == VEXP2_PREP && exp_busy) && !(op == VLDEXP && !exp_busy);
    assign out_valid = out_valid_q && !abort && !reset;
    assign out_uop = uop_q;
    assign result = result_q;
    assign idle = phase == NORMAL && !out_valid_q;

    always_ff @(posedge clock) begin
        if (pwl_wr.en && !abort && !reset) pwl[pwl_wr.addr] <= pwl_wr.data[31:0];
        if (reset || abort) begin
            phase <= NORMAL;
            out_valid_q <= 0;
            exp_busy <= 0;
        end else begin
            out_valid_q <= 0;
            if (phase != NORMAL || (in_valid && in_ready)) result_q <= computed;
            if (in_valid && in_ready) begin
                uop_q <= in_uop;
                if (op == VEXP2_PREP) exp_busy <= 1;
                if (op == VLDEXP) exp_busy <= 0;
                if (reduce_op) begin
                    phase <= REDUCE;
                    level_q <= 1;
                    dual_q <= dual_row;
                end else if ((root || op == SRECIP) && a[0][22:15] != 0 && !(root && a[0][23])) begin
                    argument <= {1'b0,8'd127+8'(root && exponent[0]),a[0][14:0]};
                    estimate <= seed(a[0][14:12],root,exponent[0]);
                    adjust <= root ? -(exponent >>> 1) : -exponent;
                    negative <= a[0][23];
                    level_q <= 0;
                    phase <= root ? SQUARE : CORRECT;
                end else out_valid_q <= 1;
            end else case (phase)
                REDUCE: begin
                    level_q <= 2;
                    if (dual_q || level_q == 2) begin
                        phase <= NORMAL;
                        out_valid_q <= 1;
                    end
                end
                SQUARE: phase <= CORRECT;
                CORRECT: phase <= REFINE;
                REFINE: begin
                    estimate <= computed[0];
                    level_q <= level_q+1'b1;
                    if (level_q == 2) begin
                        phase <= NORMAL;
                        out_valid_q <= 1;
                    end else phase <= root ? SQUARE : CORRECT;
                end
                default: ;
            endcase
        end
    end
endmodule

`default_nettype wire
