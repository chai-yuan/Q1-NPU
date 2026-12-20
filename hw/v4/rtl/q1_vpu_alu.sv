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
  - 普通向量指令固定 4 拍、II=1：采样/查表、完整乘积、乘积规格化与对阶加减、
    最终规格化/返回。
    归约和标量迭代等流水排空后独占，通过 in_ready 限流；VEXP2_PREP 内部暂存 8 路
    整数指数偏移，在配对 VLDEXP 消费前不可被新 VEXP2_PREP 覆盖；
  - PWL 每路一颗同步 256×32 SRAM，pwl_wr 广播写；装填与查表互斥由主指令依赖保证。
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
    typedef enum logic [2:0] {NORMAL, REDUCE, SQUARE, CORRECT, REFINE} phase_e;
    phase_e phase;
    logic [VPU_ALU_LATENCY-1:0] valid;
    uop_t [VPU_ALU_LATENCY-1:0] uops;
    vec_t aq, bq, cq, result_q;
    logic signed [8:0] exp_shift [0:7];
    logic exp_busy;
    wire uopcode_e op = uopcode_e'(in_uop[15:11]);
    wire uopcode_e op0 = uopcode_e'(uops[0][15:11]);
    wire reduce_op = op == VRED_SUM || op == VRED_MAX;
    wire sfu = op == SRECIP || op == SRSQRT;
    wire root = op0 == SRSQRT;
    wire accept = in_valid && in_ready;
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
        // 此时指数为 127..134，移位量只需三位。
        fixed_mag = {8'b0,1'b1,x[14:0]} << 3'(x[22:15]-127);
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
        // clamp(128 + floor(16*x))。仅 123..129 需要移位，负数有余数时向下取整。
        logic [21:0] scaled;
        if (x[22:15] == 0) return 128;
        if (x[22:15] < 123) return x[23] ? 127 : 128;
        if (x[22:15] >= 130) return x[23] ? 0 : 255;
        scaled = {6'b0,1'b1,x[14:0]} << 3'(x[22:15]-123);
        return x[23] ? 8'd128 - {1'b0,scaled[21:15]} - 8'(|scaled[14:0]) :
                       {1'b1,scaled[21:15]};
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
    wire table_we = pwl_wr.en && !abort && !reset;
    wire table_re = accept && op == VPWL;
    wire vec_t computed;
    for (genvar i = 0; i < 8; i++) begin : g_lane
        wire [31:0] line;
        q1_prim_sram_1rw #(.WIDTH(32), .DEPTH(256)) u_pwl (
            .clock, .en(table_we || table_re), .we(table_we),
            .addr(table_we ? pwl_wr.addr : segment(a[i])),
            .wdata(pwl_wr.data[31:0]), .rdata(line));
        always_ff @(posedge clock)
            if (accept && op == VEXP2_PREP) exp_shift[i] <= floor_int(a[i]);

        // S0：同步读表与操作数同拍到达。独占运算的下一步从上一步结果反馈。
        ufp24_t x, y, z;
        logic multiply;
        always_comb begin
            x = aq[i];
            y = bq[i];
            z = 0;
            multiply = 0;
            if (phase == REDUCE) begin
                case (level_q)
                    0: begin x = aq[i & 6]; y = aq[i | 1]; end
                    1: begin x = result_q[i & 4]; y = result_q[(i & 4)+2]; end
                    default: begin x = result_q[0]; y = result_q[4]; end
                endcase
            end else if (i == 0 && phase != NORMAL) begin
                multiply = 1;
                x = estimate;
                y = estimate;
                if (phase == CORRECT) begin
                    x = {1'b1,argument[22:0]};
                    y = root ? result_q[0] : estimate;
                    z = root ? 24'h404000 : 24'h400000;
                end else if (phase == REFINE) y = result_q[0];
            end else case (op0)
                VSUB: y[23] = ~bq[i][23];
                VMUL: multiply = 1;
                VFMA: begin multiply = 1; z = cq[i]; end
                VPWL: begin
                    multiply = 1;
                    y = from_bf16(line[15:0]);
                    z = from_bf16(line[31:16]);
                end
                VEXP2_PREP: y = negate_int(exp_shift[i]);
                SALU: multiply = uops[0][1:0] == 1;
                default: ;
            endcase
        end

        // 非乘加结果也经过 S1/S2，和 FMA 共用同一返回时刻。VLDEXP 在 S0
        // 消费指数，下一条 VEXP2_PREP 即使紧邻发射也不会覆盖本条指令的值。
        logic [24:0] direct, direct1, direct2;
        always_comb begin
            direct = '0;
            case (op0)
                VMAX, VRED_MAX: direct = {1'b1,fp_less(x,y) ? y : x};
                VMIN: direct = {1'b1,fp_less(x,y) ? x : y};
                VABS: direct = {1'b1,1'b0,x[22:0]};
                VRELU: direct = {1'b1,x[23] ? 24'd0 : x};
                VLDEXP: direct = {1'b1,fp_shift(x,11'(exp_shift[i]))};
                VEXP2_PREP: direct = {x[22:15] >= 135,24'd0};
                SALU: direct = {uops[0][1],y};
                SRECIP, SRSQRT: direct = {phase == NORMAL,24'd0};
                default: ;
            endcase
        end
        fma_product_t product1;
        fma_sum_t sum2;
        always_ff @(posedge clock) begin
            product1 <= fp_fma_mul(x, multiply ? y : FP_ONE, multiply ? z : y);
            sum2 <= fp_fma_sum(product1);
            direct1 <= direct;
            direct2 <= direct1;
        end
        wire ufp24_t add = fp_fma_normal(sum2);
        // SFU 仅使用 lane 0，迭代状态在该步 S2 结束前不变。
        assign computed[i] = direct2[24] ? direct2[23:0] :
            (i == 0 && phase == CORRECT && root) ? fp_shift(add,-1) :
            (i == 0 && phase == REFINE && level_q == 2) ?
                fp_shift({negative,add[22:0]},adjust) : add;
    end

    assign idle = phase == NORMAL && !(|valid);
    assign in_ready = phase == NORMAL && !abort && !reset &&
        (!(reduce_op || sfu) || idle) && !(op == VPWL && table_we) &&
        !(op == VEXP2_PREP && exp_busy) && !(op == VLDEXP && !exp_busy);
    assign out_valid = valid[3] && !abort && !reset;
    assign out_uop = uops[3];
    assign result = result_q;

    // 独占时只保留一个在途步骤。中间结果进入 result_q 后直接重新注入 S0，
    // 不向寄存器堆发布；普通指令则逐拍推进，包括发射气泡。
    wire again = (phase == REDUCE && (level_q == 0 || (!dual_q && level_q == 1))) ||
                 phase == SQUARE || phase == CORRECT || (phase == REFINE && level_q != 2);
    always_ff @(posedge clock) begin
        aq <= a;
        bq <= b;
        cq <= c;
        if (accept) uops[0] <= in_uop;
        for (int j = 1; j < VPU_ALU_LATENCY; j++) uops[j] <= uops[j-1];
        result_q <= computed;
        if (reset || abort) begin
            phase <= NORMAL;
            valid <= '0;
            exp_busy <= 0;
        end else begin
            valid[0] <= accept || (valid[2] && again);
            valid[1] <= valid[0];
            valid[2] <= valid[1];
            valid[3] <= valid[2] && !again;
            if (accept) begin
                if (op == VEXP2_PREP) exp_busy <= 1;
                if (op == VLDEXP) exp_busy <= 0;
                if (reduce_op) begin
                    phase <= REDUCE;
                    level_q <= 0;
                    dual_q <= dual_row;
                end else if (sfu && a[0][22:15] != 0 && !(op == SRSQRT && a[0][23])) begin
                    argument <= {1'b0,8'd127+8'(op == SRSQRT && exponent[0]),a[0][14:0]};
                    estimate <= seed(a[0][14:12],op == SRSQRT,exponent[0]);
                    adjust <= op == SRSQRT ? -(exponent >>> 1) : -exponent;
                    negative <= a[0][23];
                    level_q <= 0;
                    phase <= op == SRSQRT ? SQUARE : CORRECT;
                end
            end else if (valid[2]) case (phase)
                REDUCE: begin
                    level_q <= level_q+1'b1;
                    if (!again) phase <= NORMAL;
                end
                SQUARE: phase <= CORRECT;
                CORRECT: phase <= REFINE;
                REFINE: begin
                    estimate <= computed[0];
                    level_q <= level_q+1'b1;
                    if (!again) phase <= NORMAL;
                    else phase <= root ? SQUARE : CORRECT;
                end
                default: ;
            endcase
        end
    end
endmodule

`default_nettype wire
