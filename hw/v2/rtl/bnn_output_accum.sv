`default_nettype none

/*
============================================================================
bnn_output_accum (单端口 1024x128 Result SRAM 的 II = 2 全流水覆盖/累加层)
----------------------------------------------------------------------------
核心机制：
1. 奇偶拍严格分时访问单端口 1RW SRAM（零端口冲突）：
   - slot_write == 0（偶拍）：接收 odma_data 并发起同步读（sram_re = 1）；
   - slot_write == 1（奇拍）：距离偶拍接收恒隔 +5 拍，s4_valid 必落在奇拍执行写回（sram_we = 1）。
2. 全路径高频斩断（目标 >200 MHz SS）：
   - T+0 (偶): 发起 SRAM 读，锁存 s0；
   - T+1 (奇): 纯触发器锁存 osram_rdata -> s1（0 门延迟隔离真 SRAM 4.28ns T_cq）；
   - T+2 (偶): FP32 加法 S1（特殊值判别 + 大小交换 + 26b 对阶右移）-> s2；
   - T+3 (奇): FP32 加法 S2（27b 定点加减 + 26b 前导 1 搜索）-> s3；
   - T+4 (偶): FP32 加法 S3（规格化左移打包 / 覆盖模式直通旁路）-> s4_wdata；
   - T+5 (奇): 纯触发器 s4_wdata / s4_addr 驱动 SRAM 写端口（0 门延迟隔离 SRAM T_su）。
============================================================================
*/
module bnn_output_accum #(
    parameter int unsigned ODMA_FP32_NUM      = 4,
    parameter int unsigned MAX_ROWS           = 32,
    parameter int unsigned MAX_WEIGHT_GROUPS  = 32,
    parameter int unsigned OSRAM_DEPTH        = MAX_ROWS * MAX_WEIGHT_GROUPS,
    parameter int unsigned OSRAM_ADDR_WIDTH   = $clog2(OSRAM_DEPTH),
    parameter int unsigned BEAT_COUNT_WIDTH   = $clog2(OSRAM_DEPTH + 1),
    parameter int unsigned OSRAM_READ_LATENCY = 1
) (
    input  wire                             clock,
    input  wire                             reset,

    input  wire                             session_start,
    output wire                             session_busy,
    output wire                             session_done,
    input  wire                             cfg_accum_enable,
    input  wire [BEAT_COUNT_WIDTH-1:0]      cfg_total_beats,

    input  wire [(ODMA_FP32_NUM*32)-1:0]    odma_data,
    input  wire                             odma_valid,
    output wire                             odma_ready,

    input  wire                             osram_ren,
    input  wire [OSRAM_ADDR_WIDTH-1:0]      osram_raddr,
    output wire [(ODMA_FP32_NUM*32)-1:0]    osram_rdata
);
    import bnn_fp_math::*;

    localparam int unsigned DATA_WIDTH = ODMA_FP32_NUM * 32;
    localparam int unsigned STRB_WIDTH = DATA_WIDTH / 8;

    // 保留与仿真探针兼容的 6 个状态名
    typedef enum logic [2:0] {
        IDLE,
        RECEIVE,
        SETTLE,
        LATCH_RDATA,
        ACCUM_CALC,
        WRITE_BACK
    } state_t;
    state_t state;

    // ------------------------------------------------------------------------
    // 三级流水 FP32 FTZ 加法器数据结构与阶段函数（逐比特对齐 fp32_add_ftz）
    // ------------------------------------------------------------------------
    typedef struct packed {
        logic        special;
        logic [31:0] special_val;
        logic        zero_sign;
        logic        sign_l;
        logic        same_sign;
        logic [7:0]  exp_l;
        logic [26:0] aligned_l;
        logic [26:0] aligned_s;
    } add_s2_t;

    typedef struct packed {
        logic        special;
        logic [31:0] special_val;
        logic        zero_sign;
        logic        sign_l;
        logic [7:0]  exp_l;
        logic [26:0] mag_27;
        logic [4:0]  lead_idx;
    } add_s3_t;

    function automatic add_s2_t fp32_add_stage1(input logic [31:0] a, input logic [31:0] b);
        add_s2_t r;
        logic a_is_nan, b_is_nan, a_is_inf, b_is_inf;
        logic [7:0]  exp_a, exp_b, exp_l, exp_s, exp_diff;
        logic [23:0] sig_a, sig_b, sig_l, sig_s;
        logic        sign_l, sign_s, a_ge_b, sticky;
        logic [4:0]  shift_amt;
        logic [49:0] shifted_raw;

        a_is_nan = (a[30:23] == 8'hff) && (a[22:0] != 23'd0);
        b_is_nan = (b[30:23] == 8'hff) && (b[22:0] != 23'd0);
        a_is_inf = (a[30:23] == 8'hff) && (a[22:0] == 23'd0);
        b_is_inf = (b[30:23] == 8'hff) && (b[22:0] == 23'd0);

        r.special     = 1'b0;
        r.special_val = 32'd0;
        if (a_is_nan || b_is_nan) begin
            r.special     = 1'b1;
            r.special_val = CANONICAL_NAN;
        end else if (a_is_inf && b_is_inf) begin
            r.special     = 1'b1;
            r.special_val = (a[31] != b[31]) ? CANONICAL_NAN : {a[31], 8'hff, 23'd0};
        end else if (a_is_inf) begin
            r.special     = 1'b1;
            r.special_val = {a[31], 8'hff, 23'd0};
        end else if (b_is_inf) begin
            r.special     = 1'b1;
            r.special_val = {b[31], 8'hff, 23'd0};
        end

        exp_a  = a[30:23];
        exp_b  = b[30:23];
        sig_a  = (exp_a != 8'd0) ? {1'b1, a[22:0]} : 24'd0;
        sig_b  = (exp_b != 8'd0) ? {1'b1, b[22:0]} : 24'd0;
        a_ge_b = ({exp_a, sig_a} >= {exp_b, sig_b});

        if (a_ge_b) begin
            sign_l = a[31]; exp_l = exp_a; sig_l = sig_a;
            sign_s = b[31]; exp_s = exp_b; sig_s = sig_b;
        end else begin
            sign_l = b[31]; exp_l = exp_b; sig_l = sig_b;
            sign_s = a[31]; exp_s = exp_a; sig_s = sig_a;
        end

        exp_diff    = exp_l - exp_s;
        shift_amt   = (exp_diff > 8'd26) ? 5'd26 : exp_diff[4:0];
        shifted_raw = {sig_s, 26'd0} >> shift_amt;
        sticky      = |shifted_raw[24:0];

        r.zero_sign = a[31] & b[31];
        r.sign_l    = sign_l;
        r.same_sign = (sign_l == sign_s);
        r.exp_l     = exp_l;
        r.aligned_l = {1'b0, sig_l, 2'b00};
        r.aligned_s = {1'b0, shifted_raw[49:25], sticky};
        return r;
    endfunction

    function automatic add_s3_t fp32_add_stage2(input add_s2_t s);
        add_s3_t r;
        r.special     = s.special;
        r.special_val = s.special_val;
        r.zero_sign   = s.zero_sign;
        r.sign_l      = s.sign_l;
        r.exp_l       = s.exp_l;
        r.mag_27      = s.same_sign ? (s.aligned_l + s.aligned_s)
                                    : (s.aligned_l - s.aligned_s);
        r.lead_idx    = 5'd1;
        for (int i = 1; i <= 26; i++) begin
            if (r.mag_27[i]) r.lead_idx = 5'(i);
        end
        return r;
    endfunction

    function automatic logic [31:0] fp32_add_stage3(input add_s3_t s);
        int          exponent;
        logic [4:0]  lshift;
        logic [22:0] fraction;
        if (s.special) return s.special_val;
        if (s.mag_27[26:1] == 26'd0) return {s.zero_sign, 31'd0};

        exponent = int'(s.exp_l) + int'(s.lead_idx) - 25;
        if (exponent >= 255) return {s.sign_l, 8'hff, 23'd0};
        if (exponent <= 0)   return {s.sign_l, 31'd0};

        lshift   = 5'd26 - s.lead_idx;
        fraction = 23'((26'(s.mag_27[26:1]) << lshift) >> 2);
        return {s.sign_l, 8'(exponent), fraction};
    endfunction

    // ------------------------------------------------------------------------
    // 控制信号与 5 级奇偶对齐流水线（保持 accum_reg / done_reg / remaining_reg 探针名）
    // ------------------------------------------------------------------------
    logic                        accum_reg;
    logic                        done_reg;
    logic                        slot_write;     // 0: 偶拍读槽位；1: 奇拍写槽位
    logic [BEAT_COUNT_WIDTH-1:0] rx_remaining;
    logic [BEAT_COUNT_WIDTH-1:0] remaining_reg;  // 剩余待写回拍数（兼容探针）
    logic [OSRAM_ADDR_WIDTH-1:0] rx_addr;

    logic                        s0_valid;
    logic [DATA_WIDTH-1:0]       s0_in;
    logic [OSRAM_ADDR_WIDTH-1:0] s0_addr;

    logic                        s1_valid;
    logic [DATA_WIDTH-1:0]       s1_rdata;
    logic [DATA_WIDTH-1:0]       s1_in;
    logic [OSRAM_ADDR_WIDTH-1:0] s1_addr;

    logic                        s2_valid;
    add_s2_t                     s2_add [0:ODMA_FP32_NUM-1];
    logic [DATA_WIDTH-1:0]       s2_in;
    logic [OSRAM_ADDR_WIDTH-1:0] s2_addr;

    logic                        s3_valid;
    add_s3_t                     s3_add [0:ODMA_FP32_NUM-1];
    logic [DATA_WIDTH-1:0]       s3_in;
    logic [OSRAM_ADDR_WIDTH-1:0] s3_addr;

    logic                        s4_valid;
    logic [DATA_WIDTH-1:0]       s4_wdata;
    logic [OSRAM_ADDR_WIDTH-1:0] s4_addr;

    wire session_active = (state != IDLE);
    wire rx_fire        = odma_valid && odma_ready;

    assign session_busy = !reset && session_active;
    assign session_done = !reset && done_reg;
    assign odma_ready   = !reset && session_active && !slot_write && (rx_remaining != '0);

    // 单端口 1RW SRAM 合流：rx_fire 严格位于 !slot_write，s4_valid 严格位于 slot_write
    wire sram_we = !reset && session_active && s4_valid;
    wire sram_re = !reset && (
        (session_active && rx_fire && accum_reg) ||
        (!session_active && !session_start && osram_ren)
    );
    wire sram_en = sram_we || sram_re;
    wire [OSRAM_ADDR_WIDTH-1:0] sram_addr = sram_we        ? s4_addr
                                          : session_active ? rx_addr
                                          :                  osram_raddr;

    sram_result_wrapper #(
        .DATA_WIDTH   (DATA_WIDTH),
        .DEPTH        (OSRAM_DEPTH),
        .ADDR_WIDTH   (OSRAM_ADDR_WIDTH),
        .READ_LATENCY (OSRAM_READ_LATENCY)
    ) u_result_sram (
        .clock (clock),
        .en    (sram_en),
        .we    (sram_we),
        .addr  (sram_addr),
        .wdata (s4_wdata),
        .wstrb ({STRB_WIDTH{1'b1}}),
        .rdata (osram_rdata)
    );

    logic [DATA_WIDTH-1:0] s4_accum_comb;
    always_comb begin
        for (int lane = 0; lane < ODMA_FP32_NUM; lane++) begin
            s4_accum_comb[lane*32 +: 32] = fp32_add_stage3(s3_add[lane]);
        end
    end

    always_ff @(posedge clock) begin
        if (reset) begin
            state         <= IDLE;
            accum_reg     <= 1'b0;
            done_reg      <= 1'b0;
            slot_write    <= 1'b0;
            rx_remaining  <= '0;
            remaining_reg <= '0;
            rx_addr       <= '0;
            s0_valid      <= 1'b0;
            s0_in         <= '0;
            s0_addr       <= '0;
            s1_valid      <= 1'b0;
            s1_rdata      <= '0;
            s1_in         <= '0;
            s1_addr       <= '0;
            s2_valid      <= 1'b0;
            s2_in         <= '0;
            s2_addr       <= '0;
            s3_valid      <= 1'b0;
            s3_in         <= '0;
            s3_addr       <= '0;
            s4_valid      <= 1'b0;
            s4_wdata      <= '0;
            s4_addr       <= '0;
            for (int l = 0; l < ODMA_FP32_NUM; l++) begin
                s2_add[l] <= '0;
                s3_add[l] <= '0;
            end
        end else begin
            done_reg <= 1'b0;

            if (!session_active) begin
                s0_valid <= 1'b0;
                s1_valid <= 1'b0;
                s2_valid <= 1'b0;
                s3_valid <= 1'b0;
                s4_valid <= 1'b0;
                if (session_start) begin
                    accum_reg     <= cfg_accum_enable;
                    rx_remaining  <= cfg_total_beats;
                    remaining_reg <= cfg_total_beats;
                    rx_addr       <= '0;
                    slot_write    <= 1'b0;
                    if (cfg_total_beats == '0) begin
                        done_reg <= 1'b1;
                    end else begin
                        state <= RECEIVE;
                    end
                end
            end else begin
                slot_write <= ~slot_write;

                // T+0 -> S0
                s0_valid <= rx_fire;
                if (rx_fire) begin
                    s0_in        <= odma_data;
                    s0_addr      <= rx_addr;
                    rx_addr      <= rx_addr + OSRAM_ADDR_WIDTH'(1);
                    rx_remaining <= rx_remaining - BEAT_COUNT_WIDTH'(1);
                end

                // T+1 -> S1 (纯触发器锁存 SRAM Q)
                s1_valid <= s0_valid;
                if (s0_valid) begin
                    s1_rdata <= osram_rdata;
                    s1_in    <= s0_in;
                    s1_addr  <= s0_addr;
                end

                // T+2 -> S2
                s2_valid <= s1_valid;
                if (s1_valid) begin
                    for (int l = 0; l < ODMA_FP32_NUM; l++) begin
                        s2_add[l] <= fp32_add_stage1(s1_rdata[l*32 +: 32], s1_in[l*32 +: 32]);
                    end
                    s2_in   <= s1_in;
                    s2_addr <= s1_addr;
                end

                // T+3 -> S3
                s3_valid <= s2_valid;
                if (s2_valid) begin
                    for (int l = 0; l < ODMA_FP32_NUM; l++) begin
                        s3_add[l] <= fp32_add_stage2(s2_add[l]);
                    end
                    s3_in   <= s2_in;
                    s3_addr <= s2_addr;
                end

                // T+4 -> S4 (纯触发器驱动 SRAM D/A)
                s4_valid <= s3_valid;
                if (s3_valid) begin
                    s4_wdata <= accum_reg ? s4_accum_comb : s3_in;
                    s4_addr  <= s3_addr;
                end

                // T+5 -> Writeback to SRAM & completion tracking
                if (s4_valid) begin
                    if (remaining_reg == BEAT_COUNT_WIDTH'(1)) begin
                        remaining_reg <= '0;
                        done_reg      <= 1'b1;
                        state         <= IDLE;
                    end else begin
                        remaining_reg <= remaining_reg - BEAT_COUNT_WIDTH'(1);
                    end
                end

                // 更新观测状态
                if (s4_valid && (remaining_reg == BEAT_COUNT_WIDTH'(1))) begin
                    state <= IDLE;
                end else if (s4_valid) begin
                    state <= WRITE_BACK;
                end else if (s2_valid || s3_valid) begin
                    state <= ACCUM_CALC;
                end else if (s1_valid) begin
                    state <= LATCH_RDATA;
                end else begin
                    state <= RECEIVE;
                end
            end
        end
    end

`ifndef SYNTHESIS
    initial begin
        assert (OSRAM_READ_LATENCY == 1)
            else $fatal(1, "II=2 pipelined bnn_output_accum requires OSRAM_READ_LATENCY == 1");
    end
    always @(posedge clock) begin
        if (!reset) begin
            if (session_start && !session_busy) begin
                assert (64'(cfg_total_beats) <= 64'(OSRAM_DEPTH))
                    else $fatal(1, "Session total beats exceed OSRAM_DEPTH");
            end
            assert (!(osram_ren && (session_busy || session_start)))
                else $fatal(1, "Output SRAM read port contention during active session");
            assert (!(sram_we && sram_re))
                else $fatal(1, "Result SRAM single-port concurrent read and write violation");
        end
    end
`endif
endmodule

`default_nettype wire
