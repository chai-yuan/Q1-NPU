`default_nettype none

/*
============================================================================
q1_core_array (Q1-NPU v3 4x4 二维十字广播计算微阵列)
----------------------------------------------------------------------------
模块职责：
- 实例化 M_VEC 行 x N_VEC 列 (默认 4x4 = 16) 同构 q1_core_dot，采用非脉动
  十字广播结构与单一锁步控制状态机 (II = 2)，峰值吞吐 1024 MACs/拍。
- 行向广播：锁存当前 4 行激活 (每行 128x INT8 = 1024-bit) 与行缩放系数
  row_scale[0..3] / row_dequant[0..3]；偶拍向各行广播低 64 路切片，奇拍广播
  高 64 路切片。
- 列向广播：每 2 拍接收一组 4 通道权重 (4 x 144-bit)，将各列 128-bit 二值符号
  分半拍广播给同列 4 个计算单元，并共享列权重缩放因子。
- 行反量化：每行用两拍依次处理左右两组通道，拼成完整结果。
- 输出严格保序的 4 行 x 4 通道共 16 路 uFP32 点积结果，对应的 Acc 写回地址、
  有效行掩码与累加标志由外层 q1_compute_engine 在发射握手时通过保序小 FIFO 跟踪；
  同时提供有效点积发射指示供顶层统计 PERF_COMP_ACTIVE。
----------------------------------------------------------------------------
  行输入: act_row_data[4x1024b] / act_row_scale[4x32b] / act_row_dequant[4]
  列输入: wgt_group_data[4x144b] = 16b FP16 scale + 128b 二值符号
  +----------------------------------------------------------+
  |                  锁步相位控制 (II = 2)                   |
  |  lo: 广播低 64 路并锁存高半; hi: 广播锁存的高 64 路      |
  |  wgt_valid -> wgt_ready = ~phase_hi_q                    |
  +-----------------------------+----------------------------+
                                v
  +----------------------------------------------------------+
  |                  4x4 q1_core_dot 阵列                    |
  |        c0      c1      c2      c3    <- 列权重广播       |
  |  r0   U00     U01     U02     U03                        |
  |  r1   U10     U11     U12     U13   <- 行广播: 每行 512b |
  |  r2   U20     U21     U22     U23                        |
  |  r3   U30     U31     U32     U33                        |
  +-----------------------------+----------------------------+
                                v
  out_ufp32[511:0] = 16 x 32b, 按 (r*N_VEC+c)*32 行优先
============================================================================
*/
module q1_core_array #(
    parameter int unsigned M_VEC        = 4,
    parameter int unsigned N_VEC        = 4,
    parameter int unsigned K_GROUP      = 128,
    parameter int unsigned WEIGHT_WIDTH = 144
) (
    input  wire                                  clock,
    input  wire                                  reset,

    // 当前活跃 4 行激活输入（由 q1_compute_engine 影子缓冲切换提供）
    input  wire [M_VEC-1:0]                      act_row_mask,
    input  wire [(M_VEC*K_GROUP*8)-1:0]          act_row_data,
    input  wire [(M_VEC*32)-1:0]                 act_row_scale,
    input  wire [M_VEC-1:0]                      act_row_dequant,

    // 每 2 拍一组 4 通道权重输入接口
    input  wire                                  wgt_valid,
    output wire                                  wgt_ready,
    input  wire [(N_VEC*WEIGHT_WIDTH)-1:0]       wgt_group_data,

    // 4x4 保序计算结果输出接口（16 路 uFP32）
    output wire                                  out_valid,
    output wire [(M_VEC*N_VEC*32)-1:0]           out_ufp32,

    // 有效发射周期统计与忙碌指示
    output wire                                  array_busy,
    output wire                                  active_issue_pulse
);
    import q1_fp_math::*;

    localparam int unsigned HALF_K      = K_GROUP / 2;
    localparam int unsigned HALF_A_BITS = HALF_K * 8;
    localparam int unsigned ROW_MULS    = (N_VEC + 1) / 2;

    wire _unused_row_mask = &{1'b0, act_row_mask};

    logic                                phase_hi_q;
    logic [(M_VEC*HALF_A_BITS)-1:0]      act_hi_q;
    logic [(M_VEC*32)-1:0]               act_scale_q;
    logic [M_VEC-1:0]                    act_dequant_q;
    logic [(N_VEC*WEIGHT_WIDTH)-1:0]     wgt_group_q;
    logic [3:0]                          inflight_cnt_q;

    wire issue_lo = wgt_valid && !phase_hi_q;
    wire issue_hi = phase_hi_q;
    logic unit_in_valid_q, unit_phase_hi_q;

    assign wgt_ready          = !reset && !phase_hi_q;
    assign active_issue_pulse = issue_lo || issue_hi;

    wire unit_out_valid [0:M_VEC-1][0:N_VEC-1];
    logic [2:0] dot_high_q;
    logic [2:0] scale_high_q;

    logic [15:0]       col_scale_q [0:N_VEC-1];
    logic [HALF_K-1:0] col_bits_q  [0:N_VEC-1];
    for (genvar c = 0; c < N_VEC; c++) begin : g_weight_input
        wire [WEIGHT_WIDTH-1:0] entry = issue_hi ? wgt_group_q[c*WEIGHT_WIDTH +: WEIGHT_WIDTH]
                                                 : wgt_group_data[c*WEIGHT_WIDTH +: WEIGHT_WIDTH];
        always_ff @(posedge clock) begin
            col_scale_q[c] <= entry[15:0];
            col_bits_q[c]  <= issue_hi ? entry[16+HALF_K +: HALF_K] : entry[16 +: HALF_K];
        end
    end

    genvar r, c;
    generate
        for (r = 0; r < M_VEC; r++) begin : g_row
            wire [HALF_A_BITS-1:0] row_act_lo = act_row_data[(r*K_GROUP*8) +: HALF_A_BITS];
            wire [HALF_A_BITS-1:0] row_act_hi = act_hi_q[(r*HALF_A_BITS) +: HALF_A_BITS];
            wire [HALF_A_BITS-1:0] row_act_sel = issue_hi ? row_act_hi : row_act_lo;
            wire [31:0]            row_scale_sel = issue_hi ? act_scale_q[r*32 +: 32]
                                                            : act_row_scale[r*32 +: 32];
            wire                   row_deq_sel   = issue_hi ? act_dequant_q[r]
                                                            : act_row_dequant[r];
            logic [HALF_A_BITS-1:0] row_act_q;
            logic [31:0] row_scale_q;
            logic row_deq_q;
            logic [31:0] dot_scale_q [0:3];
            wire [31:0]  weighted [0:N_VEC-1];

            always_ff @(posedge clock) begin
                row_act_q   <= row_act_sel;
                row_scale_q <= row_scale_sel;
                row_deq_q   <= row_deq_sel;

                // Weight scaling produces either a normal value or canonical zero,
                // so multiplication by one is an exact bypass for this path.
                dot_scale_q[0] <= row_deq_q ? row_scale_q : UFP32_ONE;
                dot_scale_q[1] <= dot_scale_q[0];
                dot_scale_q[2] <= dot_scale_q[1];
                if (dot_high_q[2]) dot_scale_q[3] <= dot_scale_q[2];
            end

            for (c = 0; c < N_VEC; c++) begin : g_col
                q1_core_dot #(
                    .HALF_K (HALF_K)
                ) u_dot (
                    .clock           (clock),
                    .reset           (reset),
                    .in_valid        (unit_in_valid_q),
                    .in_phase_hi     (unit_phase_hi_q),
                    .act_slice       (row_act_q),
                    .wgt_bits        (col_bits_q[c]),
                    .wgt_scale_fp16  (col_scale_q[c]),
                    .out_valid       (unit_out_valid[r][c]),
                    .out_ufp32       (weighted[c])
                );
            end

            for (genvar m = 0; m < ROW_MULS; m++) begin : g_row_mul
                wire [31:0] operand;
                ufp32_mul_parts_t parts_q;
                logic [31:0] scaled_q, first_half_q;
                if (m + ROW_MULS < N_VEC) begin : g_pair
                    assign operand = scale_high_q[0] ? weighted[m + ROW_MULS] : weighted[m];
                    assign out_ufp32[((r*N_VEC + m + ROW_MULS)*32) +: 32] = scaled_q;
                end else begin : g_unpaired
                    assign operand = weighted[m];
                end
                assign out_ufp32[((r*N_VEC + m)*32) +: 32] = first_half_q;

                // Partials and final product take two stages. Issuing the second
                // half one clock later preserves the old three-stage group latency.
                always_ff @(posedge clock) begin
                    parts_q      <= ufp32_mul_parts(operand, dot_scale_q[3]);
                    scaled_q     <= ufp32_mul_finish(ufp32_mul_combine(parts_q));
                    first_half_q <= scaled_q;
                end
            end
        end
    endgenerate

    assign out_valid  = scale_high_q[2];
    assign array_busy = phase_hi_q || (inflight_cnt_q != 4'd0);

    always_ff @(posedge clock) begin
        if (reset) begin
            phase_hi_q     <= 1'b0;
            act_hi_q       <= '0;
            act_scale_q    <= '0;
            act_dequant_q  <= '0;
            wgt_group_q    <= '0;
            inflight_cnt_q <= 4'd0;
            unit_in_valid_q <= 1'b0;
            unit_phase_hi_q <= 1'b0;
            dot_high_q      <= '0;
            scale_high_q    <= '0;
        end else begin
            unit_in_valid_q <= issue_lo || issue_hi;
            unit_phase_hi_q <= issue_hi;
            dot_high_q      <= {dot_high_q[1:0], unit_in_valid_q && unit_phase_hi_q};
            scale_high_q    <= {scale_high_q[1:0], unit_out_valid[0][0]};
            if (issue_lo) begin
                phase_hi_q    <= 1'b1;
                wgt_group_q   <= wgt_group_data;
                act_scale_q   <= act_row_scale;
                act_dequant_q <= act_row_dequant;
                for (int ri = 0; ri < M_VEC; ri++) begin
                    act_hi_q[(ri*HALF_A_BITS) +: HALF_A_BITS]
                        <= act_row_data[(ri*K_GROUP*8 + HALF_A_BITS) +: HALF_A_BITS];
                end
            end else if (issue_hi) begin
                phase_hi_q <= 1'b0;
            end

            case ({issue_lo, out_valid})
                2'b10:   inflight_cnt_q <= inflight_cnt_q + 4'd1;
                2'b01:   inflight_cnt_q <= inflight_cnt_q - 4'd1;
                default: inflight_cnt_q <= inflight_cnt_q;
            endcase
        end
    end

endmodule

`default_nettype wire
