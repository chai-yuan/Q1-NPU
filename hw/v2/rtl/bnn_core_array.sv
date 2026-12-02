`default_nettype none

/*
============================================================================
bnn_core_array (II = 2 全流水多通道阵列：共享激活切片广播 + 奇偶双 Bank 权重预取)
----------------------------------------------------------------------------
核心改进：
1. 阵列级唯一锁存 1024-bit 行激活 row_data，按奇偶拍向 4 个 bnn_core_unit 广播
   512-bit 切片（低 64 路 / 高 64 路），彻底消除各 unit 内部冗余 1024-bit 寄存器。
2. 对接奇偶双 Bank Weight SRAM（每拍返回 2 × 144-bit）：
   - 返回数据先经纯寄存器锁存隔离 SRAM T_cq，每 2 拍拼齐 4 通道推入 2 深度权重组 FIFO；
   - 发射端与收集端解耦并发：发射端以 II = 2 拍/组连续向 4 个全流水 unit 喂入 32 组权重，
     单行 32 组计算耗时从 228 拍压缩至 ~72 拍（有效点积周期占比 >88%）。
============================================================================
*/
module bnn_core_array #(
    parameter int unsigned WEIGHT_WIDTH        = 144,
    parameter int unsigned IDMA_INT8_NUM       = 128,
    parameter int unsigned ODMA_FP32_NUM       = 4,
    parameter int unsigned SRAM_ADDR_WIDTH     = 7,
    parameter int unsigned SRAM_PAIR_ADDR_WIDTH = SRAM_ADDR_WIDTH - 1,
    parameter int unsigned SRAM_READ_LATENCY   = 1,
    parameter logic [SRAM_ADDR_WIDTH-1:0] WEIGHT_BASE_ADDR = '0,
    parameter int unsigned MAX_WEIGHT_GROUPS   = (1 << SRAM_ADDR_WIDTH) / ODMA_FP32_NUM,
    parameter int unsigned GROUP_COUNT_WIDTH   = $clog2(MAX_WEIGHT_GROUPS + 1)
) (
    input  wire                             clock,
    input  wire                             reset,

    input  wire                             enable,
    output wire                             busy,

    input  wire                             weight_cfg_valid,
    input  wire [GROUP_COUNT_WIDTH-1:0]     weight_cfg_groups,

    output wire                             sram_en,
    output wire [SRAM_PAIR_ADDR_WIDTH-1:0]  sram_addr,
    input  wire [(2*WEIGHT_WIDTH)-1:0]      sram_rdata,

    input  wire [(IDMA_INT8_NUM*8)-1:0]     idma_data,
    input  wire [31:0]                      idma_scale,
    input  wire                             idma_dequant_en,
    input  wire                             idma_valid,
    output wire                             idma_ready,

    output wire [(ODMA_FP32_NUM*32)-1:0]    odma_data,
    output wire                             odma_row_last,
    output wire                             odma_valid,
    input  wire                             odma_ready
);
    localparam int unsigned PAIR_COUNT_WIDTH = GROUP_COUNT_WIDTH + 1;
    localparam int unsigned GROUP_BITS       = ODMA_FP32_NUM * WEIGHT_WIDTH;

    // 保留与仿真探针兼容的 5 个状态名
    typedef enum logic [2:0] {
        IDLE,
        READ_REQUEST,
        READ_RETURN,
        SUBMIT,
        WAIT_OUTPUT
    } state_t;
    state_t state;

    logic [GROUP_COUNT_WIDTH-1:0] groups;
    logic [GROUP_COUNT_WIDTH-1:0] group_index;    // 已完成输出的组索引 (0..G-1)，兼容探针
    logic [GROUP_COUNT_WIDTH-1:0] issue_group;    // 待发射给 unit 的组索引 (0..G)
    logic                         step1_pending;  // 当前组正在执行第 2 拍（高 64 路广播）

    // 行激活共享锁存器
    logic [(IDMA_INT8_NUM*8)-1:0] row_data;
    logic [31:0]                  row_scale;
    logic                         row_dequant_en;

    // ------------------------------------------------------------------------
    // 1. 奇偶双 Bank Weight SRAM 流式预取器 -> 专拍锁存隔离 T_cq -> 2 深度组 FIFO
    // ------------------------------------------------------------------------
    logic [PAIR_COUNT_WIDTH-1:0]   rd_pairs_left;
    logic [SRAM_PAIR_ADDR_WIDTH-1:0] rd_pair_addr;
    logic [SRAM_READ_LATENCY-1:0]  rd_pipe_valid;
    logic                          rd_pipe_is_hi [0:SRAM_READ_LATENCY-1];

    logic                          latched_valid;
    logic                          latched_is_hi;
    logic [(2*WEIGHT_WIDTH)-1:0]   latched_pair;
    logic [(2*WEIGHT_WIDTH)-1:0]   pair0_hold;

    logic [GROUP_BITS-1:0]         w_fifo [0:1];
    logic                          w_wptr;
    logic                          w_rptr;
    logic [1:0]                    w_cnt;

    wire [ODMA_FP32_NUM-1:0]       unit_input_ready;
    wire [ODMA_FP32_NUM-1:0]       unit_output_valid;
    wire [(ODMA_FP32_NUM*32)-1:0]  unit_output_data;
    wire                           all_units_ready = &unit_input_ready;

    // 统计已在 FIFO 或已在途即将凑成整组的组数，防止 2 深度 w_fifo 溢出
    wire        issue_done  = (issue_group == groups);
    wire        can_step0   = (state != IDLE) && enable && !issue_done && !step1_pending
                            && (w_cnt != 2'd0) && all_units_ready;
    wire        w_pop       = can_step0;
    wire        w_push      = latched_valid && latched_is_hi;

    // 保守估计在途未入队组数（每发出一对 pair_hi 最多产生 1 组入队）
    logic [1:0] inflight_groups;
    always_comb begin
        inflight_groups = {1'b0, latched_valid && latched_is_hi};
        for (int s = 0; s < SRAM_READ_LATENCY; s++) begin
            inflight_groups = inflight_groups + {1'b0, rd_pipe_valid[s] && rd_pipe_is_hi[s]};
        end
    end

    wire can_issue_sram = (state != IDLE) && enable && (rd_pairs_left != '0)
                        && ((w_cnt + inflight_groups - {1'b0, w_pop}) < 2'd2);

    assign sram_en   = !reset && can_issue_sram;
    assign sram_addr = reset ? '0 : rd_pair_addr;

    // ------------------------------------------------------------------------
    // 2. 向 4 个 bnn_core_unit 广播 512-bit 激活切片与通道权重
    // ------------------------------------------------------------------------
    wire [511:0]           idata_slice      = step1_pending ? row_data[1023:512] : row_data[511:0];
    wire                   unit_input_valid = !reset && can_step0;
    wire [GROUP_BITS-1:0]  cur_w_group      = w_fifo[w_rptr];

    wire                   last_group       = (group_index == (groups - GROUP_COUNT_WIDTH'(1)));
    wire                   unit_output_ready = odma_valid && odma_ready;

    assign busy          = !reset && ((state != IDLE) || (rd_pipe_valid != '0) || latched_valid);
    assign idma_ready    = !reset && enable && (state == IDLE) && (groups != '0);
    assign odma_valid    = !reset && (state != IDLE) && (&unit_output_valid);
    assign odma_data     = (!reset && (state != IDLE)) ? unit_output_data : '0;
    assign odma_row_last = !reset && (state != IDLE) && last_group;

    for (genvar ch = 0; ch < ODMA_FP32_NUM; ch = ch + 1) begin : g_unit
        bnn_core_unit #(
            .WEIGHT_WIDTH  (WEIGHT_WIDTH),
            .IDMA_INT8_NUM (IDMA_INT8_NUM),
            .DOT_LANES     (64)
        ) u_unit (
            .clock            (clock),
            .reset            (reset),
            .idata_slice      (idata_slice),
            .idata_scale      (row_scale),
            .idata_dequant_en (row_dequant_en),
            .w_data           (cur_w_group[ch*WEIGHT_WIDTH +: WEIGHT_WIDTH]),
            .idata_valid      (unit_input_valid),
            .idata_ready      (unit_input_ready[ch]),
            .odata_data       (unit_output_data[ch*32 +: 32]),
            .odata_valid      (unit_output_valid[ch]),
            .odata_ready      (unit_output_ready)
        );
    end

    // 当前是否处于读地址奇数对（ch 2,3）
    logic req_pair_hi;

    always_ff @(posedge clock) begin
        if (reset) begin
            state          <= IDLE;
            groups         <= '0;
            group_index    <= '0;
            issue_group    <= '0;
            step1_pending  <= 1'b0;
            row_data       <= '0;
            row_scale      <= 32'd0;
            row_dequant_en <= 1'b0;
            rd_pairs_left  <= '0;
            rd_pair_addr   <= '0;
            rd_pipe_valid  <= '0;
            for (int s = 0; s < SRAM_READ_LATENCY; s++) rd_pipe_is_hi[s] <= 1'b0;
            req_pair_hi    <= 1'b0;
            latched_valid  <= 1'b0;
            latched_is_hi  <= 1'b0;
            latched_pair   <= '0;
            pair0_hold     <= '0;
            w_wptr         <= 1'b0;
            w_rptr         <= 1'b0;
            w_cnt          <= 2'd0;
            w_fifo[0]      <= '0;
            w_fifo[1]      <= '0;
        end else begin
            // 权重组数配置（仅空闲期有效）
            if (weight_cfg_valid && !enable && !busy) begin
                groups <= weight_cfg_groups;
            end

            // SRAM 读返回在途流水链
            rd_pipe_valid[0] <= sram_en;
            rd_pipe_is_hi[0] <= req_pair_hi;
            for (int s = 1; s < SRAM_READ_LATENCY; s++) begin
                rd_pipe_valid[s] <= rd_pipe_valid[s - 1];
                rd_pipe_is_hi[s] <= rd_pipe_is_hi[s - 1];
            end

            // 专拍寄存器锁存 sram_rdata（零门延迟隔离真 SRAM T_cq）
            latched_valid <= rd_pipe_valid[SRAM_READ_LATENCY-1];
            latched_is_hi <= rd_pipe_is_hi[SRAM_READ_LATENCY-1];
            if (rd_pipe_valid[SRAM_READ_LATENCY-1]) begin
                latched_pair <= sram_rdata;
            end

            // 拼成 4 通道整组推入 w_fifo
            if (latched_valid && !latched_is_hi) begin
                pair0_hold <= latched_pair;
            end
            if (w_push) begin
                w_fifo[w_wptr] <= {latched_pair, pair0_hold};
                w_wptr         <= ~w_wptr;
            end
            if (w_pop) begin
                w_rptr <= ~w_rptr;
            end
            case ({w_push, w_pop})
                2'b10:   w_cnt <= w_cnt + 2'd1;
                2'b01:   w_cnt <= w_cnt - 2'd1;
                default: ;
            endcase

            case (state)
                IDLE: begin
                    if (idma_valid && idma_ready) begin
                        row_data       <= idma_data;
                        row_scale      <= idma_scale;
                        row_dequant_en <= idma_dequant_en;
                        group_index    <= '0;
                        issue_group    <= '0;
                        step1_pending  <= 1'b0;
                        rd_pairs_left  <= {groups, 1'b0}; // 2 pairs per group
                        rd_pair_addr   <= SRAM_PAIR_ADDR_WIDTH'(WEIGHT_BASE_ADDR >> 1);
                        req_pair_hi    <= 1'b0;
                        w_wptr         <= 1'b0;
                        w_rptr         <= 1'b0;
                        w_cnt          <= 2'd0;
                        state          <= READ_REQUEST;
                    end
                end

                default: begin
                    // 1. 权重 SRAM 请求推进
                    if (sram_en) begin
                        rd_pair_addr  <= rd_pair_addr + SRAM_PAIR_ADDR_WIDTH'(1);
                        rd_pairs_left <= rd_pairs_left - PAIR_COUNT_WIDTH'(1);
                        req_pair_hi   <= ~req_pair_hi;
                    end

                    // 2. Unit II=2 双拍推进：can_step0 触发低 64 路拍，下一非停顿拍完成高 64 路拍
                    if (can_step0) begin
                        step1_pending <= 1'b1;
                    end else if (step1_pending && all_units_ready) begin
                        step1_pending <= 1'b0;
                        issue_group   <= issue_group + GROUP_COUNT_WIDTH'(1);
                    end

                    // 3. 收集端输出计数与状态推进
                    if (unit_output_ready) begin
                        if (last_group) begin
                            state <= IDLE;
                        end else begin
                            group_index <= group_index + GROUP_COUNT_WIDTH'(1);
                        end
                    end else if (!issue_done) begin
                        state <= (w_cnt != 2'd0) ? SUBMIT : READ_REQUEST;
                    end else begin
                        state <= WAIT_OUTPUT;
                    end
                end
            endcase
        end
    end
endmodule

`default_nettype wire
