`default_nettype none

/*
============================================================================
bnn_sim_data_memory (支持可配拟真 DDR 行为的 64-bit AXI4 Slave BFM)
----------------------------------------------------------------------------
默认处于 ideal（理想零延迟全双工）模式，保持对既有回归测试 100% 兼容；
支持通过运行时 Verilator plusargs 启用预设档位或微调单项 DDR 参数（单项参数
优先级高于预设档位）：

预设档位：
  +ddr_profile=ideal          默认理想基线（全 0 延迟、全双工、无带宽节流）
  +ddr_profile=ddr4_zu3eg     参考 ZU3EG 64-bit PS DDR4 @ 200MHz 经验档位
                              (rd_lat=22, wr_b_lat=14, rd/wr_out=8, banks=16,
                               row=4096B, miss=+16, bw=85%, turn=6, shared=1)

可选单项覆盖参数：
  +rd_latency=<cyc>           基准/Row-Hit 读首字延迟 AR -> 首拍 R（默认 0）
  +wr_b_latency=<cyc>         写响应延迟 WLAST -> BVALID（默认 0）
  +rd_max_out=<1..16>         最大在途读突发数（默认 MAX_OUTSTANDING=8）
  +wr_max_out=<1..16>         最大在途写突发数（默认 MAX_OUTSTANDING=8）
  +ddr_banks=<0..16>          Bank 数量（0=关闭 Row Buffer 模型，默认 0）
  +ddr_row_bytes=<bytes>      单页/行字节数（默认 4096，需 >= BEAT_BYTES）
  +ddr_row_miss_penalty=<cyc> Row Miss / Conflict 附加延迟拍数（默认 0）
  +ddr_bw_pct=<1..100>        共享数据总线有效带宽占比（%，默认 100）
  +ddr_turnaround=<cyc>       读<->写总线换向间隔 tRTW/tWTR（默认 0）
  +ddr_shared_bus=<0|1>       半双工共享 R/W 总线（bw<100 或 turn>0 时自动开启）
  +ddr_stats=<0|1>            仿真结束时打印 DDR 访存统计摘要（默认 0）
============================================================================
*/
module bnn_sim_data_memory #(
    parameter int unsigned C_M_AXI_ID_WIDTH     = 8,
    parameter int unsigned C_M_AXI_ADDR_WIDTH   = 32,
    parameter int unsigned C_M_AXI_DATA_WIDTH   = 64,
    parameter int unsigned C_M_AXI_AWUSER_WIDTH = 1,
    parameter int unsigned C_M_AXI_ARUSER_WIDTH = 1,
    parameter int unsigned C_M_AXI_WUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_RUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_BUSER_WIDTH  = 1,
    parameter int unsigned MAX_OUTSTANDING      = 8,
    parameter int unsigned RD_LATENCY_CYCLES    = 0,
    parameter int unsigned WR_B_LATENCY_CYCLES  = 0
) (
    input  wire                                  clock,
    input  wire                                  reset,

    input  wire                                  m_axi_gmem_AWVALID,
    output wire                                  m_axi_gmem_AWREADY,
    input  wire [C_M_AXI_ADDR_WIDTH-1:0]         m_axi_gmem_AWADDR,
    input  wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_AWID,
    input  wire [C_M_AXI_AWUSER_WIDTH-1:0]       m_axi_gmem_AWUSER,
    input  wire [7:0]                            m_axi_gmem_AWLEN,
    input  wire [2:0]                            m_axi_gmem_AWSIZE,
    input  wire [1:0]                            m_axi_gmem_AWBURST,
    input  wire [1:0]                            m_axi_gmem_AWLOCK,
    input  wire [3:0]                            m_axi_gmem_AWCACHE,
    input  wire [2:0]                            m_axi_gmem_AWPROT,
    input  wire [3:0]                            m_axi_gmem_AWQOS,
    input  wire [3:0]                            m_axi_gmem_AWREGION,

    input  wire                                  m_axi_gmem_WVALID,
    output wire                                  m_axi_gmem_WREADY,
    input  wire [C_M_AXI_DATA_WIDTH-1:0]         m_axi_gmem_WDATA,
    input  wire [(C_M_AXI_DATA_WIDTH/8)-1:0]     m_axi_gmem_WSTRB,
    input  wire                                  m_axi_gmem_WLAST,
    input  wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_WID,
    input  wire [C_M_AXI_WUSER_WIDTH-1:0]        m_axi_gmem_WUSER,

    output wire                                  m_axi_gmem_BVALID,
    input  wire                                  m_axi_gmem_BREADY,
    output wire [1:0]                            m_axi_gmem_BRESP,
    output wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_BID,
    output wire [C_M_AXI_BUSER_WIDTH-1:0]        m_axi_gmem_BUSER,

    input  wire                                  m_axi_gmem_ARVALID,
    output wire                                  m_axi_gmem_ARREADY,
    input  wire [C_M_AXI_ADDR_WIDTH-1:0]         m_axi_gmem_ARADDR,
    input  wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_ARID,
    input  wire [C_M_AXI_ARUSER_WIDTH-1:0]       m_axi_gmem_ARUSER,
    input  wire [7:0]                            m_axi_gmem_ARLEN,
    input  wire [2:0]                            m_axi_gmem_ARSIZE,
    input  wire [1:0]                            m_axi_gmem_ARBURST,
    input  wire [1:0]                            m_axi_gmem_ARLOCK,
    input  wire [3:0]                            m_axi_gmem_ARCACHE,
    input  wire [2:0]                            m_axi_gmem_ARPROT,
    input  wire [3:0]                            m_axi_gmem_ARQOS,
    input  wire [3:0]                            m_axi_gmem_ARREGION,

    output wire                                  m_axi_gmem_RVALID,
    input  wire                                  m_axi_gmem_RREADY,
    output wire [C_M_AXI_DATA_WIDTH-1:0]         m_axi_gmem_RDATA,
    output wire [1:0]                            m_axi_gmem_RRESP,
    output wire                                  m_axi_gmem_RLAST,
    output wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_RID,
    output wire [C_M_AXI_RUSER_WIDTH-1:0]        m_axi_gmem_RUSER,

    output wire                                  rd_busy,
    output wire                                  wr_busy
);
    import "DPI-C" function int data_read_burst(
        input  longint unsigned address,
        input  int unsigned     bytes,
        input  int unsigned     beat_bytes,
        output byte unsigned    resp,
        output int unsigned     err_beat
    );
    import "DPI-C" function longint unsigned data_read_word(
        input int          slot,
        input int unsigned word_idx
    );
    import "DPI-C" function void data_write_word(
        input int unsigned     word_idx,
        input longint unsigned data,
        input byte unsigned    strobe
    );
    import "DPI-C" function byte unsigned data_write_commit(
        input longint unsigned address,
        input int unsigned     bytes,
        input int unsigned     beat_bytes
    );

    localparam int unsigned BEAT_BYTES = C_M_AXI_DATA_WIDTH / 8;
    localparam int unsigned WORDS64    = C_M_AXI_DATA_WIDTH / 64;
    localparam logic [2:0]  EXP_SIZE   = 3'($clog2(BEAT_BYTES));
    localparam int unsigned Q_CAP      = (MAX_OUTSTANDING >= 16) ? MAX_OUTSTANDING : 16;
    localparam int unsigned Q_PTR_W    = $clog2(Q_CAP);
    localparam int unsigned Q_CNT_W    = $clog2(Q_CAP + 1);
    localparam int unsigned MAX_BANKS  = 16;
    localparam int unsigned BANK_IDX_W = $clog2(MAX_BANKS);

    // ------------------------------------------------------------------------
    // 运行时可配参数解析（预设档位 -> 单项覆盖）
    // ------------------------------------------------------------------------
    string       ddr_profile_str;
    int unsigned rd_latency_cfg;
    int unsigned wr_b_latency_cfg;
    int unsigned rd_max_out_cfg;
    int unsigned wr_max_out_cfg;
    int unsigned ddr_banks_cfg;
    int unsigned ddr_row_bytes_cfg;
    int unsigned ddr_row_miss_penalty_cfg;
    int unsigned ddr_bw_pct_cfg;
    int unsigned ddr_turnaround_cfg;
    int unsigned ddr_shared_bus_cfg;
    int unsigned ddr_stats_cfg;

    initial begin
        int unsigned shared_bus_override;
        bit          has_shared_bus_override;

        // 默认 ideal 档位
        ddr_profile_str          = "ideal";
        rd_latency_cfg           = RD_LATENCY_CYCLES;
        wr_b_latency_cfg         = WR_B_LATENCY_CYCLES;
        rd_max_out_cfg           = MAX_OUTSTANDING;
        wr_max_out_cfg           = MAX_OUTSTANDING;
        ddr_banks_cfg            = 0;
        ddr_row_bytes_cfg        = 4096;
        ddr_row_miss_penalty_cfg = 0;
        ddr_bw_pct_cfg           = 100;
        ddr_turnaround_cfg       = 0;
        ddr_shared_bus_cfg       = 0;
        ddr_stats_cfg            = 0;

        if ($value$plusargs("ddr_profile=%s", ddr_profile_str)) begin
            if (ddr_profile_str == "ideal") begin
                // 保持默认理想参数
            end else if (ddr_profile_str == "ddr4_zu3eg") begin
                rd_latency_cfg           = 22;
                wr_b_latency_cfg         = 14;
                rd_max_out_cfg           = 8;
                wr_max_out_cfg           = 8;
                ddr_banks_cfg            = 16;
                ddr_row_bytes_cfg        = 4096;
                ddr_row_miss_penalty_cfg = 16;
                ddr_bw_pct_cfg           = 85;
                ddr_turnaround_cfg       = 6;
                ddr_shared_bus_cfg       = 1;
            end else begin
                $fatal(1, "bnn_sim_data_memory: unknown +ddr_profile=%s (expected ideal or ddr4_zu3eg)",
                       ddr_profile_str);
            end
        end

        // 单项覆盖参数
        void'($value$plusargs("rd_latency=%d", rd_latency_cfg));
        void'($value$plusargs("wr_b_latency=%d", wr_b_latency_cfg));
        void'($value$plusargs("rd_max_out=%d", rd_max_out_cfg));
        void'($value$plusargs("wr_max_out=%d", wr_max_out_cfg));
        void'($value$plusargs("ddr_banks=%d", ddr_banks_cfg));
        void'($value$plusargs("ddr_row_bytes=%d", ddr_row_bytes_cfg));
        void'($value$plusargs("ddr_row_miss_penalty=%d", ddr_row_miss_penalty_cfg));
        void'($value$plusargs("ddr_bw_pct=%d", ddr_bw_pct_cfg));
        void'($value$plusargs("ddr_turnaround=%d", ddr_turnaround_cfg));
        void'($value$plusargs("ddr_stats=%d", ddr_stats_cfg));

        shared_bus_override     = 0;
        has_shared_bus_override = ($value$plusargs("ddr_shared_bus=%d", shared_bus_override) != 0);

        // 参数合法性与范围钳位
        if (rd_max_out_cfg < 1)      rd_max_out_cfg = 1;
        if (rd_max_out_cfg > Q_CAP)  rd_max_out_cfg = Q_CAP;
        if (wr_max_out_cfg < 1)      wr_max_out_cfg = 1;
        if (wr_max_out_cfg > Q_CAP)  wr_max_out_cfg = Q_CAP;
        if (ddr_banks_cfg > MAX_BANKS) ddr_banks_cfg = MAX_BANKS;
        if (ddr_row_bytes_cfg < BEAT_BYTES) ddr_row_bytes_cfg = BEAT_BYTES;
        if (ddr_bw_pct_cfg < 1)      ddr_bw_pct_cfg = 1;
        if (ddr_bw_pct_cfg > 100)    ddr_bw_pct_cfg = 100;

        if (has_shared_bus_override) begin
            ddr_shared_bus_cfg = (shared_bus_override != 0) ? 1 : 0;
        end else if ((ddr_bw_pct_cfg < 100) || (ddr_turnaround_cfg > 0)) begin
            ddr_shared_bus_cfg = 1;
        end
    end

    wire shared_bus_en = (ddr_shared_bus_cfg != 0);

    // ------------------------------------------------------------------------
    // 时钟周期计数
    // ------------------------------------------------------------------------
    logic [63:0] sim_cycle;

    // ------------------------------------------------------------------------
    // Bank / Row Buffer 状态表（读/写共享）
    // ------------------------------------------------------------------------
    logic        bank_open [0:MAX_BANKS-1];
    logic [63:0] bank_row  [0:MAX_BANKS-1];

    // ------------------------------------------------------------------------
    // 共享 DQ 总线状态（半双工仲裁、带宽令牌桶、R<->W 换向）
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {BUS_IDLE = 2'd0, BUS_RD = 2'd1, BUS_WR = 2'd2} bus_mode_t;
    typedef enum logic [1:0] {DIR_NONE = 2'd0, DIR_RD = 2'd1, DIR_WR = 2'd2} bus_dir_t;

    bus_mode_t   bus_mode;
    bus_dir_t    bus_last_dir;
    logic [63:0] bus_last_cycle;
    logic [15:0] bw_credit;

    // ------------------------------------------------------------------------
    // 读通道：Outstanding AR 队列 + R 流式输出（支持逐拍 RRESP 错误注入）
    // ------------------------------------------------------------------------
    int                          ar_q_slot        [0:Q_CAP-1];
    logic [8:0]                  ar_q_beats       [0:Q_CAP-1];
    logic [C_M_AXI_ID_WIDTH-1:0] ar_q_id          [0:Q_CAP-1];
    logic [1:0]                  ar_q_resp        [0:Q_CAP-1];
    logic [8:0]                  ar_q_err_beat    [0:Q_CAP-1];
    logic [63:0]                 ar_q_ready_cycle [0:Q_CAP-1];
    logic [63:0]                 ar_q_issue_cycle [0:Q_CAP-1];
    logic [Q_PTR_W-1:0]          ar_q_wptr;
    logic [Q_PTR_W-1:0]          ar_q_rptr;
    logic [Q_CNT_W-1:0]          ar_q_cnt;

    typedef enum logic {RD_IDLE = 1'b0, RD_STREAM = 1'b1} rd_state_t;

    rd_state_t                     rd_state;
    int                            rd_slot_reg;
    logic [8:0]                    rd_beat_idx;
    logic [8:0]                    rd_remaining;
    logic [1:0]                    rd_resp_cfg_reg;
    logic [8:0]                    rd_err_beat_reg;
    logic [C_M_AXI_ID_WIDTH-1:0]   rd_id_reg;
    logic [63:0]                   rd_cur_ar_cycle;
    logic                          rd_first_pending;
    logic                          r_valid_reg;
    logic [C_M_AXI_DATA_WIDTH-1:0] r_data_reg;
    logic [1:0]                    r_resp_reg;
    logic                          r_last_reg;

    // ------------------------------------------------------------------------
    // 写通道：多笔 Outstanding AW 队列 + W 突发缓冲 + B 响应延迟队列
    // ------------------------------------------------------------------------
    logic [63:0]                 aw_q_addr     [0:Q_CAP-1];
    logic [8:0]                  aw_q_beats    [0:Q_CAP-1];
    logic [C_M_AXI_ID_WIDTH-1:0] aw_q_id       [0:Q_CAP-1];
    logic                        aw_q_row_miss [0:Q_CAP-1];
    logic [Q_PTR_W-1:0]          aw_q_wptr;
    logic [Q_PTR_W-1:0]          aw_q_rptr;
    logic [Q_CNT_W-1:0]          aw_q_cnt;

    logic                        wr_active;
    logic [63:0]                 wr_base_addr;
    logic [8:0]                  wr_total_beats;
    logic [8:0]                  wr_beat_idx;
    logic [8:0]                  wr_remaining;
    logic [C_M_AXI_ID_WIDTH-1:0] wr_id_reg;
    logic                        wr_row_miss_reg;

    logic [C_M_AXI_ID_WIDTH-1:0] b_q_id          [0:Q_CAP-1];
    logic [1:0]                  b_q_resp        [0:Q_CAP-1];
    logic [63:0]                 b_q_ready_cycle [0:Q_CAP-1];
    logic [63:0]                 b_q_wlast_cycle [0:Q_CAP-1];
    logic [Q_PTR_W-1:0]          b_q_wptr;
    logic [Q_PTR_W-1:0]          b_q_rptr;
    logic [Q_CNT_W-1:0]          b_q_cnt;

    logic                        b_valid_reg;
    logic [C_M_AXI_ID_WIDTH-1:0] b_id_reg;
    logic [1:0]                  b_resp_reg;
    logic [63:0]                 b_cur_wlast_cycle;

    // ------------------------------------------------------------------------
    // DDR 统计计数器（供 +ddr_stats=1 打印）
    // ------------------------------------------------------------------------
    logic [63:0] stat_ar_bursts;
    logic [63:0] stat_rd_beats;
    logic [63:0] stat_aw_bursts;
    logic [63:0] stat_wr_beats;
    logic [63:0] stat_row_hits;
    logic [63:0] stat_row_misses;
    logic [63:0] stat_turnarounds;
    logic [63:0] stat_bw_stall_cycles;
    logic [63:0] stat_active_cycles;
    logic [63:0] stat_rd_lat_cnt;
    logic [63:0] stat_rd_lat_min;
    logic [63:0] stat_rd_lat_max;
    logic [63:0] stat_rd_lat_sum;
    logic [63:0] stat_wr_b_lat_cnt;
    logic [63:0] stat_wr_b_lat_min;
    logic [63:0] stat_wr_b_lat_max;
    logic [63:0] stat_wr_b_lat_sum;

    // ------------------------------------------------------------------------
    // 组合握手与总线授权信号（确保 WREADY/RVALID 零组合环路）
    // ------------------------------------------------------------------------
    wire ar_q_empty = (ar_q_cnt == '0);
    wire aw_q_empty = (aw_q_cnt == '0);
    wire b_q_empty  = (b_q_cnt  == '0);

    wire [Q_CNT_W:0] rd_inflight = {1'b0, ar_q_cnt} + {{Q_CNT_W{1'b0}}, (rd_state == RD_STREAM)};
    wire [Q_CNT_W:0] wr_inflight = {1'b0, aw_q_cnt} + {{Q_CNT_W{1'b0}}, wr_active}
                                 + {1'b0, b_q_cnt}  + {{Q_CNT_W{1'b0}}, b_valid_reg};

    wire bw_ok      = !shared_bus_en || (bw_credit >= 16'd100);
    wire rd_turn_ok = !shared_bus_en || (bus_last_dir != DIR_WR)
                      || (sim_cycle >= (bus_last_cycle + 64'(ddr_turnaround_cfg) + 64'd1));
    wire wr_turn_ok = !shared_bus_en || (bus_last_dir != DIR_RD)
                      || (sim_cycle >= (bus_last_cycle + 64'(ddr_turnaround_cfg) + 64'd1));

    wire rd_bus_grant = !shared_bus_en
                        || (((bus_mode == BUS_RD) || (bus_mode == BUS_IDLE)) && bw_ok && rd_turn_ok);
    wire wr_bus_grant = !shared_bus_en
                        || ((bus_mode == BUS_WR) && bw_ok && wr_turn_ok);

    assign m_axi_gmem_ARREADY = !reset && (32'(rd_inflight) < rd_max_out_cfg);
    assign m_axi_gmem_RVALID  = !reset && r_valid_reg;
    assign m_axi_gmem_RDATA   = reset ? '0 : r_data_reg;
    assign m_axi_gmem_RRESP   = reset ? 2'b00 : r_resp_reg;
    assign m_axi_gmem_RLAST   = !reset && r_last_reg;
    assign m_axi_gmem_RID     = rd_id_reg;
    assign m_axi_gmem_RUSER   = '0;
    assign rd_busy            = !reset && ((rd_state != RD_IDLE) || !ar_q_empty || r_valid_reg);

    assign m_axi_gmem_AWREADY = !reset && (32'(wr_inflight) < wr_max_out_cfg);
    assign m_axi_gmem_WREADY  = !reset && wr_active && wr_bus_grant;
    assign m_axi_gmem_BVALID  = !reset && b_valid_reg;
    assign m_axi_gmem_BRESP   = reset ? 2'b00 : b_resp_reg;
    assign m_axi_gmem_BID     = b_id_reg;
    assign m_axi_gmem_BUSER   = '0;
    assign wr_busy            = !reset && (wr_active || !aw_q_empty || !b_q_empty || b_valid_reg);

    wire ar_fire     = m_axi_gmem_ARVALID && m_axi_gmem_ARREADY;
    wire r_fire      = r_valid_reg && m_axi_gmem_RREADY;
    wire aw_fire     = m_axi_gmem_AWVALID && m_axi_gmem_AWREADY;
    wire w_fire      = m_axi_gmem_WVALID && m_axi_gmem_WREADY;
    wire w_last_fire = w_fire && (wr_remaining == 9'd1);
    wire b_fire      = b_valid_reg && m_axi_gmem_BREADY;

    // ------------------------------------------------------------------------
    // Bank / Row 命中判定（支持同拍 AR + AW 的顺序一致性）
    // ------------------------------------------------------------------------
    logic [BANK_IDX_W-1:0] ar_bank_idx;
    logic [63:0]           ar_row_tag;
    logic                  ar_row_hit;
    logic                  ar_row_miss;
    int unsigned           ar_total_lat;

    logic [BANK_IDX_W-1:0] aw_bank_idx;
    logic [63:0]           aw_row_tag;
    logic                  aw_row_hit;
    logic                  aw_row_miss;

    always_comb begin
        logic [63:0] ar_page;
        logic [63:0] aw_page;
        logic        aw_seen_open;
        logic [63:0] aw_seen_row;

        ar_page      = 64'd0;
        aw_page      = 64'd0;
        aw_seen_open = 1'b0;
        aw_seen_row  = 64'd0;

        ar_bank_idx  = '0;
        ar_row_tag   = 64'd0;
        ar_row_hit   = 1'b0;
        ar_row_miss  = 1'b0;
        ar_total_lat = rd_latency_cfg;

        aw_bank_idx  = '0;
        aw_row_tag   = 64'd0;
        aw_row_hit   = 1'b0;
        aw_row_miss  = 1'b0;

        if (ddr_banks_cfg > 0) begin
            ar_page     = 64'(m_axi_gmem_ARADDR) / 64'(ddr_row_bytes_cfg);
            ar_bank_idx = BANK_IDX_W'(ar_page % 64'(ddr_banks_cfg));
            ar_row_tag  = ar_page / 64'(ddr_banks_cfg);
            ar_row_hit  = bank_open[ar_bank_idx] && (bank_row[ar_bank_idx] == ar_row_tag);
            ar_row_miss = !ar_row_hit;
            if (ar_row_miss) begin
                ar_total_lat = rd_latency_cfg + ddr_row_miss_penalty_cfg;
            end

            aw_page     = 64'(m_axi_gmem_AWADDR) / 64'(ddr_row_bytes_cfg);
            aw_bank_idx = BANK_IDX_W'(aw_page % 64'(ddr_banks_cfg));
            aw_row_tag  = aw_page / 64'(ddr_banks_cfg);
            if (ar_fire && (aw_bank_idx == ar_bank_idx)) begin
                aw_seen_open = 1'b1;
                aw_seen_row  = ar_row_tag;
            end else begin
                aw_seen_open = bank_open[aw_bank_idx];
                aw_seen_row  = bank_row[aw_bank_idx];
            end
            aw_row_hit  = aw_seen_open && (aw_seen_row == aw_row_tag);
            aw_row_miss = !aw_row_hit;
        end
    end

    // 读队列调度判定
    wire head_due       = !ar_q_empty && (sim_cycle >= ar_q_ready_cycle[ar_q_rptr]);
    wire rd_yield_to_wr = shared_bus_en && (wr_active || !aw_q_empty || aw_fire);
    wire rd_can_bypass  = (rd_state == RD_IDLE) && ar_q_empty && ar_fire
                          && (ar_total_lat <= 32'd1) && rd_bus_grant;
    wire rd_burst_done  = (rd_state == RD_STREAM) && r_fire && (rd_remaining == 9'd1);
    wire start_next_burst = (((rd_state == RD_IDLE) && !rd_can_bypass && head_due)
                             || (rd_burst_done && head_due && !rd_yield_to_wr))
                            && rd_bus_grant;
    wire rd_continue_now  = (rd_state == RD_STREAM) && rd_bus_grant
                            && ((!r_valid_reg) || (r_fire && (rd_remaining > 9'd1)));
    wire rd_beat_issued   = rd_can_bypass || start_next_burst || rd_continue_now;

    // 写突发调度判定
    wire aw_can_bypass = aw_fire && (!wr_active || (w_last_fire && aw_q_empty));
    wire aw_q_push     = aw_fire && !aw_can_bypass;
    wire aw_q_pop      = w_last_fire && !aw_q_empty;

    // B 响应调度判定
    wire int unsigned wr_total_b_lat = wr_b_latency_cfg
                                       + (wr_row_miss_reg ? ddr_row_miss_penalty_cfg : 32'd0);
    wire b_can_bypass = w_last_fire && b_q_empty && (!b_valid_reg || b_fire)
                        && (wr_total_b_lat <= 32'd1);
    wire b_q_push     = w_last_fire && !b_can_bypass;
    wire b_q_due      = !b_q_empty && (sim_cycle >= b_q_ready_cycle[b_q_rptr]);
    wire b_q_pop      = b_q_due && (!b_valid_reg || b_fire);

    // 读/写总线下拍活跃度估计（供共享总线仲裁与反压统计）
    wire rd_has_more = ((rd_state == RD_STREAM)
                        && (!r_valid_reg || (r_fire && (rd_remaining > 9'd1))))
                       || head_due;
    wire rd_master_stalled  = (rd_state == RD_STREAM) && r_valid_reg && !m_axi_gmem_RREADY;
    wire wr_master_stalled  = wr_active && !m_axi_gmem_WVALID;
    wire wr_will_be_active  = (wr_active && !w_last_fire) || aw_fire || (w_last_fire && !aw_q_empty);
    wire rd_bw_blocked      = shared_bus_en && ((bus_mode == BUS_RD) || (bus_mode == BUS_IDLE))
                              && rd_has_more && rd_turn_ok && !bw_ok;
    wire wr_bw_blocked      = shared_bus_en && (bus_mode == BUS_WR)
                              && wr_active && m_axi_gmem_WVALID && wr_turn_ok && !bw_ok;

    task automatic present_axi_read(
        input int         slot,
        input logic [8:0] beat_idx,
        input logic [1:0] burst_resp,
        input logic [8:0] err_beat,
        input logic       last
    );
        logic [C_M_AXI_DATA_WIDTH-1:0] packed_data;
        for (int w = 0; w < WORDS64; w++)
            packed_data[64*w +: 64] = 64'(data_read_word(slot, 32'(beat_idx) * WORDS64 + 32'(w)));
        r_data_reg  <= packed_data;
        r_resp_reg  <= (burst_resp != 2'b00 && beat_idx >= err_beat) ? burst_resp : 2'b00;
        r_last_reg  <= last;
        r_valid_reg <= 1'b1;
    endtask

    // ------------------------------------------------------------------------
    // 主时序逻辑
    // ------------------------------------------------------------------------
    always_ff @(posedge clock) begin
        if (reset) begin
            sim_cycle         <= 64'd0;

            for (int b = 0; b < MAX_BANKS; b++) begin
                bank_open[b]  <= 1'b0;
                bank_row[b]   <= 64'd0;
            end

            bus_mode          <= BUS_IDLE;
            bus_last_dir      <= DIR_NONE;
            bus_last_cycle    <= 64'd0;
            bw_credit         <= 16'd100;

            ar_q_wptr         <= '0;
            ar_q_rptr         <= '0;
            ar_q_cnt          <= '0;
            rd_state          <= RD_IDLE;
            rd_slot_reg       <= 0;
            rd_beat_idx       <= 9'd0;
            rd_remaining      <= 9'd0;
            rd_resp_cfg_reg   <= 2'b00;
            rd_err_beat_reg   <= 9'd0;
            rd_id_reg         <= '0;
            rd_cur_ar_cycle   <= 64'd0;
            rd_first_pending  <= 1'b0;
            r_valid_reg       <= 1'b0;
            r_data_reg        <= '0;
            r_resp_reg        <= 2'b00;
            r_last_reg        <= 1'b0;

            aw_q_wptr         <= '0;
            aw_q_rptr         <= '0;
            aw_q_cnt          <= '0;
            wr_active         <= 1'b0;
            wr_base_addr      <= 64'd0;
            wr_total_beats    <= 9'd0;
            wr_beat_idx       <= 9'd0;
            wr_remaining      <= 9'd0;
            wr_id_reg         <= '0;
            wr_row_miss_reg   <= 1'b0;

            b_q_wptr          <= '0;
            b_q_rptr          <= '0;
            b_q_cnt           <= '0;
            b_valid_reg       <= 1'b0;
            b_id_reg          <= '0;
            b_resp_reg        <= 2'b00;
            b_cur_wlast_cycle <= 64'd0;

            stat_ar_bursts       <= 64'd0;
            stat_rd_beats        <= 64'd0;
            stat_aw_bursts       <= 64'd0;
            stat_wr_beats        <= 64'd0;
            stat_row_hits        <= 64'd0;
            stat_row_misses      <= 64'd0;
            stat_turnarounds     <= 64'd0;
            stat_bw_stall_cycles <= 64'd0;
            stat_active_cycles   <= 64'd0;
            stat_rd_lat_cnt      <= 64'd0;
            stat_rd_lat_min      <= 64'hFFFF_FFFF_FFFF_FFFF;
            stat_rd_lat_max      <= 64'd0;
            stat_rd_lat_sum      <= 64'd0;
            stat_wr_b_lat_cnt    <= 64'd0;
            stat_wr_b_lat_min    <= 64'hFFFF_FFFF_FFFF_FFFF;
            stat_wr_b_lat_max    <= 64'd0;
            stat_wr_b_lat_sum    <= 64'd0;
        end else begin
            int         ar_slot_now;
            logic [1:0] ar_resp_now;
            logic [8:0] ar_err_beat_now;
            logic [1:0] w_commit_resp;

            ar_slot_now     = 0;
            ar_resp_now     = 2'b00;
            ar_err_beat_now = 9'd0;
            w_commit_resp   = 2'b00;

            sim_cycle <= sim_cycle + 64'd1;

            if (rd_busy || wr_busy) begin
                stat_active_cycles <= stat_active_cycles + 64'd1;
            end
            if (rd_bw_blocked || wr_bw_blocked) begin
                stat_bw_stall_cycles <= stat_bw_stall_cycles + 64'd1;
            end

            // ----------------------------------------------------------------
            // 1. Bank / Row Buffer 更新与命中率统计
            // ----------------------------------------------------------------
            if (ddr_banks_cfg > 0) begin
                logic [63:0] hits_add;
                logic [63:0] misses_add;
                hits_add   = 64'd0;
                misses_add = 64'd0;

                if (ar_fire) begin
                    bank_open[ar_bank_idx] <= 1'b1;
                    bank_row[ar_bank_idx]  <= ar_row_tag;
                    if (ar_row_hit) hits_add   = hits_add   + 64'd1;
                    else            misses_add = misses_add + 64'd1;
                end
                if (aw_fire) begin
                    bank_open[aw_bank_idx] <= 1'b1;
                    bank_row[aw_bank_idx]  <= aw_row_tag;
                    if (aw_row_hit) hits_add   = hits_add   + 64'd1;
                    else            misses_add = misses_add + 64'd1;
                end
                stat_row_hits   <= stat_row_hits   + hits_add;
                stat_row_misses <= stat_row_misses + misses_add;
            end

            // ----------------------------------------------------------------
            // 2. 读通道：AR 入队、合法性检查与突发读 DPI 获取
            // ----------------------------------------------------------------
            if (ar_fire) begin
                logic [63:0]  req_beats;
                logic [63:0]  req_bytes;
                logic [63:0]  ready_cyc;
                byte unsigned ar_resp_byte;
                int unsigned  ar_err_beat_u32;

                req_beats = 64'(m_axi_gmem_ARLEN) + 64'd1;
                req_bytes = req_beats * 64'(BEAT_BYTES);
                if (m_axi_gmem_ARBURST != 2'b01)
                    $fatal(1, "AXI ARBURST must be INCR (2'b01)");
                if (m_axi_gmem_ARSIZE != EXP_SIZE)
                    $fatal(1, "AXI ARSIZE does not match bus data width");
                if ((64'(m_axi_gmem_ARADDR) % 64'(BEAT_BYTES)) != 64'd0)
                    $fatal(1, "AXI ARADDR is not beat aligned");
                if ((64'(m_axi_gmem_ARADDR[11:0]) + req_bytes) > 64'd4096)
                    $fatal(1, "AXI read burst crosses 4KiB boundary");

                stat_ar_bursts <= stat_ar_bursts + 64'd1;
                ar_resp_byte    = 8'd0;
                ar_err_beat_u32 = 32'd0;
                ar_slot_now     = data_read_burst(
                    64'(m_axi_gmem_ARADDR),
                    32'(req_bytes),
                    BEAT_BYTES,
                    ar_resp_byte,
                    ar_err_beat_u32
                );
                ar_resp_now     = ar_resp_byte[1:0];
                ar_err_beat_now = (ar_err_beat_u32 > 32'd256) ? 9'd256 : 9'(ar_err_beat_u32);

                if (!rd_can_bypass) begin
                    ready_cyc = (ar_total_lat <= 32'd1)
                                ? sim_cycle
                                : (sim_cycle + 64'(ar_total_lat - 32'd1));
                    ar_q_slot[ar_q_wptr]        <= ar_slot_now;
                    ar_q_beats[ar_q_wptr]       <= 9'(req_beats);
                    ar_q_id[ar_q_wptr]          <= m_axi_gmem_ARID;
                    ar_q_resp[ar_q_wptr]        <= ar_resp_now;
                    ar_q_err_beat[ar_q_wptr]    <= ar_err_beat_now;
                    ar_q_ready_cycle[ar_q_wptr] <= ready_cyc;
                    ar_q_issue_cycle[ar_q_wptr] <= sim_cycle;
                    ar_q_wptr                   <= ar_q_wptr + Q_PTR_W'(1);
                end
            end

            if (start_next_burst) begin
                ar_q_rptr <= ar_q_rptr + Q_PTR_W'(1);
            end

            case ({ar_fire && !rd_can_bypass, start_next_burst})
                2'b10:   ar_q_cnt <= ar_q_cnt + Q_CNT_W'(1);
                2'b01:   ar_q_cnt <= ar_q_cnt - Q_CNT_W'(1);
                default: ;
            endcase

            // R 握手统计（AR -> 首拍 R 延迟）
            if (r_fire) begin
                stat_rd_beats <= stat_rd_beats + 64'd1;
                if (rd_first_pending) begin
                    logic [63:0] rlat;
                    rlat = sim_cycle - rd_cur_ar_cycle;
                    stat_rd_lat_cnt <= stat_rd_lat_cnt + 64'd1;
                    stat_rd_lat_sum <= stat_rd_lat_sum + rlat;
                    if (rlat < stat_rd_lat_min) stat_rd_lat_min <= rlat;
                    if (rlat > stat_rd_lat_max) stat_rd_lat_max <= rlat;
                    rd_first_pending <= 1'b0;
                end
            end

            // ----------------------------------------------------------------
            // 3. 读通道：R 数据流式发出（支持带宽节流停顿后无缝续传与逐拍 RRESP）
            // ----------------------------------------------------------------
            if (rd_can_bypass) begin
                rd_slot_reg      <= ar_slot_now;
                rd_beat_idx      <= 9'd0;
                rd_remaining     <= 9'(64'(m_axi_gmem_ARLEN) + 64'd1);
                rd_resp_cfg_reg  <= ar_resp_now;
                rd_err_beat_reg  <= ar_err_beat_now;
                rd_id_reg        <= m_axi_gmem_ARID;
                rd_cur_ar_cycle  <= sim_cycle;
                rd_first_pending <= 1'b1;
                present_axi_read(ar_slot_now, 9'd0, ar_resp_now, ar_err_beat_now,
                                 m_axi_gmem_ARLEN == 8'd0);
                rd_state         <= RD_STREAM;
            end else if (start_next_burst) begin
                rd_slot_reg      <= ar_q_slot[ar_q_rptr];
                rd_beat_idx      <= 9'd0;
                rd_remaining     <= ar_q_beats[ar_q_rptr];
                rd_resp_cfg_reg  <= ar_q_resp[ar_q_rptr];
                rd_err_beat_reg  <= ar_q_err_beat[ar_q_rptr];
                rd_id_reg        <= ar_q_id[ar_q_rptr];
                rd_cur_ar_cycle  <= ar_q_issue_cycle[ar_q_rptr];
                rd_first_pending <= 1'b1;
                present_axi_read(ar_q_slot[ar_q_rptr], 9'd0, ar_q_resp[ar_q_rptr],
                                 ar_q_err_beat[ar_q_rptr], ar_q_beats[ar_q_rptr] == 9'd1);
                rd_state         <= RD_STREAM;
            end else if ((rd_state == RD_STREAM) && !r_valid_reg) begin
                if (rd_bus_grant) begin
                    present_axi_read(rd_slot_reg, rd_beat_idx, rd_resp_cfg_reg,
                                     rd_err_beat_reg, rd_remaining == 9'd1);
                end
            end else if ((rd_state == RD_STREAM) && r_fire) begin
                if (rd_remaining == 9'd1) begin
                    r_valid_reg  <= 1'b0;
                    r_resp_reg   <= 2'b00;
                    r_last_reg   <= 1'b0;
                    rd_remaining <= 9'd0;
                    rd_state     <= RD_IDLE;
                end else begin
                    logic [8:0] next_beat;
                    next_beat     = rd_beat_idx + 9'd1;
                    rd_beat_idx  <= next_beat;
                    rd_remaining <= rd_remaining - 9'd1;
                    if (rd_bus_grant) begin
                        present_axi_read(rd_slot_reg, next_beat, rd_resp_cfg_reg,
                                         rd_err_beat_reg, rd_remaining == 9'd2);
                    end else begin
                        r_valid_reg <= 1'b0;
                        r_resp_reg  <= 2'b00;
                        r_last_reg  <= 1'b0;
                    end
                end
            end

            // ----------------------------------------------------------------
            // 4. 写通道：AW 入队、W 突发接收、WLAST 突发提交与多笔 Outstanding 衔接
            // ----------------------------------------------------------------
            if (aw_fire) begin
                logic [63:0] req_beats;
                logic [63:0] req_bytes;
                req_beats = 64'(m_axi_gmem_AWLEN) + 64'd1;
                req_bytes = req_beats * 64'(BEAT_BYTES);
                if (m_axi_gmem_AWBURST != 2'b01)
                    $fatal(1, "AXI AWBURST must be INCR (2'b01)");
                if (m_axi_gmem_AWSIZE != EXP_SIZE)
                    $fatal(1, "AXI AWSIZE does not match bus data width");
                if ((64'(m_axi_gmem_AWADDR) % 64'(BEAT_BYTES)) != 64'd0)
                    $fatal(1, "AXI AWADDR is not beat aligned");
                if ((64'(m_axi_gmem_AWADDR[11:0]) + req_bytes) > 64'd4096)
                    $fatal(1, "AXI write burst crosses 4KiB boundary");

                stat_aw_bursts <= stat_aw_bursts + 64'd1;
                if (aw_q_push) begin
                    aw_q_addr[aw_q_wptr]     <= 64'(m_axi_gmem_AWADDR);
                    aw_q_beats[aw_q_wptr]    <= 9'(req_beats);
                    aw_q_id[aw_q_wptr]       <= m_axi_gmem_AWID;
                    aw_q_row_miss[aw_q_wptr] <= aw_row_miss;
                    aw_q_wptr                <= aw_q_wptr + Q_PTR_W'(1);
                end
            end

            if (aw_q_pop) begin
                aw_q_rptr <= aw_q_rptr + Q_PTR_W'(1);
            end

            case ({aw_q_push, aw_q_pop})
                2'b10:   aw_q_cnt <= aw_q_cnt + Q_CNT_W'(1);
                2'b01:   aw_q_cnt <= aw_q_cnt - Q_CNT_W'(1);
                default: ;
            endcase

            if (w_fire) begin
                if (m_axi_gmem_WLAST != (wr_remaining == 9'd1))
                    $fatal(1, "AXI WLAST disagrees with commanded AWLEN");
                for (int w = 0; w < WORDS64; w++)
                    data_write_word(32'(wr_beat_idx) * WORDS64 + 32'(w),
                                    m_axi_gmem_WDATA[64*w +: 64],
                                    8'(m_axi_gmem_WSTRB[8*w +: 8]));
                stat_wr_beats <= stat_wr_beats + 64'd1;
                if (wr_remaining == 9'd1) begin
                    byte unsigned bresp_byte;
                    bresp_byte = data_write_commit(
                        wr_base_addr,
                        32'(wr_total_beats) * BEAT_BYTES,
                        BEAT_BYTES
                    );
                    w_commit_resp = bresp_byte[1:0];
                end
            end

            if (aw_q_pop) begin
                wr_active       <= 1'b1;
                wr_base_addr    <= aw_q_addr[aw_q_rptr];
                wr_total_beats  <= aw_q_beats[aw_q_rptr];
                wr_beat_idx     <= 9'd0;
                wr_remaining    <= aw_q_beats[aw_q_rptr];
                wr_id_reg       <= aw_q_id[aw_q_rptr];
                wr_row_miss_reg <= aw_q_row_miss[aw_q_rptr];
            end else if (aw_can_bypass) begin
                wr_active       <= 1'b1;
                wr_base_addr    <= 64'(m_axi_gmem_AWADDR);
                wr_total_beats  <= 9'(64'(m_axi_gmem_AWLEN) + 64'd1);
                wr_beat_idx     <= 9'd0;
                wr_remaining    <= 9'(64'(m_axi_gmem_AWLEN) + 64'd1);
                wr_id_reg       <= m_axi_gmem_AWID;
                wr_row_miss_reg <= aw_row_miss;
            end else if (w_fire) begin
                if (wr_remaining == 9'd1) begin
                    wr_active       <= 1'b0;
                    wr_beat_idx     <= 9'd0;
                    wr_remaining    <= 9'd0;
                    wr_row_miss_reg <= 1'b0;
                end else begin
                    wr_beat_idx  <= wr_beat_idx + 9'd1;
                    wr_remaining <= wr_remaining - 9'd1;
                end
            end

            // ----------------------------------------------------------------
            // 5. 写响应通道：WLAST -> BVALID 延迟队列与统计
            // ----------------------------------------------------------------
            if (b_fire) begin
                logic [63:0] blat;
                blat = sim_cycle - b_cur_wlast_cycle;
                stat_wr_b_lat_cnt <= stat_wr_b_lat_cnt + 64'd1;
                stat_wr_b_lat_sum <= stat_wr_b_lat_sum + blat;
                if (blat < stat_wr_b_lat_min) stat_wr_b_lat_min <= blat;
                if (blat > stat_wr_b_lat_max) stat_wr_b_lat_max <= blat;
            end

            if (b_q_push) begin
                logic [63:0] b_ready_cyc;
                b_ready_cyc = (wr_total_b_lat <= 32'd1)
                              ? sim_cycle
                              : (sim_cycle + 64'(wr_total_b_lat - 32'd1));
                b_q_id[b_q_wptr]          <= wr_id_reg;
                b_q_resp[b_q_wptr]        <= w_commit_resp;
                b_q_ready_cycle[b_q_wptr] <= b_ready_cyc;
                b_q_wlast_cycle[b_q_wptr] <= sim_cycle;
                b_q_wptr                  <= b_q_wptr + Q_PTR_W'(1);
            end

            if (b_q_pop) begin
                b_q_rptr <= b_q_rptr + Q_PTR_W'(1);
            end

            case ({b_q_push, b_q_pop})
                2'b10:   b_q_cnt <= b_q_cnt + Q_CNT_W'(1);
                2'b01:   b_q_cnt <= b_q_cnt - Q_CNT_W'(1);
                default: ;
            endcase

            if (b_can_bypass) begin
                b_valid_reg       <= 1'b1;
                b_id_reg          <= wr_id_reg;
                b_resp_reg        <= w_commit_resp;
                b_cur_wlast_cycle <= sim_cycle;
            end else if (b_q_pop) begin
                b_valid_reg       <= 1'b1;
                b_id_reg          <= b_q_id[b_q_rptr];
                b_resp_reg        <= b_q_resp[b_q_rptr];
                b_cur_wlast_cycle <= b_q_wlast_cycle[b_q_rptr];
            end else if (b_fire) begin
                b_valid_reg <= 1'b0;
                b_resp_reg  <= 2'b00;
            end

            // ----------------------------------------------------------------
            // 6. 共享 DQ 总线：带宽令牌桶、换向时间戳与无死锁突发级仲裁
            // ----------------------------------------------------------------
            if (shared_bus_en) begin
                if (rd_beat_issued || w_fire) begin
                    bw_credit <= bw_credit - 16'd100 + 16'(ddr_bw_pct_cfg);
                end else if (bw_credit < 16'd100) begin
                    bw_credit <= bw_credit + 16'(ddr_bw_pct_cfg);
                end else begin
                    bw_credit <= 16'd100;
                end

                if (rd_beat_issued) begin
                    if (bus_last_dir == DIR_WR)
                        stat_turnarounds <= stat_turnarounds + 64'd1;
                    bus_last_dir   <= DIR_RD;
                    bus_last_cycle <= sim_cycle;
                end else if (w_fire) begin
                    if (bus_last_dir == DIR_RD)
                        stat_turnarounds <= stat_turnarounds + 64'd1;
                    bus_last_dir   <= DIR_WR;
                    bus_last_cycle <= sim_cycle;
                end

                case (bus_mode)
                    BUS_IDLE: begin
                        if (rd_beat_issued) begin
                            bus_mode <= BUS_RD;
                        end else if (rd_has_more && !wr_will_be_active) begin
                            bus_mode <= BUS_RD;
                        end else if (wr_will_be_active && !rd_has_more) begin
                            bus_mode <= BUS_WR;
                        end else if (rd_has_more && wr_will_be_active) begin
                            bus_mode <= (bus_last_dir == DIR_WR) ? BUS_WR : BUS_RD;
                        end
                    end
                    BUS_RD: begin
                        if (rd_burst_done) begin
                            if (wr_will_be_active) begin
                                bus_mode <= BUS_WR;
                            end else if (rd_beat_issued || head_due) begin
                                bus_mode <= BUS_RD;
                            end else begin
                                bus_mode <= BUS_IDLE;
                            end
                        end else if (rd_master_stalled && wr_active && m_axi_gmem_WVALID) begin
                            // Master 反压 R 通道时立即让出总线给 W，防止 Copy FIFO 满死锁
                            bus_mode <= BUS_WR;
                        end else if ((rd_state == RD_IDLE) && !rd_beat_issued && !head_due) begin
                            bus_mode <= wr_will_be_active ? BUS_WR : BUS_IDLE;
                        end
                    end
                    BUS_WR: begin
                        if (w_last_fire) begin
                            if (rd_has_more) begin
                                bus_mode <= BUS_RD;
                            end else if (!aw_q_empty || aw_fire) begin
                                bus_mode <= BUS_WR;
                            end else begin
                                bus_mode <= BUS_IDLE;
                            end
                        end else if (wr_master_stalled && rd_has_more) begin
                            // Master 暂无 WDATA 时立即让出总线给 R，防止 Copy FIFO 空死锁
                            bus_mode <= BUS_RD;
                        end else if (!wr_will_be_active) begin
                            bus_mode <= rd_has_more ? BUS_RD : BUS_IDLE;
                        end
                    end
                    default: bus_mode <= BUS_IDLE;
                endcase
            end
        end
    end

    // ------------------------------------------------------------------------
    // 仿真结束统计报告（+ddr_stats=1 时启用）
    // ------------------------------------------------------------------------
    final begin
        if (ddr_stats_cfg != 0) begin
            longint unsigned total_beats;
            longint unsigned row_total;
            real rd_avg;
            real wr_avg;
            real hit_pct;
            real util_pct;

            total_beats = stat_rd_beats + stat_wr_beats;
            row_total   = stat_row_hits + stat_row_misses;
            rd_avg      = (stat_rd_lat_cnt > 0)
                          ? (real'(stat_rd_lat_sum) / real'(stat_rd_lat_cnt)) : 0.0;
            wr_avg      = (stat_wr_b_lat_cnt > 0)
                          ? (real'(stat_wr_b_lat_sum) / real'(stat_wr_b_lat_cnt)) : 0.0;
            hit_pct     = (row_total > 0)
                          ? (100.0 * real'(stat_row_hits) / real'(row_total)) : 0.0;
            util_pct    = (stat_active_cycles > 0)
                          ? (100.0 * real'(total_beats) / real'(stat_active_cycles)) : 0.0;

            $display("bnn_sim_data_memory: profile=%s (rd_lat=%0d, wr_b_lat=%0d, rd_out=%0d, wr_out=%0d, banks=%0d, row=%0dB, miss=+%0d, bw=%0d%%, turn=%0d, shared=%0d)",
                     ddr_profile_str, rd_latency_cfg, wr_b_latency_cfg,
                     rd_max_out_cfg, wr_max_out_cfg,
                     ddr_banks_cfg, ddr_row_bytes_cfg, ddr_row_miss_penalty_cfg,
                     ddr_bw_pct_cfg, ddr_turnaround_cfg, ddr_shared_bus_cfg);
            if (stat_rd_lat_cnt > 0) begin
                $display("  reads : %0d bursts, %0d beats, AR->R0 lat min/avg/max = %0d / %.1f / %0d cyc",
                         stat_ar_bursts, stat_rd_beats,
                         stat_rd_lat_min, rd_avg, stat_rd_lat_max);
            end else begin
                $display("  reads : 0 bursts, 0 beats");
            end
            if (stat_wr_b_lat_cnt > 0) begin
                $display("  writes: %0d bursts, %0d beats, WLAST->B lat min/avg/max = %0d / %.1f / %0d cyc",
                         stat_aw_bursts, stat_wr_beats,
                         stat_wr_b_lat_min, wr_avg, stat_wr_b_lat_max);
            end else begin
                $display("  writes: 0 bursts, 0 beats");
            end
            if (ddr_banks_cfg > 0) begin
                $display("  row   : hits=%0d, misses=%0d (hit_rate=%.1f%%)",
                         stat_row_hits, stat_row_misses, hit_pct);
            end
            $display("  bus   : active=%0d cyc, data_beats=%0d (util=%.1f%%), bw_stalls=%0d cyc, turnarounds=%0d",
                     stat_active_cycles, total_beats, util_pct,
                     stat_bw_stall_cycles, stat_turnarounds);
        end
    end

    wire _unused_axi_attrs = &{
        1'b0,
        m_axi_gmem_AWUSER,
        m_axi_gmem_AWLOCK,
        m_axi_gmem_AWCACHE,
        m_axi_gmem_AWPROT,
        m_axi_gmem_AWQOS,
        m_axi_gmem_AWREGION,
        m_axi_gmem_WID,
        m_axi_gmem_WUSER,
        m_axi_gmem_ARUSER,
        m_axi_gmem_ARLOCK,
        m_axi_gmem_ARCACHE,
        m_axi_gmem_ARPROT,
        m_axi_gmem_ARQOS,
        m_axi_gmem_ARREGION
    };
endmodule

`default_nettype wire
