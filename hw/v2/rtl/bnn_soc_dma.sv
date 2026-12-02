`default_nettype none

/*
============================================================================
bnn_soc_dma (BNN v2 核心 64-bit DMA <-> AXI4 Master 突发切分与 Outstanding 引擎)
----------------------------------------------------------------------------
模块职责：
1. 内外统一 64-bit 数据通路（DMA_DATA_WIDTH == C_M_AXI_DATA_WIDTH == 64），
   消除 64b <-> 128b 拼拆拍齿轮箱，字节对齐放宽至 8 Bytes。
2. 读通道命令预压 + 多笔 Outstanding 突发流水：
   - 上游设置 2 深度读命令缓冲，允许在上一笔读数据尚未收完时预压下一笔命令；
   - 拆分 AR 地址规划发射状态机与 R 数据接收状态机，中间通过 MAX_RD_OUTSTANDING
     （默认 4）深度的在途突发 FIFO 解耦，自动跨 4KiB 边界与 AXI_MAX_BURST_LEN
     连续预发多笔 INCR 读突发，掩盖真实 DDR 首字读延迟与切分气泡。
3. 写通道 4KiB / 最大突发切分 + 写数据 Skid Buffer：
   - 隔离 mem_wr_data_ready 与外部 m_axi_gmem_WREADY 组合直穿路径，改善高频时序。
============================================================================
*/
module bnn_soc_dma #(
    parameter int unsigned CORE_ADDR_WIDTH      = 32,
    parameter int unsigned DMA_DATA_WIDTH       = 64,
    parameter int unsigned DMA_LEN_WIDTH        = 16,

    parameter int unsigned C_M_AXI_ID_WIDTH     = 8,
    parameter int unsigned C_M_AXI_ADDR_WIDTH   = 32,
    parameter int unsigned C_M_AXI_DATA_WIDTH   = 64,
    parameter int unsigned C_M_AXI_AWUSER_WIDTH = 1,
    parameter int unsigned C_M_AXI_ARUSER_WIDTH = 1,
    parameter int unsigned C_M_AXI_WUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_RUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_BUSER_WIDTH  = 1,

    parameter bit          AXI_COHERENT         = 1'b1,
    parameter int unsigned AXI_MAX_BURST_LEN    = 256,
    parameter int unsigned MAX_RD_OUTSTANDING   = 4
) (
    input  wire                                  clock,
    input  wire                                  reset,

    // 基址配置与状态信号（对接 bnn_soc_ctrl）
    input  wire [63:0]                           data_base_addr,
    output wire                                  dma_busy,
    output wire                                  axi_rd_err,
    output wire                                  axi_wr_err,

    // 来自 bnn_core_top 的统一 64-bit DMA 读接口
    input  wire                                  mem_rd_cmd_valid,
    output wire                                  mem_rd_cmd_ready,
    input  wire [CORE_ADDR_WIDTH-1:0]            mem_rd_cmd_addr,
    input  wire [DMA_LEN_WIDTH-1:0]              mem_rd_cmd_len,

    output wire                                  mem_rd_data_valid,
    input  wire                                  mem_rd_data_ready,
    output wire [DMA_DATA_WIDTH-1:0]             mem_rd_data,
    output wire                                  mem_rd_data_last,

    // 来自 bnn_core_top 的统一 64-bit DMA 写接口
    input  wire                                  mem_wr_cmd_valid,
    output wire                                  mem_wr_cmd_ready,
    input  wire [CORE_ADDR_WIDTH-1:0]            mem_wr_cmd_addr,
    input  wire [DMA_LEN_WIDTH-1:0]              mem_wr_cmd_len,

    input  wire                                  mem_wr_data_valid,
    output wire                                  mem_wr_data_ready,
    input  wire [DMA_DATA_WIDTH-1:0]             mem_wr_data,
    input  wire [(DMA_DATA_WIDTH/8)-1:0]         mem_wr_data_strb,
    input  wire                                  mem_wr_data_last,

    output wire                                  mem_wr_done,

    // 对外 AXI4 Full Master 接口 (m_axi_gmem_*)
    output wire                                  m_axi_gmem_AWVALID,
    input  wire                                  m_axi_gmem_AWREADY,
    output wire [C_M_AXI_ADDR_WIDTH-1:0]         m_axi_gmem_AWADDR,
    output wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_AWID,
    output wire [C_M_AXI_AWUSER_WIDTH-1:0]       m_axi_gmem_AWUSER,
    output wire [7:0]                            m_axi_gmem_AWLEN,
    output wire [2:0]                            m_axi_gmem_AWSIZE,
    output wire [1:0]                            m_axi_gmem_AWBURST,
    output wire [1:0]                            m_axi_gmem_AWLOCK,
    output wire [3:0]                            m_axi_gmem_AWCACHE,
    output wire [2:0]                            m_axi_gmem_AWPROT,
    output wire [3:0]                            m_axi_gmem_AWQOS,
    output wire [3:0]                            m_axi_gmem_AWREGION,

    output wire                                  m_axi_gmem_WVALID,
    input  wire                                  m_axi_gmem_WREADY,
    output wire [C_M_AXI_DATA_WIDTH-1:0]         m_axi_gmem_WDATA,
    output wire [(C_M_AXI_DATA_WIDTH/8)-1:0]     m_axi_gmem_WSTRB,
    output wire                                  m_axi_gmem_WLAST,
    output wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_WID,
    output wire [C_M_AXI_WUSER_WIDTH-1:0]        m_axi_gmem_WUSER,

    input  wire                                  m_axi_gmem_BVALID,
    output wire                                  m_axi_gmem_BREADY,
    input  wire [1:0]                            m_axi_gmem_BRESP,
    input  wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_BID,
    input  wire [C_M_AXI_BUSER_WIDTH-1:0]        m_axi_gmem_BUSER,

    output wire                                  m_axi_gmem_ARVALID,
    input  wire                                  m_axi_gmem_ARREADY,
    output wire [C_M_AXI_ADDR_WIDTH-1:0]         m_axi_gmem_ARADDR,
    output wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_ARID,
    output wire [C_M_AXI_ARUSER_WIDTH-1:0]       m_axi_gmem_ARUSER,
    output wire [7:0]                            m_axi_gmem_ARLEN,
    output wire [2:0]                            m_axi_gmem_ARSIZE,
    output wire [1:0]                            m_axi_gmem_ARBURST,
    output wire [1:0]                            m_axi_gmem_ARLOCK,
    output wire [3:0]                            m_axi_gmem_ARCACHE,
    output wire [2:0]                            m_axi_gmem_ARPROT,
    output wire [3:0]                            m_axi_gmem_ARQOS,
    output wire [3:0]                            m_axi_gmem_ARREGION,

    input  wire                                  m_axi_gmem_RVALID,
    output wire                                  m_axi_gmem_RREADY,
    input  wire [C_M_AXI_DATA_WIDTH-1:0]         m_axi_gmem_RDATA,
    input  wire [1:0]                            m_axi_gmem_RRESP,
    input  wire                                  m_axi_gmem_RLAST,
    input  wire [C_M_AXI_ID_WIDTH-1:0]           m_axi_gmem_RID,
    input  wire [C_M_AXI_RUSER_WIDTH-1:0]        m_axi_gmem_RUSER
);
    localparam int unsigned AXI_BEAT_BYTES  = C_M_AXI_DATA_WIDTH / 8;
    localparam int unsigned AXI_BEAT_SHIFT  = $clog2(AXI_BEAT_BYTES);
    localparam int unsigned OUT_PTR_WIDTH   = $clog2(MAX_RD_OUTSTANDING);
    localparam int unsigned OUT_CNT_WIDTH   = $clog2(MAX_RD_OUTSTANDING + 1);

    localparam logic [2:0] AXI_SIZE_CONST   = 3'(AXI_BEAT_SHIFT);
    localparam logic [1:0] AXI_BURST_INCR   = 2'b01;
    localparam logic [1:0] AXI_LOCK_NORMAL  = 2'b00;
    localparam logic [3:0] AXI_CACHE_CONST  = AXI_COHERENT ? 4'b1111 : 4'b0011;
    localparam logic [2:0] AXI_PROT_CONST   = AXI_COHERENT ? 3'b100  : 3'b000;
    localparam logic [3:0] AXI_QOS_CONST    = 4'b0000;
    localparam logic [3:0] AXI_REGION_CONST = 4'b0000;

    function automatic logic [8:0] calc_burst_beats(
        input logic [11:0] page_offset,
        input logic [31:0] rem_beats
    );
        logic [12:0] bytes_to_4k;
        logic [9:0]  raw_beats_to_4k;
        logic [9:0]  beats_to_4k;
        logic [8:0]  limit_max;
        bytes_to_4k     = 13'd4096 - {1'b0, page_offset};
        raw_beats_to_4k = 10'(bytes_to_4k >> AXI_BEAT_SHIFT);
        beats_to_4k     = (raw_beats_to_4k == 10'd0) ? 10'd1 : raw_beats_to_4k;
        limit_max       = (rem_beats < 32'(AXI_MAX_BURST_LEN)) ? 9'(rem_beats) : 9'(AXI_MAX_BURST_LEN);
        return ({1'b0, limit_max} < beats_to_4k) ? limit_max : 9'(beats_to_4k);
    endfunction

    // ========================================================================
    // 1. 读通道：2 深度命令缓冲 + AR 预发状态机 + Outstanding FIFO + R 保持缓冲
    // ========================================================================
    typedef enum logic [1:0] {
        AR_IDLE,
        AR_CALC,
        AR_ISSUE
    } ar_state_t;

    // 供仿真探针观测的合成状态（编码兼容 RD_IDLE..RD_DRAIN）
    typedef enum logic [2:0] {
        RD_IDLE,
        RD_CALC,
        RD_AR,
        RD_DATA,
        RD_DRAIN
    } rd_state_t;

    // 2-entry read command FIFO
    logic [63:0]              rd_cmd_q_addr [0:1];
    logic [DMA_LEN_WIDTH-1:0] rd_cmd_q_len  [0:1];
    logic                     rd_cmd_q_wptr;
    logic                     rd_cmd_q_rptr;
    logic [1:0]               rd_cmd_q_cnt;

    wire rd_cmd_push = mem_rd_cmd_valid && mem_rd_cmd_ready;
    wire rd_cmd_pop;

    assign mem_rd_cmd_ready = !reset && (rd_cmd_q_cnt < 2'd2);

    always_ff @(posedge clock) begin
        if (reset) begin
            rd_cmd_q_wptr    <= 1'b0;
            rd_cmd_q_rptr    <= 1'b0;
            rd_cmd_q_cnt     <= 2'd0;
            rd_cmd_q_addr[0] <= 64'd0;
            rd_cmd_q_addr[1] <= 64'd0;
            rd_cmd_q_len[0]  <= '0;
            rd_cmd_q_len[1]  <= '0;
        end else begin
            if (rd_cmd_push) begin
                rd_cmd_q_addr[rd_cmd_q_wptr] <= data_base_addr + 64'(mem_rd_cmd_addr);
                rd_cmd_q_len[rd_cmd_q_wptr]  <= mem_rd_cmd_len;
                rd_cmd_q_wptr                <= ~rd_cmd_q_wptr;
            end
            if (rd_cmd_pop) begin
                rd_cmd_q_rptr <= ~rd_cmd_q_rptr;
            end
            case ({rd_cmd_push, rd_cmd_pop})
                2'b10:   rd_cmd_q_cnt <= rd_cmd_q_cnt + 2'd1;
                2'b01:   rd_cmd_q_cnt <= rd_cmd_q_cnt - 2'd1;
                default: ;
            endcase
        end
    end

    // AR 地址规划与发射状态机
    ar_state_t                    ar_state;
    logic [63:0]                  rd_cur_addr;
    logic [31:0]                  rd_plan_rem_beats;
    logic [C_M_AXI_ADDR_WIDTH-1:0] rd_araddr;
    logic [7:0]                   rd_arlen;
    logic [8:0]                   rd_ar_beats;
    logic                         rd_ar_cmd_last;

    // Outstanding in-flight burst FIFO (AR -> R)
    logic [8:0]                   inflight_beats [0:MAX_RD_OUTSTANDING-1];
    logic                         inflight_last  [0:MAX_RD_OUTSTANDING-1];
    logic [OUT_PTR_WIDTH-1:0]     inflight_wptr;
    logic [OUT_PTR_WIDTH-1:0]     inflight_rptr;
    logic [OUT_CNT_WIDTH-1:0]     inflight_cnt;

    wire                          inflight_full  = (inflight_cnt == OUT_CNT_WIDTH'(MAX_RD_OUTSTANDING));
    wire                          inflight_empty = (inflight_cnt == '0);
    wire                          ar_fire        = m_axi_gmem_ARVALID && m_axi_gmem_ARREADY;
    wire                          r_fire         = m_axi_gmem_RVALID && m_axi_gmem_RREADY;

    assign rd_cmd_pop = !reset && (ar_state == AR_IDLE) && (rd_cmd_q_cnt != 2'd0);

    wire [8:0] rd_next_burst = calc_burst_beats(rd_cur_addr[11:0], rd_plan_rem_beats);

    always_ff @(posedge clock) begin
        if (reset) begin
            ar_state          <= AR_IDLE;
            rd_cur_addr       <= 64'd0;
            rd_plan_rem_beats <= 32'd0;
            rd_araddr         <= '0;
            rd_arlen          <= 8'd0;
            rd_ar_beats       <= 9'd0;
            rd_ar_cmd_last    <= 1'b0;
        end else begin
            case (ar_state)
                AR_IDLE: begin
                    if (rd_cmd_q_cnt != 2'd0) begin
                        rd_cur_addr       <= rd_cmd_q_addr[rd_cmd_q_rptr];
                        rd_plan_rem_beats <= 32'(rd_cmd_q_len[rd_cmd_q_rptr]);
                        ar_state          <= AR_CALC;
                    end
                end
                AR_CALC: begin
                    rd_araddr         <= C_M_AXI_ADDR_WIDTH'(rd_cur_addr);
                    rd_arlen          <= 8'(rd_next_burst - 9'd1);
                    rd_ar_beats       <= rd_next_burst;
                    rd_ar_cmd_last    <= (rd_plan_rem_beats == 32'(rd_next_burst));
                    rd_cur_addr       <= rd_cur_addr + (64'(rd_next_burst) << AXI_BEAT_SHIFT);
                    rd_plan_rem_beats <= rd_plan_rem_beats - 32'(rd_next_burst);
                    ar_state          <= AR_ISSUE;
                end
                AR_ISSUE: begin
                    if (ar_fire) begin
                        if (rd_plan_rem_beats != 32'd0) begin
                            ar_state <= AR_CALC;
                        end else if (rd_cmd_q_cnt != 2'd0) begin
                            // 无缝衔接预压的下一条读命令（下方补齐 pop）
                            ar_state <= AR_IDLE;
                        end else begin
                            ar_state <= AR_IDLE;
                        end
                    end
                end
                default: ar_state <= AR_IDLE;
            endcase
        end
    end

    assign m_axi_gmem_ARVALID  = !reset && (ar_state == AR_ISSUE) && !inflight_full;
    assign m_axi_gmem_ARADDR   = rd_araddr;
    assign m_axi_gmem_ARID     = '0;
    assign m_axi_gmem_ARUSER   = C_M_AXI_ARUSER_WIDTH'(AXI_COHERENT);
    assign m_axi_gmem_ARLEN    = rd_arlen;
    assign m_axi_gmem_ARSIZE   = AXI_SIZE_CONST;
    assign m_axi_gmem_ARBURST  = AXI_BURST_INCR;
    assign m_axi_gmem_ARLOCK   = AXI_LOCK_NORMAL;
    assign m_axi_gmem_ARCACHE  = AXI_CACHE_CONST;
    assign m_axi_gmem_ARPROT   = AXI_PROT_CONST;
    assign m_axi_gmem_ARQOS    = AXI_QOS_CONST;
    assign m_axi_gmem_ARREGION = AXI_REGION_CONST;

    // R 数据接收与 1 拍保持缓冲
    logic [8:0]                rd_burst_left;
    logic                      rd_burst_active;
    logic                      rd_hold_valid;
    logic [DMA_DATA_WIDTH-1:0] rd_hold_data;
    logic                      rd_hold_last;
    logic                      axi_rd_err_reg;

    wire [8:0] cur_burst_beats = rd_burst_active ? rd_burst_left : inflight_beats[inflight_rptr];
    wire       cur_sub_last    = (cur_burst_beats == 9'd1);
    wire       cur_cmd_last    = inflight_last[inflight_rptr] && cur_sub_last;
    wire       inflight_pop    = r_fire && cur_sub_last;

    wire       rd_hold_can_load = !rd_hold_valid || mem_rd_data_ready;
    wire       core_rd_consume  = rd_hold_valid && mem_rd_data_ready;

    assign m_axi_gmem_RREADY = !reset && !inflight_empty && rd_hold_can_load;

    always_ff @(posedge clock) begin
        if (reset) begin
            inflight_wptr   <= '0;
            inflight_rptr   <= '0;
            inflight_cnt    <= '0;
            rd_burst_left   <= 9'd0;
            rd_burst_active <= 1'b0;
            rd_hold_valid   <= 1'b0;
            rd_hold_data    <= '0;
            rd_hold_last    <= 1'b0;
            axi_rd_err_reg  <= 1'b0;
            for (int k = 0; k < MAX_RD_OUTSTANDING; k++) begin
                inflight_beats[k] <= 9'd0;
                inflight_last[k]  <= 1'b0;
            end
        end else begin
            axi_rd_err_reg <= 1'b0;
            if (r_fire && (m_axi_gmem_RRESP != 2'b00)) begin
                axi_rd_err_reg <= 1'b1;
            end

            if (ar_fire) begin
                inflight_beats[inflight_wptr] <= rd_ar_beats;
                inflight_last[inflight_wptr]  <= rd_ar_cmd_last;
                inflight_wptr                 <= inflight_wptr + OUT_PTR_WIDTH'(1);
            end
            if (inflight_pop) begin
                inflight_rptr <= inflight_rptr + OUT_PTR_WIDTH'(1);
            end
            case ({ar_fire, inflight_pop})
                2'b10:   inflight_cnt <= inflight_cnt + OUT_CNT_WIDTH'(1);
                2'b01:   inflight_cnt <= inflight_cnt - OUT_CNT_WIDTH'(1);
                default: ;
            endcase

            if (r_fire) begin
                if (cur_sub_last) begin
                    rd_burst_active <= 1'b0;
                    rd_burst_left   <= 9'd0;
                end else begin
                    rd_burst_active <= 1'b1;
                    rd_burst_left   <= cur_burst_beats - 9'd1;
                end
            end

            if (r_fire) begin
                rd_hold_valid <= 1'b1;
                rd_hold_data  <= m_axi_gmem_RDATA;
                rd_hold_last  <= cur_cmd_last;
            end else if (core_rd_consume) begin
                rd_hold_valid <= 1'b0;
                rd_hold_last  <= 1'b0;
            end
        end
    end

    // 合成观测状态 rd_state（供仿真探针统计阶段占比）
    rd_state_t rd_state /* verilator public_flat_rd */;
    always_comb begin
        if (reset) begin
            rd_state = RD_IDLE;
        end else if (!inflight_empty) begin
            rd_state = RD_DATA;
        end else if (ar_state == AR_ISSUE) begin
            rd_state = RD_AR;
        end else if (ar_state == AR_CALC || rd_cmd_q_cnt != 2'd0) begin
            rd_state = RD_CALC;
        end else if (rd_hold_valid) begin
            rd_state = RD_DRAIN;
        end else begin
            rd_state = RD_IDLE;
        end
    end

    assign mem_rd_data_valid = !reset && rd_hold_valid;
    assign mem_rd_data       = reset ? '0 : rd_hold_data;
    assign mem_rd_data_last  = !reset && rd_hold_valid && rd_hold_last;

    // ========================================================================
    // 2. 写通道：64-bit 1:1 突发切分 + 1 深度 Skid Buffer（消除 WREADY 组合直穿）
    // ========================================================================
    typedef enum logic [2:0] {
        WR_IDLE,
        WR_CALC,
        WR_AW,
        WR_DATA,
        WR_RESP
    } wr_state_t;

    wr_state_t                     wr_state;
    logic [63:0]                   wr_cur_addr;
    logic [31:0]                   wr_plan_rem_beats;
    logic [C_M_AXI_ADDR_WIDTH-1:0] wr_awaddr;
    logic [7:0]                    wr_awlen;
    logic [8:0]                    wr_burst_left;
    logic                          wr_done_reg;
    logic                          axi_wr_err_reg;

    // 双寄存器真 Skid Buffer：全速 1 拍/beat 吞吐，且 mem_wr_data_ready 纯寄存器驱动
    logic                          wr_buf_valid;
    logic [DMA_DATA_WIDTH-1:0]     wr_buf_data;
    logic [(DMA_DATA_WIDTH/8)-1:0] wr_buf_strb;
    logic                          wr_skid_valid;
    logic [DMA_DATA_WIDTH-1:0]     wr_skid_data;
    logic [(DMA_DATA_WIDTH/8)-1:0] wr_skid_strb;

    wire w_fire      = m_axi_gmem_WVALID && m_axi_gmem_WREADY;
    wire b_fire      = m_axi_gmem_BVALID && m_axi_gmem_BREADY;
    wire wr_accept   = mem_wr_data_valid && mem_wr_data_ready;
    wire wr_can_push = !wr_skid_valid;

    assign mem_wr_data_ready = !reset && (wr_state != WR_IDLE) && !wr_skid_valid;
    assign m_axi_gmem_WVALID = !reset && (wr_state == WR_DATA) && wr_buf_valid;
    assign m_axi_gmem_WDATA  = reset ? '0 : wr_buf_data;
    assign m_axi_gmem_WSTRB  = reset ? '0 : wr_buf_strb;
    assign m_axi_gmem_WLAST  = !reset && (wr_state == WR_DATA) && (wr_burst_left == 9'd1);
    assign m_axi_gmem_WID    = '0;
    assign m_axi_gmem_WUSER  = C_M_AXI_WUSER_WIDTH'(AXI_COHERENT);

    always_ff @(posedge clock) begin
        if (reset) begin
            wr_buf_valid  <= 1'b0;
            wr_buf_data   <= '0;
            wr_buf_strb   <= '0;
            wr_skid_valid <= 1'b0;
            wr_skid_data  <= '0;
            wr_skid_strb  <= '0;
        end else begin
            if (w_fire) begin
                if (wr_skid_valid) begin
                    wr_buf_valid  <= 1'b1;
                    wr_buf_data   <= wr_skid_data;
                    wr_buf_strb   <= wr_skid_strb;
                    wr_skid_valid <= 1'b0;
                end else if (wr_accept) begin
                    wr_buf_valid <= 1'b1;
                    wr_buf_data  <= mem_wr_data;
                    wr_buf_strb  <= mem_wr_data_strb;
                end else begin
                    wr_buf_valid <= 1'b0;
                end
            end else if (wr_accept) begin
                if (!wr_buf_valid) begin
                    wr_buf_valid <= 1'b1;
                    wr_buf_data  <= mem_wr_data;
                    wr_buf_strb  <= mem_wr_data_strb;
                end else begin
                    wr_skid_valid <= 1'b1;
                    wr_skid_data  <= mem_wr_data;
                    wr_skid_strb  <= mem_wr_data_strb;
                end
            end
        end
    end

    wire [8:0] wr_next_burst = calc_burst_beats(wr_cur_addr[11:0], wr_plan_rem_beats);

    always_ff @(posedge clock) begin
        if (reset) begin
            wr_state          <= WR_IDLE;
            wr_cur_addr       <= 64'd0;
            wr_plan_rem_beats <= 32'd0;
            wr_awaddr         <= '0;
            wr_awlen          <= 8'd0;
            wr_burst_left     <= 9'd0;
            wr_done_reg       <= 1'b0;
            axi_wr_err_reg    <= 1'b0;
        end else begin
            wr_done_reg    <= 1'b0;
            axi_wr_err_reg <= 1'b0;

            case (wr_state)
                WR_IDLE: begin
                    if (mem_wr_cmd_valid && mem_wr_cmd_ready) begin
                        wr_cur_addr       <= data_base_addr + 64'(mem_wr_cmd_addr);
                        wr_plan_rem_beats <= 32'(mem_wr_cmd_len);
                        wr_state          <= WR_CALC;
                    end
                end
                WR_CALC: begin
                    wr_awaddr         <= C_M_AXI_ADDR_WIDTH'(wr_cur_addr);
                    wr_awlen          <= 8'(wr_next_burst - 9'd1);
                    wr_burst_left     <= wr_next_burst;
                    wr_cur_addr       <= wr_cur_addr + (64'(wr_next_burst) << AXI_BEAT_SHIFT);
                    wr_plan_rem_beats <= wr_plan_rem_beats - 32'(wr_next_burst);
                    wr_state          <= WR_AW;
                end
                WR_AW: begin
                    if (m_axi_gmem_AWREADY) begin
                        wr_state <= WR_DATA;
                    end
                end
                WR_DATA: begin
                    if (w_fire) begin
                        if (wr_burst_left == 9'd1) begin
                            wr_state <= WR_RESP;
                        end else begin
                            wr_burst_left <= wr_burst_left - 9'd1;
                        end
                    end
                end
                WR_RESP: begin
                    if (b_fire) begin
                        if (m_axi_gmem_BRESP != 2'b00) begin
                            axi_wr_err_reg <= 1'b1;
                        end
                        if (wr_plan_rem_beats == 32'd0) begin
                            wr_done_reg <= 1'b1;
                            wr_state    <= WR_IDLE;
                        end else begin
                            wr_state <= WR_CALC;
                        end
                    end
                end
                default: wr_state <= WR_IDLE;
            endcase
        end
    end

    assign mem_wr_cmd_ready    = !reset && (wr_state == WR_IDLE) && !wr_done_reg && !wr_buf_valid;
    assign mem_wr_done         = !reset && wr_done_reg;

    assign m_axi_gmem_AWVALID  = !reset && (wr_state == WR_AW);
    assign m_axi_gmem_AWADDR   = wr_awaddr;
    assign m_axi_gmem_AWID     = '0;
    assign m_axi_gmem_AWUSER   = C_M_AXI_AWUSER_WIDTH'(AXI_COHERENT);
    assign m_axi_gmem_AWLEN    = wr_awlen;
    assign m_axi_gmem_AWSIZE   = AXI_SIZE_CONST;
    assign m_axi_gmem_AWBURST  = AXI_BURST_INCR;
    assign m_axi_gmem_AWLOCK   = AXI_LOCK_NORMAL;
    assign m_axi_gmem_AWCACHE  = AXI_CACHE_CONST;
    assign m_axi_gmem_AWPROT   = AXI_PROT_CONST;
    assign m_axi_gmem_AWQOS    = AXI_QOS_CONST;
    assign m_axi_gmem_AWREGION = AXI_REGION_CONST;

    assign m_axi_gmem_BREADY   = !reset && (wr_state == WR_RESP);

    wire rd_active = (rd_cmd_q_cnt != 2'd0) || (ar_state != AR_IDLE)
                  || !inflight_empty || rd_hold_valid;

    assign dma_busy   = !reset && (rd_active || (wr_state != WR_IDLE) || wr_buf_valid || wr_done_reg);
    assign axi_rd_err = !reset && axi_rd_err_reg;
    assign axi_wr_err = !reset && axi_wr_err_reg;

    wire _unused_axi_aux = &{
        1'b0,
        wr_can_push,
        rd_state,
        rd_cur_addr[63:12],
        wr_cur_addr[63:12],
        m_axi_gmem_BID,
        m_axi_gmem_BUSER,
        m_axi_gmem_RID,
        m_axi_gmem_RUSER
    };

`ifndef SYNTHESIS
    logic [DMA_LEN_WIDTH-1:0] dbg_wr_core_left;

    always_ff @(posedge clock) begin
        if (reset) begin
            dbg_wr_core_left <= '0;
        end else if (mem_wr_cmd_valid && mem_wr_cmd_ready) begin
            dbg_wr_core_left <= mem_wr_cmd_len;
        end else if (mem_wr_data_valid && mem_wr_data_ready) begin
            dbg_wr_core_left <= dbg_wr_core_left - DMA_LEN_WIDTH'(1);
        end
    end

    initial begin
        assert (C_M_AXI_ADDR_WIDTH == 32 || C_M_AXI_ADDR_WIDTH == 64)
            else $fatal(1, "C_M_AXI_ADDR_WIDTH must be 32 or 64");
        assert (C_M_AXI_DATA_WIDTH == 64 && DMA_DATA_WIDTH == 64)
            else $fatal(1, "bnn_soc_dma expects unified 64-bit DMA_DATA_WIDTH and C_M_AXI_DATA_WIDTH");
        assert (AXI_MAX_BURST_LEN >= 1 && AXI_MAX_BURST_LEN <= 256)
            else $fatal(1, "AXI_MAX_BURST_LEN must be in 1..256");
        assert (MAX_RD_OUTSTANDING >= 2 && (MAX_RD_OUTSTANDING & (MAX_RD_OUTSTANDING - 1)) == 0)
            else $fatal(1, "MAX_RD_OUTSTANDING must be a power of 2 >= 2");
    end

    always @(posedge clock) begin
        if (!reset) begin
            if (mem_rd_cmd_valid && mem_rd_cmd_ready) begin
                assert (mem_rd_cmd_len != '0)
                    else $fatal(1, "bnn_soc_dma: mem_rd_cmd_len must be > 0");
                assert (((data_base_addr + 64'(mem_rd_cmd_addr)) % 64'(AXI_BEAT_BYTES)) == 64'd0)
                    else $fatal(1, "bnn_soc_dma: relocated read address is not AXI-beat aligned");
            end
            if (mem_wr_cmd_valid && mem_wr_cmd_ready) begin
                assert (mem_wr_cmd_len != '0)
                    else $fatal(1, "bnn_soc_dma: mem_wr_cmd_len must be > 0");
                assert (((data_base_addr + 64'(mem_wr_cmd_addr)) % 64'(AXI_BEAT_BYTES)) == 64'd0)
                    else $fatal(1, "bnn_soc_dma: relocated write address is not AXI-beat aligned");
            end
            if (r_fire) begin
                assert (m_axi_gmem_RLAST == cur_sub_last)
                    else $fatal(1, "bnn_soc_dma: RLAST mismatch against commanded ARLEN");
            end
            if (mem_wr_data_valid && mem_wr_data_ready) begin
                assert (mem_wr_data_last == (dbg_wr_core_left == DMA_LEN_WIDTH'(1)))
                    else $fatal(1, "bnn_soc_dma: mem_wr_data_last mismatch against mem_wr_cmd_len");
            end
        end
    end
`else
    wire _unused_synth_ok = &{1'b0, m_axi_gmem_RLAST, mem_wr_data_last};
`endif

endmodule

`default_nettype wire
