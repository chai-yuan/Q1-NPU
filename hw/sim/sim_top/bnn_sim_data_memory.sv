`default_nettype none

/*
============================================================================
bnn_sim_data_memory (支持多笔 Outstanding 读突发与可配首字延迟的 64-bit AXI4 Slave BFM)
----------------------------------------------------------------------------
- 支持最多 MAX_OUTSTANDING (默认 8) 笔在途 AR 读突发排队，与 bnn_soc_dma 的
  Outstanding 预发机制配合。
- 支持运行时 +rd_latency=<cycles>（或参数 RD_LATENCY_CYCLES，默认 0）：
  每笔 AR 握手记录到期拍 (cycle_cnt + rd_latency)，到期前 RVALID 拉低模拟真实
  DDR 读通道管线延迟；若前序突发传输期间后续 AR 已提前发出，其等待时间与当前数据
  传输自然重叠，从而真实反映 Outstanding 对 DDR 延迟与 4KiB 切分气泡的掩盖效果。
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
    parameter int unsigned RD_LATENCY_CYCLES    = 0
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
    import "DPI-C" function longint unsigned data_read(
        input longint unsigned address);
    import "DPI-C" function void data_read_burst(
        input longint unsigned address, input longint unsigned bytes);
    import "DPI-C" function void data_write(
        input longint unsigned address, input longint unsigned data,
        input byte unsigned strobe);

    localparam int unsigned BEAT_BYTES = C_M_AXI_DATA_WIDTH / 8;
    localparam int unsigned WORDS64    = C_M_AXI_DATA_WIDTH / 64;
    localparam logic [2:0]  EXP_SIZE   = 3'($clog2(BEAT_BYTES));
    localparam int unsigned Q_PTR_W    = $clog2(MAX_OUTSTANDING);
    localparam int unsigned Q_CNT_W    = $clog2(MAX_OUTSTANDING + 1);

    int unsigned rd_latency_cfg;
    initial begin
        rd_latency_cfg = RD_LATENCY_CYCLES;
        void'($value$plusargs("rd_latency=%d", rd_latency_cfg));
    end

    logic [63:0] sim_cycle;
    always_ff @(posedge clock) begin
        if (reset) sim_cycle <= 64'd0;
        else       sim_cycle <= sim_cycle + 64'd1;
    end

    // Outstanding AR Queue
    logic [63:0]                 ar_q_addr  [0:MAX_OUTSTANDING-1];
    logic [8:0]                  ar_q_beats [0:MAX_OUTSTANDING-1];
    logic [C_M_AXI_ID_WIDTH-1:0] ar_q_id    [0:MAX_OUTSTANDING-1];
    logic [63:0]                 ar_q_ready_cycle [0:MAX_OUTSTANDING-1];
    logic [Q_PTR_W-1:0]          ar_q_wptr;
    logic [Q_PTR_W-1:0]          ar_q_rptr;
    logic [Q_CNT_W-1:0]          ar_q_cnt;

    typedef enum logic {RD_IDLE, RD_STREAM} rd_state_t;
    typedef enum logic [1:0] {WR_IDLE, WR_DATA, WR_RESP} wr_state_t;

    rd_state_t                     rd_state;
    logic [63:0]                   rd_address;
    logic [8:0]                    rd_remaining;
    logic [C_M_AXI_ID_WIDTH-1:0]   rd_id_reg;
    logic                          r_valid_reg;
    logic [C_M_AXI_DATA_WIDTH-1:0] r_data_reg;
    logic                          r_last_reg;

    wr_state_t                     wr_state;
    logic [63:0]                   wr_address;
    logic [8:0]                    wr_remaining;
    logic [C_M_AXI_ID_WIDTH-1:0]   wr_id_reg;

    wire ar_q_full  = (ar_q_cnt == Q_CNT_W'(MAX_OUTSTANDING));
    wire ar_q_empty = (ar_q_cnt == '0);
    wire ar_fire    = m_axi_gmem_ARVALID && m_axi_gmem_ARREADY;
    wire r_fire     = r_valid_reg && m_axi_gmem_RREADY;

    wire head_due   = !ar_q_empty && (sim_cycle >= ar_q_ready_cycle[ar_q_rptr]);
    wire start_next_burst = ((rd_state == RD_IDLE) && head_due)
                         || ((rd_state == RD_STREAM) && r_fire && (rd_remaining == 9'd1) && head_due);
    wire bypass_zero_lat  = (rd_state == RD_IDLE) && ar_q_empty && ar_fire && (rd_latency_cfg == 0);

    assign m_axi_gmem_ARREADY = !reset && !ar_q_full;
    assign m_axi_gmem_RVALID  = !reset && r_valid_reg;
    assign m_axi_gmem_RDATA   = reset ? '0 : r_data_reg;
    assign m_axi_gmem_RRESP   = 2'b00;
    assign m_axi_gmem_RLAST   = !reset && r_last_reg;
    assign m_axi_gmem_RID     = rd_id_reg;
    assign m_axi_gmem_RUSER   = '0;
    assign rd_busy            = !reset && ((rd_state != RD_IDLE) || !ar_q_empty);

    assign m_axi_gmem_AWREADY = !reset && (wr_state == WR_IDLE);
    assign m_axi_gmem_WREADY  = !reset && (wr_state == WR_DATA);
    assign m_axi_gmem_BVALID  = !reset && (wr_state == WR_RESP);
    assign m_axi_gmem_BRESP   = 2'b00;
    assign m_axi_gmem_BID     = wr_id_reg;
    assign m_axi_gmem_BUSER   = '0;
    assign wr_busy            = !reset && (wr_state != WR_IDLE);

    task automatic present_axi_read(input logic [63:0] address, input logic last);
        logic [C_M_AXI_DATA_WIDTH-1:0] packed_data;
        for (int w = 0; w < WORDS64; w++)
            packed_data[64*w +: 64] = 64'(data_read(address + 64'(8*w)));
        r_data_reg  <= packed_data;
        r_last_reg  <= last;
        r_valid_reg <= 1'b1;
    endtask

    always_ff @(posedge clock) begin
        if (reset) begin
            ar_q_wptr    <= '0;
            ar_q_rptr    <= '0;
            ar_q_cnt     <= '0;
            rd_state     <= RD_IDLE;
            rd_address   <= 64'd0;
            rd_remaining <= 9'd0;
            rd_id_reg    <= '0;
            r_valid_reg  <= 1'b0;
            r_data_reg   <= '0;
            r_last_reg   <= 1'b0;
        end else begin
            // 1. AR 入队与合法性检查（零延迟且空闲时直通旁路，保持 0 气泡理想基线）
            if (ar_fire) begin
                logic [63:0] req_beats;
                logic [63:0] req_bytes;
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

                data_read_burst(64'(m_axi_gmem_ARADDR), req_bytes);
                if (!bypass_zero_lat) begin
                    ar_q_addr[ar_q_wptr]        <= 64'(m_axi_gmem_ARADDR);
                    ar_q_beats[ar_q_wptr]       <= 9'(req_beats);
                    ar_q_id[ar_q_wptr]          <= m_axi_gmem_ARID;
                    ar_q_ready_cycle[ar_q_wptr] <= sim_cycle + 64'(rd_latency_cfg);
                    ar_q_wptr                   <= ar_q_wptr + Q_PTR_W'(1);
                end
            end

            if (start_next_burst) begin
                ar_q_rptr <= ar_q_rptr + Q_PTR_W'(1);
            end

            case ({ar_fire && !bypass_zero_lat, start_next_burst})
                2'b10:   ar_q_cnt <= ar_q_cnt + Q_CNT_W'(1);
                2'b01:   ar_q_cnt <= ar_q_cnt - Q_CNT_W'(1);
                default: ;
            endcase

            // 2. R 数据流式发出
            if (bypass_zero_lat) begin
                rd_address   <= 64'(m_axi_gmem_ARADDR);
                rd_remaining <= 9'(64'(m_axi_gmem_ARLEN) + 64'd1);
                rd_id_reg    <= m_axi_gmem_ARID;
                present_axi_read(64'(m_axi_gmem_ARADDR), m_axi_gmem_ARLEN == 8'd0);
                rd_state     <= RD_STREAM;
            end else if (start_next_burst) begin
                rd_address   <= ar_q_addr[ar_q_rptr];
                rd_remaining <= ar_q_beats[ar_q_rptr];
                rd_id_reg    <= ar_q_id[ar_q_rptr];
                present_axi_read(ar_q_addr[ar_q_rptr], ar_q_beats[ar_q_rptr] == 9'd1);
                rd_state     <= RD_STREAM;
            end else if (rd_state == RD_STREAM && r_fire) begin
                if (rd_remaining == 9'd1) begin
                    r_valid_reg  <= 1'b0;
                    r_last_reg   <= 1'b0;
                    rd_remaining <= 9'd0;
                    rd_state     <= RD_IDLE;
                end else begin
                    rd_address   <= rd_address + 64'(BEAT_BYTES);
                    rd_remaining <= rd_remaining - 9'd1;
                    present_axi_read(rd_address + 64'(BEAT_BYTES), rd_remaining == 9'd2);
                end
            end
        end
    end

    always_ff @(posedge clock) begin
        if (reset) begin
            wr_state     <= WR_IDLE;
            wr_address   <= 64'd0;
            wr_remaining <= 9'd0;
            wr_id_reg    <= '0;
        end else begin
            case (wr_state)
                WR_IDLE: if (m_axi_gmem_AWVALID && m_axi_gmem_AWREADY) begin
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

                    wr_address   <= 64'(m_axi_gmem_AWADDR);
                    wr_remaining <= 9'(req_beats);
                    wr_id_reg    <= m_axi_gmem_AWID;
                    wr_state     <= WR_DATA;
                end
                WR_DATA: if (m_axi_gmem_WVALID && m_axi_gmem_WREADY) begin
                    if (m_axi_gmem_WLAST != (wr_remaining == 9'd1))
                        $fatal(1, "AXI WLAST disagrees with commanded AWLEN");
                    for (int w = 0; w < WORDS64; w++)
                        data_write(wr_address + 64'(8*w),
                                   m_axi_gmem_WDATA[64*w +: 64],
                                   8'(m_axi_gmem_WSTRB[8*w +: 8]));
                    if (wr_remaining == 9'd1) begin
                        wr_remaining <= 9'd0;
                        wr_state     <= WR_RESP;
                    end else begin
                        wr_address   <= wr_address + 64'(BEAT_BYTES);
                        wr_remaining <= wr_remaining - 9'd1;
                    end
                end
                WR_RESP: if (m_axi_gmem_BVALID && m_axi_gmem_BREADY) begin
                    wr_state <= WR_IDLE;
                end
                default: wr_state <= WR_IDLE;
            endcase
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
