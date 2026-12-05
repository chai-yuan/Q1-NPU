`default_nettype none

/*
============================================================================
q1_soc_dma (Q1-NPU v3 2读1写仲裁与 AXI4 Full Master 突发适配引擎)
----------------------------------------------------------------------------
模块职责：
- 桥接 q1_core_top 的两路 64-bit 顺序读通道 (Fetch 与 Load) 和一路 64-bit
  独占写通道 (Store) 至外部 64-bit m_axi_gmem_* AXI4 Full Master 接口。
- 读通道采用固定优先级仲裁（Fetch 短突发高于 Load 长突发），按子突发顺序
  将 R 通道返回数据路由回对应请求源，无需乱序重排 CAM。
- 自动完成全局 DATA_BASE 基址重定位、AXI4 4KiB 地址边界切分与最大突发长度切分。
- 写通道在发起 AW/W 前先缓存一整笔 AXI 子突发（首版限制最大 32 拍，对应 256B 数据
  与 32B WSTRB），在收集完本命令全部拆分子突发的 BVALID/BREADY 握手后才向 Store 引擎
  回传 store_wr_done，并在任意 BRESP/RRESP 非 OKAY 时上报错误。
- 支持 abort 安全排空契约（供致命错误与软复位 DRAIN 阶段使用）：
  - 拉高 abort 后停止接收新的 Fetch / Load / Store 命令，持续拉高 dma_busy 直至所有
    在途 AXI 事务完全结束
  - 读通道保持已拉高但尚未握手的 ARVALID 与地址属性稳定直至握手，并继续接收丢弃
    全部在途 R 数据直至相应突发结束
  - 写通道独立发完已经缓存并启动的 AW/W 子突发并收齐 B 响应，剩余未开始的突发直接丢弃
============================================================================
*/
module q1_soc_dma #(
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

    parameter int unsigned AXI_RD_MAX_BURST_LEN = 256,
    parameter int unsigned AXI_WR_MAX_BURST_LEN = 32,
    parameter int unsigned MAX_RD_OUTSTANDING   = 4
) (
    input  wire                                  clock,
    input  wire                                  reset,

    // 基址配置、排空中止与状态观测接口（对接 q1_soc_ctrl）
    input  wire                                  abort,
    input  wire [63:0]                           data_base_addr,
    output wire                                  dma_busy,
    output wire                                  axi_rd_err,
    output wire                                  axi_wr_err,

    // 来自 q1_core_top 的 Fetch 64-bit DMA 读通道（高优先级）
    input  wire                                  fetch_rd_cmd_valid,
    output wire                                  fetch_rd_cmd_ready,
    input  wire [CORE_ADDR_WIDTH-1:0]            fetch_rd_cmd_addr,
    input  wire [DMA_LEN_WIDTH-1:0]              fetch_rd_cmd_len,

    output wire                                  fetch_rd_data_valid,
    input  wire                                  fetch_rd_data_ready,
    output wire [DMA_DATA_WIDTH-1:0]             fetch_rd_data,
    output wire                                  fetch_rd_data_last,
    output wire                                  fetch_rd_err,

    // 来自 q1_core_top 的 Load 64-bit DMA 读通道（低优先级）
    input  wire                                  load_rd_cmd_valid,
    output wire                                  load_rd_cmd_ready,
    input  wire [CORE_ADDR_WIDTH-1:0]            load_rd_cmd_addr,
    input  wire [DMA_LEN_WIDTH-1:0]              load_rd_cmd_len,

    output wire                                  load_rd_data_valid,
    input  wire                                  load_rd_data_ready,
    output wire [DMA_DATA_WIDTH-1:0]             load_rd_data,
    output wire                                  load_rd_data_last,
    output wire                                  load_rd_err,

    // 来自 q1_core_top 的 Store 64-bit DMA 写通道（独占）
    input  wire                                  store_wr_cmd_valid,
    output wire                                  store_wr_cmd_ready,
    input  wire [CORE_ADDR_WIDTH-1:0]            store_wr_cmd_addr,
    input  wire [DMA_LEN_WIDTH-1:0]              store_wr_cmd_len,

    input  wire                                  store_wr_data_valid,
    output wire                                  store_wr_data_ready,
    input  wire [DMA_DATA_WIDTH-1:0]             store_wr_data,
    input  wire [(DMA_DATA_WIDTH/8)-1:0]         store_wr_data_strb,
    input  wire                                  store_wr_data_last,

    output wire                                  store_wr_done,
    output wire                                  store_wr_err,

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
    localparam int unsigned BEAT_BYTES  = DMA_DATA_WIDTH / 8;
    localparam int unsigned WR_BUF_PTRW = $clog2(AXI_WR_MAX_BURST_LEN);

    wire _unused_axi_inputs = &{
        1'b0,
        m_axi_gmem_BID,
        m_axi_gmem_BUSER,
        m_axi_gmem_RID,
        m_axi_gmem_RUSER,
        store_wr_data_last
    };

    // 计算单笔子突发长度（同时受剩余拍数、最大突发长度与 4KiB 边界约束）
    function automatic logic [8:0] calc_sub_burst(
        input logic [C_M_AXI_ADDR_WIDTH-1:0] addr,
        input logic [DMA_LEN_WIDTH-1:0]      rem_beats,
        input int unsigned                   max_burst
    );
        logic [9:0] beats_to_4k;
        logic [9:0] cap_a;
        logic [9:0] cap_b;
        beats_to_4k = 10'd512 - {1'b0, addr[11:3]};
        cap_a = (rem_beats > DMA_LEN_WIDTH'(max_burst)) ? 10'(max_burst) : rem_beats[9:0];
        cap_b = (cap_a > beats_to_4k) ? beats_to_4k : cap_a;
        return cap_b[8:0];
    endfunction

    // ------------------------------------------------------------------------
    // 读通道状态机（Fetch 高优先级 > Load 低优先级）
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        RD_IDLE = 2'd0,
        RD_AR   = 2'd1,
        RD_R    = 2'd2
    } rd_state_e;

    rd_state_e                     rd_state;
    logic                          rd_is_fetch_q;
    logic [C_M_AXI_ADDR_WIDTH-1:0] rd_addr_q;
    logic [DMA_LEN_WIDTH-1:0]      rd_rem_q;
    logic [8:0]                    rd_burst_len_q;
    logic                          rd_err_pulse_q;

    assign fetch_rd_cmd_ready = !reset && !abort && (rd_state == RD_IDLE);
    assign load_rd_cmd_ready  = !reset && !abort && (rd_state == RD_IDLE) && !fetch_rd_cmd_valid;

    wire rd_r_ready_sel = abort ? 1'b1 :
                          (rd_is_fetch_q ? fetch_rd_data_ready : load_rd_data_ready);

    assign m_axi_gmem_ARVALID  = (rd_state == RD_AR);
    assign m_axi_gmem_ARADDR   = rd_addr_q;
    assign m_axi_gmem_ARID     = '0;
    assign m_axi_gmem_ARUSER   = '0;
    assign m_axi_gmem_ARLEN    = 8'(rd_burst_len_q - 9'd1);
    assign m_axi_gmem_ARSIZE   = 3'd3; // 8 Bytes (64-bit)
    assign m_axi_gmem_ARBURST  = 2'b01; // INCR
    assign m_axi_gmem_ARLOCK   = 2'b00;
    assign m_axi_gmem_ARCACHE  = 4'b0011;
    assign m_axi_gmem_ARPROT   = 3'b000;
    assign m_axi_gmem_ARQOS    = 4'b0000;
    assign m_axi_gmem_ARREGION = 4'b0000;

    assign m_axi_gmem_RREADY   = (rd_state == RD_R) && rd_r_ready_sel;

    assign fetch_rd_data_valid = (rd_state == RD_R) && !abort &&  rd_is_fetch_q && m_axi_gmem_RVALID;
    assign load_rd_data_valid  = (rd_state == RD_R) && !abort && !rd_is_fetch_q && m_axi_gmem_RVALID;
    assign fetch_rd_data       = m_axi_gmem_RDATA;
    assign load_rd_data        = m_axi_gmem_RDATA;
    assign fetch_rd_data_last  = (rd_rem_q == DMA_LEN_WIDTH'(1));
    assign load_rd_data_last   = (rd_rem_q == DMA_LEN_WIDTH'(1));
    assign fetch_rd_err        = rd_err_pulse_q &&  rd_is_fetch_q;
    assign load_rd_err         = rd_err_pulse_q && !rd_is_fetch_q;
    assign axi_rd_err          = rd_err_pulse_q;

    wire [63:0] fetch_full_addr = data_base_addr + {{(64-CORE_ADDR_WIDTH){1'b0}}, fetch_rd_cmd_addr};
    wire [63:0] load_full_addr  = data_base_addr + {{(64-CORE_ADDR_WIDTH){1'b0}}, load_rd_cmd_addr};

    always_ff @(posedge clock) begin
        if (reset) begin
            rd_state       <= RD_IDLE;
            rd_is_fetch_q  <= 1'b0;
            rd_addr_q      <= '0;
            rd_rem_q       <= '0;
            rd_burst_len_q <= 9'd0;
            rd_err_pulse_q <= 1'b0;
        end else begin
            rd_err_pulse_q <= 1'b0;
            case (rd_state)
                RD_IDLE: begin
                    if (!abort) begin
                        if (fetch_rd_cmd_valid && (fetch_rd_cmd_len != '0)) begin
                            rd_is_fetch_q  <= 1'b1;
                            rd_addr_q      <= fetch_full_addr[C_M_AXI_ADDR_WIDTH-1:0];
                            rd_rem_q       <= fetch_rd_cmd_len;
                            rd_burst_len_q <= calc_sub_burst(
                                fetch_full_addr[C_M_AXI_ADDR_WIDTH-1:0],
                                fetch_rd_cmd_len,
                                AXI_RD_MAX_BURST_LEN
                            );
                            rd_state       <= RD_AR;
                        end else if (load_rd_cmd_valid && (load_rd_cmd_len != '0)) begin
                            rd_is_fetch_q  <= 1'b0;
                            rd_addr_q      <= load_full_addr[C_M_AXI_ADDR_WIDTH-1:0];
                            rd_rem_q       <= load_rd_cmd_len;
                            rd_burst_len_q <= calc_sub_burst(
                                load_full_addr[C_M_AXI_ADDR_WIDTH-1:0],
                                load_rd_cmd_len,
                                AXI_RD_MAX_BURST_LEN
                            );
                            rd_state       <= RD_AR;
                        end
                    end
                end

                RD_AR: begin
                    // 即使 abort 拉高也保持 ARVALID 稳定直至握手完成
                    if (m_axi_gmem_ARREADY) begin
                        rd_state <= RD_R;
                    end
                end

                RD_R: begin
                    if (m_axi_gmem_RVALID && m_axi_gmem_RREADY) begin
                        if (m_axi_gmem_RRESP != 2'b00) begin
                            rd_err_pulse_q <= 1'b1;
                        end
                        rd_rem_q  <= rd_rem_q - DMA_LEN_WIDTH'(1);
                        rd_addr_q <= rd_addr_q + C_M_AXI_ADDR_WIDTH'(BEAT_BYTES);
                        if (m_axi_gmem_RLAST) begin
                            if (abort || (rd_rem_q == DMA_LEN_WIDTH'(1))) begin
                                rd_state <= RD_IDLE;
                            end else begin
                                rd_burst_len_q <= calc_sub_burst(
                                    rd_addr_q + C_M_AXI_ADDR_WIDTH'(BEAT_BYTES),
                                    rd_rem_q - DMA_LEN_WIDTH'(1),
                                    AXI_RD_MAX_BURST_LEN
                                );
                                rd_state <= RD_AR;
                            end
                        end
                    end
                end

                default: rd_state <= RD_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // 写通道状态机（先缓存整笔 <=32 拍子突发，再独立发 AW/W 并收 B）
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        WR_IDLE = 2'd0,
        WR_FILL = 2'd1,
        WR_SEND = 2'd2,
        WR_B    = 2'd3
    } wr_state_e;

    wr_state_e                     wr_state;
    logic [C_M_AXI_ADDR_WIDTH-1:0] wr_addr_q;
    logic [DMA_LEN_WIDTH-1:0]      wr_rem_q;
    logic [8:0]                    wr_burst_len_q;
    logic [WR_BUF_PTRW:0]          wr_fill_cnt_q;
    logic [WR_BUF_PTRW:0]          wr_send_idx_q;
    logic                          wr_aw_done_q;
    logic                          wr_w_done_q;
    logic                          wr_cmd_err_q;
    logic                          wr_done_pulse_q;
    logic                          wr_done_err_q;
    logic                          wr_err_pulse_q;

    logic [DMA_DATA_WIDTH-1:0]     wr_buf_data [0:AXI_WR_MAX_BURST_LEN-1];
    logic [BEAT_BYTES-1:0]         wr_buf_strb [0:AXI_WR_MAX_BURST_LEN-1];

    wire [63:0] store_full_addr = data_base_addr + {{(64-CORE_ADDR_WIDTH){1'b0}}, store_wr_cmd_addr};

    assign store_wr_cmd_ready  = !reset && !abort && (wr_state == WR_IDLE);
    assign store_wr_data_ready = !reset && !abort && (wr_state == WR_FILL);

    assign m_axi_gmem_AWVALID  = (wr_state == WR_SEND) && !wr_aw_done_q;
    assign m_axi_gmem_AWADDR   = wr_addr_q;
    assign m_axi_gmem_AWID     = '0;
    assign m_axi_gmem_AWUSER   = '0;
    assign m_axi_gmem_AWLEN    = 8'(wr_burst_len_q - 9'd1);
    assign m_axi_gmem_AWSIZE   = 3'd3; // 8 Bytes (64-bit)
    assign m_axi_gmem_AWBURST  = 2'b01; // INCR
    assign m_axi_gmem_AWLOCK   = 2'b00;
    assign m_axi_gmem_AWCACHE  = 4'b0011;
    assign m_axi_gmem_AWPROT   = 3'b000;
    assign m_axi_gmem_AWQOS    = 4'b0000;
    assign m_axi_gmem_AWREGION = 4'b0000;

    assign m_axi_gmem_WVALID   = (wr_state == WR_SEND) && !wr_w_done_q;
    assign m_axi_gmem_WDATA    = wr_buf_data[wr_send_idx_q[WR_BUF_PTRW-1:0]];
    assign m_axi_gmem_WSTRB    = wr_buf_strb[wr_send_idx_q[WR_BUF_PTRW-1:0]];
    assign m_axi_gmem_WLAST    = ({3'd0, wr_send_idx_q} + 9'd1 == wr_burst_len_q);
    assign m_axi_gmem_WID      = '0;
    assign m_axi_gmem_WUSER    = '0;

    assign m_axi_gmem_BREADY   = (wr_state == WR_B);

    assign store_wr_done       = wr_done_pulse_q;
    assign store_wr_err        = wr_done_err_q;
    assign axi_wr_err          = wr_err_pulse_q;

    assign dma_busy            = (rd_state != RD_IDLE) || (wr_state != WR_IDLE);

    always_ff @(posedge clock) begin
        if (reset) begin
            wr_state        <= WR_IDLE;
            wr_addr_q       <= '0;
            wr_rem_q        <= '0;
            wr_burst_len_q  <= 9'd0;
            wr_fill_cnt_q   <= '0;
            wr_send_idx_q   <= '0;
            wr_aw_done_q    <= 1'b0;
            wr_w_done_q     <= 1'b0;
            wr_cmd_err_q    <= 1'b0;
            wr_done_pulse_q <= 1'b0;
            wr_done_err_q   <= 1'b0;
            wr_err_pulse_q  <= 1'b0;
        end else begin
            wr_done_pulse_q <= 1'b0;
            wr_err_pulse_q  <= 1'b0;

            case (wr_state)
                WR_IDLE: begin
                    if (!abort && store_wr_cmd_valid && (store_wr_cmd_len != '0)) begin
                        wr_addr_q      <= store_full_addr[C_M_AXI_ADDR_WIDTH-1:0];
                        wr_rem_q       <= store_wr_cmd_len;
                        wr_burst_len_q <= calc_sub_burst(
                            store_full_addr[C_M_AXI_ADDR_WIDTH-1:0],
                            store_wr_cmd_len,
                            AXI_WR_MAX_BURST_LEN
                        );
                        wr_fill_cnt_q  <= '0;
                        wr_cmd_err_q   <= 1'b0;
                        wr_state       <= WR_FILL;
                    end
                end

                WR_FILL: begin
                    // 尚未发 AW 前若收到 abort，直接丢弃未开始的子突发
                    if (abort) begin
                        wr_state <= WR_IDLE;
                    end else if (store_wr_data_valid) begin
                        wr_buf_data[wr_fill_cnt_q[WR_BUF_PTRW-1:0]] <= store_wr_data;
                        wr_buf_strb[wr_fill_cnt_q[WR_BUF_PTRW-1:0]] <= store_wr_data_strb;
                        if ({3'd0, wr_fill_cnt_q} + 9'd1 == wr_burst_len_q) begin
                            wr_send_idx_q <= '0;
                            wr_aw_done_q  <= 1'b0;
                            wr_w_done_q   <= 1'b0;
                            wr_state      <= WR_SEND;
                        end else begin
                            wr_fill_cnt_q <= wr_fill_cnt_q + (WR_BUF_PTRW+1)'(1);
                        end
                    end
                end

                WR_SEND: begin
                    // 整笔子突发已缓存完毕，即使 abort 也独立发完 AW/W
                    logic aw_done_next;
                    logic w_done_next;
                    aw_done_next = wr_aw_done_q || (m_axi_gmem_AWVALID && m_axi_gmem_AWREADY);
                    w_done_next  = wr_w_done_q  || (m_axi_gmem_WVALID  && m_axi_gmem_WREADY && m_axi_gmem_WLAST);

                    wr_aw_done_q <= aw_done_next;
                    wr_w_done_q  <= w_done_next;
                    if (m_axi_gmem_WVALID && m_axi_gmem_WREADY && !m_axi_gmem_WLAST) begin
                        wr_send_idx_q <= wr_send_idx_q + (WR_BUF_PTRW+1)'(1);
                    end
                    if (aw_done_next && w_done_next) begin
                        wr_state <= WR_B;
                    end
                end

                WR_B: begin
                    if (m_axi_gmem_BVALID && m_axi_gmem_BREADY) begin
                        logic b_is_err;
                        b_is_err = (m_axi_gmem_BRESP != 2'b00);
                        if (b_is_err) begin
                            wr_err_pulse_q <= 1'b1;
                            wr_cmd_err_q   <= 1'b1;
                        end

                        if (abort) begin
                            wr_state <= WR_IDLE;
                        end else if (wr_rem_q <= {7'd0, wr_burst_len_q}) begin
                            wr_done_pulse_q <= 1'b1;
                            wr_done_err_q   <= wr_cmd_err_q || b_is_err;
                            wr_state        <= WR_IDLE;
                        end else begin
                            logic [C_M_AXI_ADDR_WIDTH-1:0] next_addr;
                            logic [DMA_LEN_WIDTH-1:0]      next_rem;
                            next_addr      = wr_addr_q + C_M_AXI_ADDR_WIDTH'(wr_burst_len_q * BEAT_BYTES);
                            next_rem       = wr_rem_q - {7'd0, wr_burst_len_q};
                            wr_addr_q      <= next_addr;
                            wr_rem_q       <= next_rem;
                            wr_burst_len_q <= calc_sub_burst(next_addr, next_rem, AXI_WR_MAX_BURST_LEN);
                            wr_fill_cnt_q  <= '0;
                            wr_state       <= WR_FILL;
                        end
                    end
                end

                default: wr_state <= WR_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
