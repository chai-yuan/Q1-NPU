`default_nettype none

/*
============================================================================
q1_soc_dma (Q1-NPU v4 两读一写单 ID 多 Outstanding AXI4 主口适配引擎)
----------------------------------------------------------------------------
模块职责与设计边界：
- 桥接 q1_core_top 的两路 128-bit 顺序读口（fetch / load）与一路 128-bit 独占
  写口（store）至外部 64/128-bit m_axi_gmem_* AXI4 Full 主口。
- 统一完成全局基址重定位（full_addr = data_base_addr + cmd.addr，要求
  data_base_addr 按 16 B 对齐）、4 KiB 地址边界切分、最大子突发切分以及
  128b <-> 64/128b 总线位宽转换（64-bit 模式下小端低半 64b 在先）。
- 读通道（单 ARID=0 保序，上限 MAX_RD_OUTSTANDING）：
  - AR 按子突发固定优先服务 Fetch，Load 侧限制在途读总量不超过 2 KiB 以防
    Fetch 队头阻塞；
  - R 通道按在途队列顺序分流回 Fetch/Load，并按 Core 原命令边界生成 last。
- 写通道（上限 MAX_WR_OUTSTANDING）：
  - wr_req_t 的 cmd 与 data 独立握手，约定同一笔写命令的 cmd 握手必须先于或
    同拍于其首拍 data（允许 cmd 适度超前进入写命令队列）；
  - 写 FIFO 按 16 B 拍计深度（WR_FIFO_DEPTH，含 16-bit strb），凑齐整段子突发
    数据后才呈递该段 AW 与 W（两者独立握手）；收齐整条 Core 写命令全部子突发
    的成功 B 响应后输出单拍 store_rsp.done。
- 错误处理与 abort 安全排空契约：
  - 任意 RRESP 或 BRESP 非 OKAY 时，当拍立即置位内部错态，同步抑制
    store_rsp.done 与向 Core 转发后续坏 RDATA（杜绝抢跑退休），并将
    dma_status.rd_err / wr_err 持平至复位以触发 Ctrl 发起全局 abort；
  - 收到 abort 后立即停止接收 Core 新请求与写数据，严格保持已呈递的 AXI *VALID
    与已承诺的写子突发数据完成握手，收尽全部在途 R 与 B 响应且所有 *VALID 撤销
    后才拉低 dma_status.busy，供 Ctrl 安全施加 soft_reset。
============================================================================
*/
module q1_soc_dma import q1_pkg::*; #(
    parameter int unsigned C_M_AXI_GMEM_ID_WIDTH     = 8,
    parameter int unsigned C_M_AXI_GMEM_ADDR_WIDTH   = 32,
    parameter int unsigned C_M_AXI_GMEM_DATA_WIDTH   = 128,
    parameter int unsigned C_M_AXI_GMEM_AWUSER_WIDTH = 1,
    parameter int unsigned C_M_AXI_GMEM_ARUSER_WIDTH = 1,
    parameter int unsigned C_M_AXI_GMEM_WUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_GMEM_RUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_GMEM_BUSER_WIDTH  = 1,
    parameter int unsigned MAX_RD_OUTSTANDING        = 8,
    parameter int unsigned MAX_WR_OUTSTANDING        = 4,
    parameter int unsigned WR_FIFO_DEPTH             = 32
) (
    input  wire                                    clock,
    input  wire                                    reset,
    input  wire                                    abort,
    input  wire [63:0]                             data_base_addr,
    output wire dma_status_t                       dma_status,
    input  wire rd_req_t                           fetch_req,
    output wire rd_rsp_t                           fetch_rsp,
    input  wire rd_req_t                           load_req,
    output wire rd_rsp_t                           load_rsp,
    input  wire wr_req_t                           store_req,
    output wire wr_rsp_t                           store_rsp,

    output wire                                    m_axi_gmem_AWVALID,
    input  wire                                    m_axi_gmem_AWREADY,
    output wire [C_M_AXI_GMEM_ADDR_WIDTH-1:0]      m_axi_gmem_AWADDR,
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_AWID,
    output wire [C_M_AXI_GMEM_AWUSER_WIDTH-1:0]    m_axi_gmem_AWUSER,
    output wire [7:0]                              m_axi_gmem_AWLEN,
    output wire [2:0]                              m_axi_gmem_AWSIZE,
    output wire [1:0]                              m_axi_gmem_AWBURST,
    output wire [1:0]                              m_axi_gmem_AWLOCK,
    output wire [3:0]                              m_axi_gmem_AWCACHE,
    output wire [2:0]                              m_axi_gmem_AWPROT,
    output wire [3:0]                              m_axi_gmem_AWQOS,
    output wire [3:0]                              m_axi_gmem_AWREGION,
    output wire                                    m_axi_gmem_WVALID,
    input  wire                                    m_axi_gmem_WREADY,
    output wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]      m_axi_gmem_WDATA,
    output wire [C_M_AXI_GMEM_DATA_WIDTH/8-1:0]    m_axi_gmem_WSTRB,
    output wire                                    m_axi_gmem_WLAST,
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_WID,
    output wire [C_M_AXI_GMEM_WUSER_WIDTH-1:0]     m_axi_gmem_WUSER,
    input  wire                                    m_axi_gmem_BVALID,
    output wire                                    m_axi_gmem_BREADY,
    input  wire [1:0]                              m_axi_gmem_BRESP,
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_BID,
    input  wire [C_M_AXI_GMEM_BUSER_WIDTH-1:0]     m_axi_gmem_BUSER,

    output wire                                    m_axi_gmem_ARVALID,
    input  wire                                    m_axi_gmem_ARREADY,
    output wire [C_M_AXI_GMEM_ADDR_WIDTH-1:0]      m_axi_gmem_ARADDR,
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_ARID,
    output wire [C_M_AXI_GMEM_ARUSER_WIDTH-1:0]    m_axi_gmem_ARUSER,
    output wire [7:0]                              m_axi_gmem_ARLEN,
    output wire [2:0]                              m_axi_gmem_ARSIZE,
    output wire [1:0]                              m_axi_gmem_ARBURST,
    output wire [1:0]                              m_axi_gmem_ARLOCK,
    output wire [3:0]                              m_axi_gmem_ARCACHE,
    output wire [2:0]                              m_axi_gmem_ARPROT,
    output wire [3:0]                              m_axi_gmem_ARQOS,
    output wire [3:0]                              m_axi_gmem_ARREGION,
    input  wire                                    m_axi_gmem_RVALID,
    output wire                                    m_axi_gmem_RREADY,
    input  wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]      m_axi_gmem_RDATA,
    input  wire [1:0]                              m_axi_gmem_RRESP,
    input  wire                                    m_axi_gmem_RLAST,
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_RID,
    input  wire [C_M_AXI_GMEM_RUSER_WIDTH-1:0]     m_axi_gmem_RUSER
);
    localparam int DW = C_M_AXI_GMEM_DATA_WIDTH;
    localparam int AW = C_M_AXI_GMEM_ADDR_WIDTH;
    localparam int BYTES = DW/8;
    localparam int WR_LIMIT = WR_FIFO_DEPTH < 32 ? WR_FIFO_DEPTH : 32;
    localparam int FW = $clog2(WR_FIFO_DEPTH+1);
    localparam bit NARROW = DW == 64;
    initial begin
        if (DW != 64 && DW != 128) $fatal(1,"AXI data width must be 64 or 128");
        if (AW < 12 || AW > 64 || WR_FIFO_DEPTH < 1 ||
            MAX_RD_OUTSTANDING < 1 || MAX_WR_OUTSTANDING < 1) $fatal(1,"Invalid DMA geometry");
    end
    function automatic logic [8:0] burst(input logic [63:0] address,
                                          input logic [15:0] remaining,
                                          input logic [8:0] limit);
        logic [8:0] boundary, count;
        boundary = 9'd256 - 9'(address[11:4]);
        count = boundary < limit ? boundary : limit;
        return remaining < 16'(count) ? remaining[8:0] : count;
    endfunction
    function automatic logic [7:0] axi_len(input logic [8:0] count);
        return 8'(count << NARROW) - 1'b1;
    endfunction
    assign m_axi_gmem_AWID = '0;
    assign m_axi_gmem_AWUSER = '0;
    assign m_axi_gmem_AWSIZE = 3'($clog2(BYTES));
    assign m_axi_gmem_AWBURST = 2'b01;
    assign m_axi_gmem_AWLOCK = '0;
    assign m_axi_gmem_AWCACHE = 4'b0011;
    assign m_axi_gmem_AWPROT = '0;
    assign m_axi_gmem_AWQOS = '0;
    assign m_axi_gmem_AWREGION = '0;
    assign m_axi_gmem_WID = '0;
    assign m_axi_gmem_WUSER = '0;
    assign m_axi_gmem_ARID = '0;
    assign m_axi_gmem_ARUSER = '0;
    assign m_axi_gmem_ARSIZE = 3'($clog2(BYTES));
    assign m_axi_gmem_ARBURST = 2'b01;
    assign m_axi_gmem_ARLOCK = '0;
    assign m_axi_gmem_ARCACHE = 4'b0011;
    assign m_axi_gmem_ARPROT = '0;
    assign m_axi_gmem_ARQOS = '0;
    assign m_axi_gmem_ARREGION = '0;

    logic rd_err, wr_err;
    wire r_fire = m_axi_gmem_RVALID && m_axi_gmem_RREADY;
    wire b_fire = m_axi_gmem_BVALID && m_axi_gmem_BREADY;
    wire bad_r = r_fire && |m_axi_gmem_RRESP;
    wire bad_b = b_fire && |m_axi_gmem_BRESP;
    wire stop = abort || reset || rd_err || wr_err || bad_r || bad_b;
    always_ff @(posedge clock) begin
        if (reset) begin
            rd_err <= 0;
            wr_err <= 0;
        end else begin
            if (bad_r) rd_err <= 1;
            if (bad_b) wr_err <= 1;
        end
    end
    assign dma_status.rd_err = rd_err;
    assign dma_status.wr_err = wr_err;

    // 每路独立保存剩余命令，仲裁粒度为子突发。呈递 AR 即占用在途槽。
    logic [1:0][63:0] raddr;
    logic [1:0][15:0] rleft;
    logic [7:0] load_count;
    logic ar_valid;
    logic [AW-1:0] ar_addr;
    logic [7:0] ar_len;
    wire ar_slot, r_present, r_fetch, r_final;
    wire fetch = rleft[1] != 0;
    wire [8:0] rlen = burst(raddr[fetch],rleft[fetch],9'd64);
    wire issue_ar = !stop && (!ar_valid || m_axi_gmem_ARREADY) && ar_slot &&
                    (fetch || (rleft[0] != 0 && 9'(load_count)+rlen <= 128));
    wire final_ar = rleft[fetch] == 16'(rlen);
    assign fetch_rsp.cmd_ready = !stop && rleft[1] == 0;
    assign load_rsp.cmd_ready = !stop && rleft[0] == 0;
    assign m_axi_gmem_ARVALID = ar_valid;
    assign m_axi_gmem_ARADDR = ar_addr;
    assign m_axi_gmem_ARLEN = ar_len;
    q1_prim_fifo #(.WIDTH(2), .DEPTH(MAX_RD_OUTSTANDING)) u_ar (
        .clock, .reset, .in_valid(issue_ar), .in_ready(ar_slot), .in_data({fetch,final_ar}),
        .out_valid(r_present), .out_ready(r_fire && m_axi_gmem_RLAST),
        .out_data({r_fetch,r_final}), .free_count());

    // RREADY 只依赖本地缓冲空间。发生错误后继续接收总线余拍。
    logic r_half;
    logic [63:0] low;
    wire r_space, r_valid, to_fetch, cmd_last;
    wire beat_t assembled, r_data;
    wire full_word = !NARROW || r_half;
    wire r_take = r_valid && (to_fetch ? fetch_req.data_ready : load_req.data_ready);
    assign m_axi_gmem_RREADY = r_present && (abort || rd_err || wr_err || !full_word || r_space);
    if (NARROW) begin : g_read64
        assign assembled = {m_axi_gmem_RDATA,low};
    end else begin : g_read128
        assign assembled = m_axi_gmem_RDATA;
    end
    q1_prim_fifo #(.WIDTH(130), .DEPTH(2)) u_r (
        .clock, .reset(stop), .in_valid(r_fire && full_word && !stop), .in_ready(r_space),
        .in_data({r_fetch,r_final && m_axi_gmem_RLAST,assembled}),
        .out_valid(r_valid), .out_ready(r_take), .out_data({to_fetch,cmd_last,r_data}), .free_count());
    assign fetch_rsp.data_valid = !stop && r_valid && to_fetch;
    assign load_rsp.data_valid = !stop && r_valid && !to_fetch;
    assign fetch_rsp.data = r_data;
    assign load_rsp.data = r_data;
    assign fetch_rsp.last = cmd_last;
    assign load_rsp.last = cmd_last;
    always_ff @(posedge clock) begin
        if (reset) begin
            rleft <= '0;
            ar_valid <= 0;
            r_half <= 0;
            load_count <= 0;
        end else begin
            if (m_axi_gmem_ARREADY) ar_valid <= 0;
            if (issue_ar) begin
                ar_valid <= 1;
                ar_addr <= AW'(raddr[fetch]);
                ar_len <= axi_len(rlen);
                raddr[fetch] <= raddr[fetch] + (64'(rlen) << 4);
                rleft[fetch] <= rleft[fetch] - 16'(rlen);
            end
            if (fetch_req.cmd.valid && fetch_rsp.cmd_ready) begin
                raddr[1] <= data_base_addr + 64'(fetch_req.cmd.addr);
                rleft[1] <= fetch_req.cmd.beats;
            end
            if (load_req.cmd.valid && load_rsp.cmd_ready) begin
                raddr[0] <= data_base_addr + 64'(load_req.cmd.addr);
                rleft[0] <= load_req.cmd.beats;
            end
            if (r_fire) begin
                low <= m_axi_gmem_RDATA[63:0];
                r_half <= NARROW && !r_half;
            end
            load_count <= load_count + (issue_ar && !fetch ? rlen[7:0] : 0) -
                          8'(r_take && !to_fetch);
            if (stop) rleft <= '0;
        end
    end

    // 写命令与数据分别排队。仅在整段数据到齐时承诺该段，B 队列保留原命令边界。
    wire cmd_space, cmd_queued, data_space, data_present, b_space, b_pending, b_last;
    wire [FW-1:0] free_words;
    wire [31:0] w_offset;
    wire [15:0] w_beats, w_strb;
    wire beat_t w_data;
    logic [63:0] waddr;
    logic [15:0] wleft;
    logic aw_valid, w_valid, w_half;
    logic [AW-1:0] aw_addr;
    logic [7:0] aw_len, w_rem;
    wire w_fire = w_valid && m_axi_gmem_WREADY;
    wire pop_data = w_fire && (!NARROW || w_half);
    wire [8:0] wlen = burst(waddr,wleft,9'(WR_LIMIT));
    wire take_cmd = !stop && wleft == 0 && cmd_queued;
    wire issue_aw = !stop && wleft != 0 && b_space && data_present &&
                    (!aw_valid || m_axi_gmem_AWREADY) &&
                    (!w_valid || (w_fire && w_rem == 0)) &&
                    WR_FIFO_DEPTH - 32'(free_words) >= 32'(wlen) + 32'(pop_data);
    assign store_rsp.cmd_ready = cmd_space && !stop;
    assign store_rsp.data_ready = data_space && !stop;
    assign store_rsp.done = b_fire && b_last && !stop;
    q1_prim_fifo #(.WIDTH(48), .DEPTH(MAX_WR_OUTSTANDING)) u_commands (
        .clock, .reset(stop), .in_valid(store_req.cmd.valid && !stop), .in_ready(cmd_space),
        .in_data({store_req.cmd.addr,store_req.cmd.beats}), .out_valid(cmd_queued),
        .out_ready(take_cmd), .out_data({w_offset,w_beats}), .free_count());
    q1_prim_fifo #(.WIDTH(144), .DEPTH(WR_FIFO_DEPTH)) u_w (
        .clock, .reset, .in_valid(store_req.data_valid && !stop), .in_ready(data_space),
        .in_data({store_req.strb,store_req.data}), .out_valid(data_present),
        .out_ready(pop_data), .out_data({w_strb,w_data}), .free_count(free_words));
    q1_prim_fifo #(.WIDTH(1), .DEPTH(MAX_WR_OUTSTANDING)) u_b (
        .clock, .reset, .in_valid(issue_aw), .in_ready(b_space), .in_data(wleft == 16'(wlen)),
        .out_valid(b_pending), .out_ready(b_fire), .out_data(b_last), .free_count());
    assign m_axi_gmem_BREADY = b_pending;
    assign m_axi_gmem_AWVALID = aw_valid;
    assign m_axi_gmem_AWADDR = aw_addr;
    assign m_axi_gmem_AWLEN = aw_len;
    assign m_axi_gmem_WVALID = w_valid;
    assign m_axi_gmem_WLAST = w_rem == 0;
    if (NARROW) begin : g_narrow
        assign m_axi_gmem_WDATA = w_half ? w_data[127:64] : w_data[63:0];
        assign m_axi_gmem_WSTRB = w_half ? w_strb[15:8] : w_strb[7:0];
    end else begin : g_wide
        assign m_axi_gmem_WDATA = w_data;
        assign m_axi_gmem_WSTRB = w_strb;
    end
    always_ff @(posedge clock) begin
        if (reset) begin
            wleft <= 0;
            aw_valid <= 0;
            w_valid <= 0;
            w_half <= 0;
        end else begin
            if (m_axi_gmem_AWREADY) aw_valid <= 0;
            if (w_fire) begin
                w_half <= NARROW && !w_half;
                w_rem <= w_rem-1'b1;
                if (w_rem == 0) w_valid <= 0;
            end
            if (take_cmd) begin
                waddr <= data_base_addr + 64'(w_offset);
                wleft <= w_beats;
            end
            if (issue_aw) begin
                aw_valid <= 1;
                aw_addr <= AW'(waddr);
                aw_len <= axi_len(wlen);
                w_valid <= 1;
                w_rem <= axi_len(wlen);
                wleft <= wleft - 16'(wlen);
                waddr <= waddr + (64'(wlen) << 4);
            end
            if (stop) wleft <= 0;
        end
    end
    assign dma_status.busy = ar_valid || r_present || aw_valid || w_valid || b_pending ||
        (!(abort || rd_err || wr_err) && (|rleft || r_valid || cmd_queued || wleft != 0 || data_present));
endmodule

`default_nettype wire
