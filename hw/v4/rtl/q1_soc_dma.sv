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
    parameter int unsigned C_M_AXI_GMEM_DATA_WIDTH   = 64,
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
endmodule

`default_nettype wire
