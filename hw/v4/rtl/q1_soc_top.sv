`default_nettype none

/*
============================================================================
q1_soc_top (Q1-NPU v4 面向 SoC 接入的 AXI 顶层封装)
----------------------------------------------------------------------------
模块职责与设计边界：
- 将协议无关计算核心 q1_core_top 封装为标准 AXI IP，单时钟 ap_clk、同步低有效
  复位 ap_rst_n、中断输出 irq；对外暴露 32-bit AXI4-Lite 从口 (s_axi_control_*)
  与 64/128-bit 可配 AXI4 Full 主口 (m_axi_gmem_*)。
- 保留 WID 与双位 AWLOCK/ARLOCK 作为既有 SoC/IPI 接入层兼容侧带；所有全局地址
  重定位、位宽转换与 AXI 突发事务均收敛在 q1_soc_dma 内部，对核内完全透明。
- 内部集成三个顶层子模块：
  - q1_soc_ctrl：AXI4-Lite 控制状态寄存器、错误锁存、性能计数与中断；向 Core
    发起 launch，向 DMA 提供 data_base_addr，并统一编排 abort 与排空后 soft_reset
  - q1_core_top：协议无关 128-bit 计算核心（Fetch/Dispatch/Semaphore、Load/
    Compute/VPU/Store 四引擎与片上分区 1RW SRAM）
  - q1_soc_dma：两读一写单 ID AXI4 主口适配引擎（64/128-bit 位宽转换、4 KiB 与
    子突发切分、多 Outstanding 读写及 abort 安全排空）

内部模块拓扑：
                 s_axi_control_* (AXI4-Lite Slave, 32b)
                                   |
                                   v
                 +------------------------------------+
   irq <---------|            q1_soc_ctrl             |
                 |  (控制状态 / 错误码 / 性能计数器)   |
                 +--------+------------------+--------+
                          | launch / status  | data_base / dma_status
                          | abort / soft_rst | abort / soft_rst
                          v                  |
                 +-------------------+       |
                 |    q1_core_top    |       |
                 | (Q1-NPU v4 计算核) |       |
                 +--+------+------+--+       |
                    |      |      |          |
          fetch_req | load | store_req       |
                    v      v      v          v
                 +------------------------------------+
                 |             q1_soc_dma             |
                 | (128b<->64/128b + 多 Outstanding)  |
                 +-----------------+------------------+
                                   |
                                   v
                 m_axi_gmem_* (AXI4 Master, 64/128b)
============================================================================
*/
module q1_soc_top #(
    parameter int unsigned C_S_AXI_CONTROL_ADDR_WIDTH = 16,
    parameter int unsigned C_S_AXI_CONTROL_DATA_WIDTH = 32,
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
    input  wire                                    ap_clk,
    input  wire                                    ap_rst_n,
    output wire                                    irq,

    // AXI4-Lite
    input  wire                                    s_axi_control_AWVALID,
    output wire                                    s_axi_control_AWREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]   s_axi_control_AWADDR,
    input  wire                                    s_axi_control_WVALID,
    output wire                                    s_axi_control_WREADY,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]   s_axi_control_WDATA,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH/8-1:0] s_axi_control_WSTRB,
    output wire                                    s_axi_control_BVALID,
    input  wire                                    s_axi_control_BREADY,
    output wire [1:0]                              s_axi_control_BRESP,
    input  wire                                    s_axi_control_ARVALID,
    output wire                                    s_axi_control_ARREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]   s_axi_control_ARADDR,
    output wire                                    s_axi_control_RVALID,
    input  wire                                    s_axi_control_RREADY,
    output wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]   s_axi_control_RDATA,
    output wire [1:0]                              s_axi_control_RRESP,

    // AXI 写地址、写数据和响应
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

    // AXI 读地址和返回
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
    import q1_pkg::*;
    wire clock = ap_clk;
    wire ext_reset = !ap_rst_n;
    wire soft_reset, abort, launch_valid, launch_ready;
    wire reset = ext_reset || soft_reset;
    wire [63:0] data_base_addr;
    wire launch_t launch;
    wire core_status_t core_status;
    wire dma_status_t dma_status;
    wire rd_req_t fetch_req, load_req;
    wire rd_rsp_t fetch_rsp, load_rsp;
    wire wr_req_t store_req;
    wire wr_rsp_t store_rsp;
    q1_soc_ctrl #(
        .C_S_AXI_CONTROL_ADDR_WIDTH(C_S_AXI_CONTROL_ADDR_WIDTH),
        .C_S_AXI_CONTROL_DATA_WIDTH(C_S_AXI_CONTROL_DATA_WIDTH)
    ) u_ctrl (.*);
    q1_core_top u_core (
        .clock, .reset, .abort, .launch_valid, .launch_ready, .launch,
        .status(core_status), .dma_busy(dma_status.busy),
        .fetch_req, .fetch_rsp, .load_req, .load_rsp, .store_req, .store_rsp);
    q1_soc_dma #(
        .C_M_AXI_GMEM_ID_WIDTH(C_M_AXI_GMEM_ID_WIDTH),
        .C_M_AXI_GMEM_ADDR_WIDTH(C_M_AXI_GMEM_ADDR_WIDTH),
        .C_M_AXI_GMEM_DATA_WIDTH(C_M_AXI_GMEM_DATA_WIDTH),
        .C_M_AXI_GMEM_AWUSER_WIDTH(C_M_AXI_GMEM_AWUSER_WIDTH),
        .C_M_AXI_GMEM_ARUSER_WIDTH(C_M_AXI_GMEM_ARUSER_WIDTH),
        .C_M_AXI_GMEM_WUSER_WIDTH(C_M_AXI_GMEM_WUSER_WIDTH),
        .C_M_AXI_GMEM_RUSER_WIDTH(C_M_AXI_GMEM_RUSER_WIDTH),
        .C_M_AXI_GMEM_BUSER_WIDTH(C_M_AXI_GMEM_BUSER_WIDTH),
        .MAX_RD_OUTSTANDING(MAX_RD_OUTSTANDING),
        .MAX_WR_OUTSTANDING(MAX_WR_OUTSTANDING),
        .WR_FIFO_DEPTH(WR_FIFO_DEPTH)
    ) u_dma (.*);
endmodule

`default_nettype wire
