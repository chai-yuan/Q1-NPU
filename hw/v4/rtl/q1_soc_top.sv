`default_nettype none

// SoC 接入顶层。沿用 v3 仿真侧端口名和兼容侧带，外部数据口可选 64 或 128 位。
// ap_clk 单时钟，ap_rst_n 同步低有效。Ctrl 驱动 Core 和 DMA 的 launch、abort 与复位。
// 地址重定位及 AXI 事务只在 DMA 内可见。WID 和双位 LOCK 为现有接入层兼容端口。
module q1_soc_top #(
    parameter int unsigned C_S_AXI_CONTROL_ADDR_WIDTH = 16,
    parameter int unsigned C_S_AXI_CONTROL_DATA_WIDTH = 32,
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
endmodule

`default_nettype wire
