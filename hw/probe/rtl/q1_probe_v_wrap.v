`default_nettype none

/*
============================================================================
q1_probe_v_wrap (纯 Verilog-2001 Vivado Block Design 顶层包装)
----------------------------------------------------------------------------
用于无头 Vivado Block Design (`create_bd_cell -type module -reference q1_probe_v_wrap`)：
- 解决 Vivado IPI 不支持直接引用 SystemVerilog 顶层模块的限制；
- 通过 X_INTERFACE_INFO 属性让 Vivado 自动识别 ap_clk / ap_rst_n / irq、
  s_axi_control (AXI4-Lite Slave) 与 m_axi_gmem (AXI4 Full Master)；
- 默认 C_M_AXI_GMEM_ADDR_WIDTH = 40 以覆盖 Zynq UltraScale+ 全部 4GB DDR4 空间；
- 等板卡与驱动调通后，只需将内部例化文件从 hw/probe/rtl/ 替换为 hw/v3/rtl/
  即可无缝点亮 Q1-NPU v3。
============================================================================
*/
module q1_probe_v_wrap #(
    parameter C_S_AXI_CONTROL_ADDR_WIDTH = 16,
    parameter C_S_AXI_CONTROL_DATA_WIDTH = 32,
    parameter C_M_AXI_GMEM_ID_WIDTH      = 8,
    parameter C_M_AXI_GMEM_ADDR_WIDTH    = 40,
    parameter C_M_AXI_GMEM_DATA_WIDTH    = 64,
    parameter C_M_AXI_GMEM_AWUSER_WIDTH  = 1,
    parameter C_M_AXI_GMEM_ARUSER_WIDTH  = 1,
    parameter C_M_AXI_GMEM_WUSER_WIDTH   = 1,
    parameter C_M_AXI_GMEM_RUSER_WIDTH   = 1,
    parameter C_M_AXI_GMEM_BUSER_WIDTH   = 1
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 ap_clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi_control:m_axi_gmem, ASSOCIATED_RESET ap_rst_n" *)
    input  wire                                       ap_clk,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 ap_rst_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                                       ap_rst_n,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire                                       irq,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWVALID" *)
    output wire                                       m_axi_gmem_AWVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWREADY" *)
    input  wire                                       m_axi_gmem_AWREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWADDR" *)
    output wire [C_M_AXI_GMEM_ADDR_WIDTH-1:0]         m_axi_gmem_AWADDR,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWID" *)
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_AWID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWUSER" *)
    output wire [C_M_AXI_GMEM_AWUSER_WIDTH-1:0]       m_axi_gmem_AWUSER,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWLEN" *)
    output wire [7:0]                                 m_axi_gmem_AWLEN,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWSIZE" *)
    output wire [2:0]                                 m_axi_gmem_AWSIZE,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWBURST" *)
    output wire [1:0]                                 m_axi_gmem_AWBURST,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWLOCK" *)
    output wire [1:0]                                 m_axi_gmem_AWLOCK,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWCACHE" *)
    output wire [3:0]                                 m_axi_gmem_AWCACHE,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWPROT" *)
    output wire [2:0]                                 m_axi_gmem_AWPROT,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWQOS" *)
    output wire [3:0]                                 m_axi_gmem_AWQOS,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem AWREGION" *)
    output wire [3:0]                                 m_axi_gmem_AWREGION,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem WVALID" *)
    output wire                                       m_axi_gmem_WVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem WREADY" *)
    input  wire                                       m_axi_gmem_WREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem WDATA" *)
    output wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]         m_axi_gmem_WDATA,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem WSTRB" *)
    output wire [(C_M_AXI_GMEM_DATA_WIDTH/8)-1:0]     m_axi_gmem_WSTRB,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem WLAST" *)
    output wire                                       m_axi_gmem_WLAST,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem WUSER" *)
    output wire [C_M_AXI_GMEM_WUSER_WIDTH-1:0]        m_axi_gmem_WUSER,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem BVALID" *)
    input  wire                                       m_axi_gmem_BVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem BREADY" *)
    output wire                                       m_axi_gmem_BREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem BRESP" *)
    input  wire [1:0]                                 m_axi_gmem_BRESP,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem BID" *)
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_BID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem BUSER" *)
    input  wire [C_M_AXI_GMEM_BUSER_WIDTH-1:0]        m_axi_gmem_BUSER,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARVALID" *)
    output wire                                       m_axi_gmem_ARVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARREADY" *)
    input  wire                                       m_axi_gmem_ARREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARADDR" *)
    output wire [C_M_AXI_GMEM_ADDR_WIDTH-1:0]         m_axi_gmem_ARADDR,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARID" *)
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_ARID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARUSER" *)
    output wire [C_M_AXI_GMEM_ARUSER_WIDTH-1:0]       m_axi_gmem_ARUSER,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARLEN" *)
    output wire [7:0]                                 m_axi_gmem_ARLEN,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARSIZE" *)
    output wire [2:0]                                 m_axi_gmem_ARSIZE,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARBURST" *)
    output wire [1:0]                                 m_axi_gmem_ARBURST,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARLOCK" *)
    output wire [1:0]                                 m_axi_gmem_ARLOCK,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARCACHE" *)
    output wire [3:0]                                 m_axi_gmem_ARCACHE,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARPROT" *)
    output wire [2:0]                                 m_axi_gmem_ARPROT,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARQOS" *)
    output wire [3:0]                                 m_axi_gmem_ARQOS,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem ARREGION" *)
    output wire [3:0]                                 m_axi_gmem_ARREGION,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem RVALID" *)
    input  wire                                       m_axi_gmem_RVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem RREADY" *)
    output wire                                       m_axi_gmem_RREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem RDATA" *)
    input  wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]         m_axi_gmem_RDATA,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem RRESP" *)
    input  wire [1:0]                                 m_axi_gmem_RRESP,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem RLAST" *)
    input  wire                                       m_axi_gmem_RLAST,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem RID" *)
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_RID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_gmem RUSER" *)
    input  wire [C_M_AXI_GMEM_RUSER_WIDTH-1:0]        m_axi_gmem_RUSER,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control AWVALID" *)
    input  wire                                       s_axi_control_AWVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control AWREADY" *)
    output wire                                       s_axi_control_AWREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control AWADDR" *)
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]      s_axi_control_AWADDR,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control WVALID" *)
    input  wire                                       s_axi_control_WVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control WREADY" *)
    output wire                                       s_axi_control_WREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control WDATA" *)
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]      s_axi_control_WDATA,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control WSTRB" *)
    input  wire [(C_S_AXI_CONTROL_DATA_WIDTH/8)-1:0]  s_axi_control_WSTRB,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control BVALID" *)
    output wire                                       s_axi_control_BVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control BREADY" *)
    input  wire                                       s_axi_control_BREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control BRESP" *)
    output wire [1:0]                                 s_axi_control_BRESP,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control ARVALID" *)
    input  wire                                       s_axi_control_ARVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control ARREADY" *)
    output wire                                       s_axi_control_ARREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control ARADDR" *)
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]      s_axi_control_ARADDR,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control RVALID" *)
    output wire                                       s_axi_control_RVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control RREADY" *)
    input  wire                                       s_axi_control_RREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control RDATA" *)
    output wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]      s_axi_control_RDATA,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_control RRESP" *)
    output wire [1:0]                                 s_axi_control_RRESP
);
    wire [C_M_AXI_GMEM_ID_WIDTH-1:0] unused_wid;

    q1_soc_top #(
        .C_S_AXI_CONTROL_ADDR_WIDTH (C_S_AXI_CONTROL_ADDR_WIDTH),
        .C_S_AXI_CONTROL_DATA_WIDTH (C_S_AXI_CONTROL_DATA_WIDTH),
        .C_M_AXI_GMEM_ID_WIDTH      (C_M_AXI_GMEM_ID_WIDTH),
        .C_M_AXI_GMEM_ADDR_WIDTH    (C_M_AXI_GMEM_ADDR_WIDTH),
        .C_M_AXI_GMEM_DATA_WIDTH    (C_M_AXI_GMEM_DATA_WIDTH),
        .C_M_AXI_GMEM_AWUSER_WIDTH  (C_M_AXI_GMEM_AWUSER_WIDTH),
        .C_M_AXI_GMEM_ARUSER_WIDTH  (C_M_AXI_GMEM_ARUSER_WIDTH),
        .C_M_AXI_GMEM_WUSER_WIDTH   (C_M_AXI_GMEM_WUSER_WIDTH),
        .C_M_AXI_GMEM_RUSER_WIDTH   (C_M_AXI_GMEM_RUSER_WIDTH),
        .C_M_AXI_GMEM_BUSER_WIDTH   (C_M_AXI_GMEM_BUSER_WIDTH)
    ) u_q1_soc_top (
        .ap_clk                (ap_clk),
        .ap_rst_n              (ap_rst_n),
        .irq                   (irq),

        .m_axi_gmem_AWVALID    (m_axi_gmem_AWVALID),
        .m_axi_gmem_AWREADY    (m_axi_gmem_AWREADY),
        .m_axi_gmem_AWADDR     (m_axi_gmem_AWADDR),
        .m_axi_gmem_AWID       (m_axi_gmem_AWID),
        .m_axi_gmem_AWUSER     (m_axi_gmem_AWUSER),
        .m_axi_gmem_AWLEN      (m_axi_gmem_AWLEN),
        .m_axi_gmem_AWSIZE     (m_axi_gmem_AWSIZE),
        .m_axi_gmem_AWBURST    (m_axi_gmem_AWBURST),
        .m_axi_gmem_AWLOCK     (m_axi_gmem_AWLOCK),
        .m_axi_gmem_AWCACHE    (m_axi_gmem_AWCACHE),
        .m_axi_gmem_AWPROT     (m_axi_gmem_AWPROT),
        .m_axi_gmem_AWQOS      (m_axi_gmem_AWQOS),
        .m_axi_gmem_AWREGION   (m_axi_gmem_AWREGION),

        .m_axi_gmem_WVALID     (m_axi_gmem_WVALID),
        .m_axi_gmem_WREADY     (m_axi_gmem_WREADY),
        .m_axi_gmem_WDATA      (m_axi_gmem_WDATA),
        .m_axi_gmem_WSTRB      (m_axi_gmem_WSTRB),
        .m_axi_gmem_WLAST      (m_axi_gmem_WLAST),
        .m_axi_gmem_WID        (unused_wid),
        .m_axi_gmem_WUSER      (m_axi_gmem_WUSER),

        .m_axi_gmem_BVALID     (m_axi_gmem_BVALID),
        .m_axi_gmem_BREADY     (m_axi_gmem_BREADY),
        .m_axi_gmem_BRESP      (m_axi_gmem_BRESP),
        .m_axi_gmem_BID        (m_axi_gmem_BID),
        .m_axi_gmem_BUSER      (m_axi_gmem_BUSER),

        .m_axi_gmem_ARVALID    (m_axi_gmem_ARVALID),
        .m_axi_gmem_ARREADY    (m_axi_gmem_ARREADY),
        .m_axi_gmem_ARADDR     (m_axi_gmem_ARADDR),
        .m_axi_gmem_ARID       (m_axi_gmem_ARID),
        .m_axi_gmem_ARUSER     (m_axi_gmem_ARUSER),
        .m_axi_gmem_ARLEN      (m_axi_gmem_ARLEN),
        .m_axi_gmem_ARSIZE     (m_axi_gmem_ARSIZE),
        .m_axi_gmem_ARBURST    (m_axi_gmem_ARBURST),
        .m_axi_gmem_ARLOCK     (m_axi_gmem_ARLOCK),
        .m_axi_gmem_ARCACHE    (m_axi_gmem_ARCACHE),
        .m_axi_gmem_ARPROT     (m_axi_gmem_ARPROT),
        .m_axi_gmem_ARQOS      (m_axi_gmem_ARQOS),
        .m_axi_gmem_ARREGION   (m_axi_gmem_ARREGION),

        .m_axi_gmem_RVALID     (m_axi_gmem_RVALID),
        .m_axi_gmem_RREADY     (m_axi_gmem_RREADY),
        .m_axi_gmem_RDATA      (m_axi_gmem_RDATA),
        .m_axi_gmem_RRESP      (m_axi_gmem_RRESP),
        .m_axi_gmem_RLAST      (m_axi_gmem_RLAST),
        .m_axi_gmem_RID        (m_axi_gmem_RID),
        .m_axi_gmem_RUSER      (m_axi_gmem_RUSER),

        .s_axi_control_AWVALID (s_axi_control_AWVALID),
        .s_axi_control_AWREADY (s_axi_control_AWREADY),
        .s_axi_control_AWADDR  (s_axi_control_AWADDR),

        .s_axi_control_WVALID  (s_axi_control_WVALID),
        .s_axi_control_WREADY  (s_axi_control_WREADY),
        .s_axi_control_WDATA   (s_axi_control_WDATA),
        .s_axi_control_WSTRB   (s_axi_control_WSTRB),

        .s_axi_control_BVALID  (s_axi_control_BVALID),
        .s_axi_control_BREADY  (s_axi_control_BREADY),
        .s_axi_control_BRESP   (s_axi_control_BRESP),

        .s_axi_control_ARVALID (s_axi_control_ARVALID),
        .s_axi_control_ARREADY (s_axi_control_ARREADY),
        .s_axi_control_ARADDR  (s_axi_control_ARADDR),

        .s_axi_control_RVALID  (s_axi_control_RVALID),
        .s_axi_control_RREADY  (s_axi_control_RREADY),
        .s_axi_control_RDATA   (s_axi_control_RDATA),
        .s_axi_control_RRESP   (s_axi_control_RRESP)
    );
endmodule

`default_nettype wire
