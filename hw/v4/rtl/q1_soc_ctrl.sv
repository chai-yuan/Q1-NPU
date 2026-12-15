`default_nettype none

// AXI4-Lite 控制、提交、错误锁存、性能事件计数与中断。状态按 Core 和 DMA 分组。
// launch 握手后保持地址基址至任务结束。异常或软复位请求先置 abort，停止接单，
// 等 dma_status.busy 撤销后再用 soft_reset 清核与 DMA。异常优先于成功完成。
// ext_reset 对应外部同步复位，独立于软件发起的排空。
module q1_soc_ctrl import q1_pkg::*; #(
    parameter int unsigned C_S_AXI_CONTROL_ADDR_WIDTH = 16,
    parameter int unsigned C_S_AXI_CONTROL_DATA_WIDTH = 32
) (
    input  wire                                    clock,
    input  wire                                    ext_reset,
    output wire                                    irq,
    output wire                                    abort,
    output wire                                    soft_reset,
    output wire                                    launch_valid,
    input  wire                                    launch_ready,
    output wire launch_t                           launch,
    output wire [63:0]                             data_base_addr,
    input  wire core_status_t                      core_status,
    input  wire dma_status_t                       dma_status,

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
    output wire [1:0]                              s_axi_control_RRESP
);
endmodule

`default_nettype wire
