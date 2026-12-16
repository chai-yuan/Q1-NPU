`default_nettype none

/*
============================================================================
q1_soc_ctrl (Q1-NPU v4 AXI4-Lite 控制寄存器、异常排空与性能计数器模块)
----------------------------------------------------------------------------
模块职责与设计边界：
- 提供宿主机侧 32-bit AXI4-Lite 从口寄存器映射，负责配置指令流起始偏移、
  指令条数、64-bit 全局基址 data_base_addr（要求 16 B 对齐）与中断使能，
  并通过 launch_valid/launch_ready 向 q1_core_top 提交任务；launch 握手后
  保持 data_base_addr 稳定直至本次任务结束。
- 非法 launch 参数（如 count == 0 或 addr 未按 16 B 对齐）交由前端 Fetch 统一
  校验并报 decode_err，本模块保持控制路径轻量。
- 统一编排异常与软复位排空状态机（IDLE -> RUN -> DRAIN -> IDLE）：
  - 汇总来自 Core（decode_err / sem_overflow / engine_fault[3:0]）与 DMA
    （rd_err / wr_err）的错误信号（均约定为持平至复位），任意错误在同拍均
    优先于 core_status.done 成功完成；
  - RUN 期间发生致命错误或收到软复位请求时置位 abort 停止接单，待
    dma_status.busy 撤销后输出 soft_reset 同步清空 Core 与 DMA，再回 IDLE；
  - IDLE 态且 dma_status.busy == 0 时收到软复位请求，直接输出单拍 soft_reset
    并清除软件可见状态寄存器，不滞留排空态；
  - ext_reset 为外部硬复位，独立于软件发起的排空流程。
- 依据 core_status 统计活跃周期、累计退休指令数（retire[3:0] 与 done）以及
  四引擎 active / wait_sem、Load/Store wait_dma 与 Fetch fetch_wait_dma 等
  性能事件，并按配置驱动 irq 中断。
============================================================================
*/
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
