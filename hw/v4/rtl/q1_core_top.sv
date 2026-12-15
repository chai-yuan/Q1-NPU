`default_nettype none

// 协议无关的面积考核顶层。Ctrl 提交一次 launch，Core 独占该批上下文至结束。
// Fetch → Dispatch → {Load, Compute, VPU, Store}，引擎间仅经信号量和分区 SRAM 交接。
// Load → Wgt/Act → Compute → Acc → VPU → VSP → Store
// Load → VSP/PWL → VPU，VPU 也可将 Q8 回写 Act 的空闲区。
//
// FINISH 由顶层收尾。末指令已收到、队列全空、引擎均空闲且 DMA 无在途时才报 done。
// abort 当拍优先于一切提交，撤销核内请求、写使能、退休及 done，等待排空后同步复位。
// 外部 AXI 宽度、4 KiB 切分、错误汇总与排空均属 SoC 壳层。
module q1_core_top import q1_pkg::*; (
    input  wire               clock,
    input  wire               reset,
    input  wire               abort,
    input  wire               launch_valid,
    output wire               launch_ready,
    input  wire launch_t      launch,
    output wire core_status_t status,

    input  wire               dma_busy,
    output wire rd_req_t      fetch_req,
    input  wire rd_rsp_t      fetch_rsp,
    output wire rd_req_t      load_req,
    input  wire rd_rsp_t      load_rsp,
    output wire wr_req_t      store_req,
    input  wire wr_rsp_t      store_rsp
);
endmodule

`default_nettype wire
