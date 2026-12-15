`default_nettype none

// OP_STORE / SYNC。只从 VSP 连续取 16 B 字，行尾有效字节经 strb 标记。
// 连续且整拍的行可合并，其余按行发命令。读 SRAM 前须为固定延迟返回预留位置，
// DMA 停顿时保持数据、strb 和 last。跨行可连续送数，不逐行等待写响应。
// 一次只处理一条 STORE，收齐该指令所有命令的 done 才退休并释放 VSP。
module q1_store_engine import q1_pkg::*; (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    output wire vsp_rd_t        vsp_rd,
    input  wire beat_t          vsp_data,
    output wire wr_req_t        store_req,
    input  wire wr_rsp_t        store_rsp
);
endmodule

`default_nettype wire
