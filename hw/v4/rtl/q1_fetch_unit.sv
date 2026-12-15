`default_nettype none

// 取指、校验公共头、按 opcode 分流。start 为 launch 握手脉冲，含 FINISH 共 count 条。
// 最多两笔在途，每笔最多 16 条。仅在发命令时预留不超过 min_free 的未入队条数，
// 包括已呈递且等待 ready 的命令，入队或丢弃时归还，避免重复预订。
// 一条信用也允许前进。正常运行始终能接收 R，每拍至多一次 enq，无二次握手。
// SYNC 由 payload[1:0] 选队列。唯一 FINISH 必须位于末尾且掩码为零，不入队。
// finish_seen 保持至下一次 start 或复位。非法头、长度或结束位置报 decode_err。
module q1_fetch_unit import q1_pkg::*; #(
    parameter int unsigned FIFO_DEPTH = 16
) (
    input  wire               clock,
    input  wire               reset,
    input  wire               abort,
    input  wire               start,
    input  wire launch_t      launch,
    output wire rd_req_t      fetch_req,
    input  wire rd_rsp_t      fetch_rsp,

    input  wire [$clog2(FIFO_DEPTH+1)-1:0] min_free,
    output wire               enq_valid,
    output wire queue_e       enq_queue,
    output wire insn_t        enq_insn,
    output wire               finish_seen,
    output wire               decode_err
);
endmodule

`default_nettype wire
