`default_nettype none

/*
============================================================================
q1_fetch_unit (Q1-NPU v4 信用制双缓冲取指与公共头校验单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 响应 start 脉冲（launch 握手拍）启动整批指令流取指，共取 launch.count 条
  128-bit 指令（含末尾唯一 OP_FINISH），每拍向 q1_dispatch 最多分派 1 条。
- 信用制双缓冲预取（最多 2 笔在途读命令，每笔最多 16 条）：
  - 仅在发出 fetch_req.cmd 时按 min_free 预留未入队条数（包含已呈递等待
    cmd_ready 的在途命令），随指令入队或 OP_FINISH 丢弃归还信用，避免重复预订；
  - 只要可用信用 >= 1 即允许推进；正常运行期间 fetch_req.data_ready 恒可接收，
    enq_valid 无二次反压握手。
- 公共头与边界校验（任意违规置位 decode_err，持平至复位）：
  - 校验 launch.count != 0、launch.addr 按 16 B 对齐、opcode 合法；
  - OP_SYNC 按 payload[1:0]（指令位 [11:10]）路由至对应队列；
  - OP_FINISH 必须唯一、恰好位于第 count 条且 pop_mask/push_mask 全零，不入队列，
    收到后拉高 finish_seen 并保持至下一次 start 或复位；
  - 一旦触发 decode_err 或收到 abort，当拍立即抑制 enq_valid、finish_seen 与
    后续取指命令请求。
- 性能观测：wait_dma 在取指活跃期（已 start、未 finish_seen、未 abort/decode_err）
  且存在待发或未收完读命令、但 fetch_rsp.data_valid == 0 时拉高。
============================================================================
*/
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
    output wire               decode_err,
    output wire               wait_dma
);
endmodule

`default_nettype wire
