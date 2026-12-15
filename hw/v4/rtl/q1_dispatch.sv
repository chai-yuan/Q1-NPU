`default_nettype none

// 四条顺序队列和 q1_semaphore_unit 的边界。按 queue_e 索引，可同拍发射四条。
// min_free 为当前四队列可用条目数的最小值，含宽立即数的存放能力。
// 对外恢复完整 insn_t，保留位补零。配置指令与普通指令同序，不在取指时生效。
// 仅当队首全部依赖满足才置 cmd_valid，握手当拍出队并原子 pop。
// 引擎按序报告 retire 和对应 push_mask。SYNC 同样送给目标引擎，等旧工作排空。
// empty 仅表示队列空，不含在途工作。start 时初始化本次提交的队列和信号量。
module q1_dispatch import q1_pkg::*; #(
    parameter int unsigned FIFO_DEPTH = 16
) (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 start,
    input  wire                 enq_valid,
    input  wire queue_e         enq_queue,
    input  wire insn_t          enq_insn,
    output wire [$clog2(FIFO_DEPTH+1)-1:0] min_free,
    output wire [3:0]           empty,
    output wire [3:0]           wait_sem,
    output wire                 sem_overflow,

    output wire [3:0]           cmd_valid,
    input  wire [3:0]           cmd_ready,
    output wire insn_t [3:0]    cmd,
    input  wire engine_status_t [3:0] status
);
endmodule

`default_nettype wire
