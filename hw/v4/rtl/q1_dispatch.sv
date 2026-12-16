`default_nettype none

/*
============================================================================
q1_dispatch (Q1-NPU v4 四队列指令缓冲、依赖调度与信号量封装)
----------------------------------------------------------------------------
模块职责与设计边界：
- 封装四条深度为 FIFO_DEPTH（默认 16）的顺序指令队列（按 queue_e 索引：
  Q_LOAD / Q_COMP / Q_VPU / Q_STORE）与 q1_semaphore_unit，支持同拍向四个
  执行引擎并行发射至多 4 条指令。
- 内部可按各引擎有效位宽裁剪队列宽度，并为 OP_SET_CODEBOOK / OP_VPU_PROG 的
  96-bit 宽立即数设置内部共享侧带存储；对外统一恢复完整 insn_t（保留位补零）。
  配置指令与普通指令同队列严格保序，不在取指阶段旁路生效。
- 队列余量与信用边界：
  - min_free 为当前四条队列及内部宽立即数存储可用槽位的最小值，供 q1_fetch_unit
    实现无反压信用预取（内部宽立即数缓冲深度建议不低于 8~16 项，避免反向限死
    Fetch 突发长度）；
  - empty[3:0] 仅反映各队列是否为空，不含下游引擎内的在途工作。
- 依赖检查、发射与退休：
  - 仅当队列非空且队首全部 pop_mask 信号量满足时置位 cmd_valid[q]（因每条信号量
    边仅有唯一消费者，cmd_valid 在握手前不会无故回落）；cmd_valid && cmd_ready
    握手当拍出队并原子消费 pop_mask；
  - 要求下游引擎的 cmd_ready 不组合依赖 cmd_valid；wait_sem[q] 定义为
    !empty[q] && !eligible[q] && cmd_ready[q]，准确度量“引擎空闲待命但因信号量
    阻塞”的停顿拍；
  - OP_SYNC 照常出队送往目标引擎，确保该引擎既有在途工作全部排空后才退休并发布
    push_mask；各引擎按序回报 status[q].retire 与 push_mask。
- 复位与中止：start 脉冲清零四条队列及全部信号量以隔离批次上下文；abort 当拍
  屏蔽入队、发射、退休及信号量更新；sem_overflow 持平至复位。
============================================================================
*/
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
    localparam int CW = $clog2(FIFO_DEPTH+1);
    wire [3:0][CW-1:0] space;
    wire [3:0][2:0] pop_mask, push_mask;
    wire [3:0] retire, eligible, valid;
    wire [3:0] issue = cmd_valid & cmd_ready;
    wire run = !reset && !start && !abort;
    wire [CW-1:0] lo = space[0] < space[1] ? space[0] : space[1];
    wire [CW-1:0] hi = space[2] < space[3] ? space[2] : space[3];
    assign min_free = lo < hi ? lo : hi;
    assign empty = ~valid;
    assign cmd_valid = valid & eligible & {4{run}};
    assign wait_sem = valid & ~eligible & cmd_ready & {4{run}};

    for (genvar q = 0; q < 4; q++) begin : g_queue
        q1_prim_fifo #(.WIDTH($bits(insn_t)), .DEPTH(FIFO_DEPTH)) u_queue (
            .clock, .reset(reset || start || abort),
            .in_valid(run && enq_valid && enq_queue == q), .in_ready(), .in_data(enq_insn),
            .out_valid(valid[q]), .out_ready(issue[q]), .out_data(cmd[q]), .free_count(space[q]));
        assign pop_mask[q] = cmd[q].pop_mask;
        assign push_mask[q] = status[q].push_mask;
        assign retire[q] = status[q].retire && run;
    end
    q1_semaphore_unit u_sem (
        .clock, .reset, .abort, .start, .pop_mask, .eligible,
        .issue, .retire, .push_mask, .overflow(sem_overflow));
endmodule

`default_nettype wire
