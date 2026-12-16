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
    logic active, error_q, finished;
    logic [31:0] addr, left, remaining;
    logic [5:0] reserved;
    logic [1:0] outstanding;
    dma_cmd_t pending;
    queue_e route;
    logic illegal;
    wire run = active && !reset && !abort && !error_q;
    assign enq_insn = insn_t'(fetch_rsp.data);
    assign enq_queue = route;
    always_comb begin
        illegal = 0;
        route = Q_LOAD;
        case (enq_insn.opcode)
            OP_LOAD: route = Q_LOAD;
            OP_GEMM, OP_SET_CODEBOOK: route = Q_COMP;
            OP_VPU_CFG, OP_VPU_EXEC, OP_VPU_PROG: route = Q_VPU;
            OP_STORE: route = Q_STORE;
            OP_SYNC: route = queue_e'(enq_insn.payload[1:0]);
            OP_FINISH: illegal = |{enq_insn.pop_mask, enq_insn.push_mask};
            default: illegal = 1;
        endcase
    end
    wire receive = run && fetch_rsp.data_valid;
    wire tail = enq_insn.opcode == OP_FINISH;
    wire bad = receive && (illegal || (tail != (remaining == 1)));
    assign enq_valid = receive && !tail && !bad;
    assign finish_seen = finished && !start && !abort && !error_q;
    assign decode_err = error_q;
    assign fetch_req.data_ready = run;
    assign fetch_req.cmd = run && !bad ? pending : '0;
    assign wait_dma = run && (reserved != 0 || pending.valid) && !fetch_rsp.data_valid;

    // 呈递时一次性扣减信用，cmd_ready 仅释放呈递寄存器。
    wire [31:0] credit = 32'(min_free) - 32'(reserved);
    wire [31:0] room = credit < 16 ? credit : 16;
    wire [5:0] length = 6'(left < room ? left : room);
    wire book = run && (!pending.valid || fetch_rsp.cmd_ready) &&
                outstanding < 2 && length != 0 && !bad;
    always_ff @(posedge clock) begin
        if (reset || abort || start) begin
            active <= start && !reset && !abort;
            finished <= 0;
            pending.valid <= 0;
            outstanding <= 0;
            reserved <= 0;
            addr <= launch.addr;
            left <= launch.count;
            remaining <= launch.count;
            if (reset) error_q <= 0;
            else if (start && !abort && (launch.count == 0 || |launch.addr[3:0] ||
                33'(launch.count) > ((33'h100000000 - 33'(launch.addr)) >> 4))) error_q <= 1;
        end else if (run) begin
            if (bad) error_q <= 1;
            if (receive && tail && !bad) begin
                finished <= 1;
                active <= 0;
            end
            if (receive) remaining <= remaining - 1;
            if (book) begin
                pending <= '{valid:1'b1, addr:addr, beats:16'(length)};
                addr <= addr + (32'(length) << 4);
                left <= left - 32'(length);
            end else if (fetch_rsp.cmd_ready) pending.valid <= 0;
            reserved <= reserved + (book ? length : 0) - 6'(receive);
            outstanding <= outstanding + 2'(book) - 2'(receive && fetch_rsp.last);
        end
    end
endmodule

`default_nettype wire
