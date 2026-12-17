`default_nettype none

/*
============================================================================
q1_core_top (Q1-NPU v4 协议无关 128-bit 计算核心与面积考核顶层)
----------------------------------------------------------------------------
模块职责与设计边界：
- 组装 Q1-NPU v4 协议无关计算核心的全部功能子模块与片上分区 1RW SRAM，对外仅
  暴露任务提交/状态口（对接 q1_soc_ctrl）、dma_busy 保险门控，以及三路固定
  128-bit 顺序流式外部搬运口（fetch_req/rsp、load_req/rsp、store_req/rsp）。
- 外部 AXI 位宽转换、4 KiB 切分、全局基址重定位、错误汇总与排空编排均属 SoC
  壳层，本核不引入跨平台架构参数分叉。
- 内部包含前端与四大解耦执行引擎，引擎间仅通过 12 路全连接信号量与分区 1RW
  SRAM 交接（片上访存冲突由指令流调度规避，存储口无反压）：
  - 前端：q1_fetch_unit（信用制双缓冲取指与公共头校验）、q1_dispatch（四条
    16 项顺序队列 + q1_semaphore_unit）
  - 四大执行引擎：q1_load_engine、q1_compute_engine、q1_vpu_engine、
    q1_store_engine
  - 片上存储：Wgt (2区)、Act (2区 Data+Scale)、Acc (2区)、VSP (4 Bank) 与
    VPU 内置 PWL LUT / IMEM
- 任务收尾与异常/中止契约：
  - Ctrl 通过 launch_valid/launch_ready 提交单批上下文，Core 独占至结束；
  - OP_FINISH 不入队列而由本顶层统一收尾：仅当 finish_seen、四队列全空、
    四引擎均空闲且外部 dma_busy == 0 时输出单拍 status.done；
  - 所有核内错误信号（decode_err / sem_overflow / engine_fault[3:0]）均持平
    至复位；
  - abort 当拍优先于一切提交，立即撤销核内写使能、退休与 done，并可直接撤销
    Core <-> DMA 侧的 req.valid（q1_soc_dma 同拍停接 Core，外部 AXI *VALID
    保持由 DMA 独立兜底），等待外层排空后由同步 reset 清核。

内部模块拓扑：
  launch / abort / status <--> q1_soc_ctrl        fetch/load/store (128b) <--> q1_soc_dma
                                                        |
                                                        v
                                           +-------------------------+
                                           |      q1_fetch_unit      |
                                           +------------+------------+
                                                        v
                                           +-------------------------+
                                           |       q1_dispatch       |
                                           | (4x16 队列 + 12 信号量)  |
                                           +--+-----+-------+-----+--+
                                              v     v       v     v
                                           [Load] [Comp]  [VPU] [Store]
                                              |    ^  |   ^  |     ^
                                              v    |  v   |  v     |
  +-----------------------------------------------------------------------------------+
  | Wgt SRAM 0/1 | Act SRAM 0/1 (Data+Scale) | Acc SRAM 0/1 | VSP SRAM 0..3 | PWL LUT |
  |   L写 / C读  |     L写 / VPU回写 / C读   |  C读写 / V读 | L/V写 / V/S读 | L写/V读 |
  +-----------------------------------------------------------------------------------+
============================================================================
*/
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
    logic busy;
    wire start = launch_valid && launch_ready;
    wire finish_seen, enq_valid, decode_err, sem_overflow, wait_dma;
    wire queue_e enq_queue;
    wire insn_t enq_insn;
    wire [4:0] min_free;
    wire [3:0] empty, wait_sem, cmd_valid, cmd_ready;
    wire insn_t [3:0] cmd;
    wire engine_status_t [3:0] engines;
    wire wgt_wr_t wgt_wr;
    wire wgt_rd_t wgt_rd;
    wire wgt_data_t wgt_data;
    wire wgt_scale_t wgt_scale;
    wire act_wr_t act_load, act_vpu;
    wire act_rd_t act_rd;
    wire beat_t act_data, vsp_data, store_data;
    wire act_scale_t act_meta;
    wire acc_port_t comp_port;
    wire tile_t comp_data;
    wire acc_rd_t acc_rd;
    wire vec_t acc_data;
    wire vsp_wr_t vsp_load, vsp_vpu;
    wire vsp_rd_t vsp_rd, store_rd;
    wire pwl_wr_t pwl_wr;

    q1_fetch_unit u_fetch (.clock, .reset, .abort, .start, .launch, .fetch_req, .fetch_rsp,
        .min_free, .enq_valid, .enq_queue, .enq_insn, .finish_seen, .decode_err, .wait_dma);
    q1_dispatch u_dispatch (.clock, .reset, .abort, .start, .enq_valid, .enq_queue, .enq_insn,
        .min_free, .empty, .wait_sem, .sem_overflow, .cmd_valid, .cmd_ready, .cmd, .status(engines));
    q1_load_engine u_load (.clock, .reset, .abort, .cmd_valid(cmd_valid[Q_LOAD]),
        .cmd_ready(cmd_ready[Q_LOAD]), .cmd(cmd[Q_LOAD]), .status(engines[Q_LOAD]),
        .load_req, .load_rsp, .wgt_wr, .act_wr(act_load), .vsp_wr(vsp_load), .pwl_wr);
    q1_compute_engine u_compute (.clock, .reset, .abort, .cmd_valid(cmd_valid[Q_COMP]),
        .cmd_ready(cmd_ready[Q_COMP]), .cmd(cmd[Q_COMP]), .status(engines[Q_COMP]),
        .wgt_rd, .wgt_data, .wgt_scale, .act_rd, .act_data, .act_meta, .comp_port, .comp_data);
    q1_vpu_engine u_vpu (.clock, .reset, .abort, .cmd_valid(cmd_valid[Q_VPU]),
        .cmd_ready(cmd_ready[Q_VPU]), .cmd(cmd[Q_VPU]), .status(engines[Q_VPU]),
        .pwl_wr, .acc_rd, .acc_data, .vsp_rd, .vsp_data, .vsp_wr(vsp_vpu), .act_wr(act_vpu));
    q1_store_engine u_store (.clock, .reset, .abort, .cmd_valid(cmd_valid[Q_STORE]),
        .cmd_ready(cmd_ready[Q_STORE]), .cmd(cmd[Q_STORE]), .status(engines[Q_STORE]),
        .vsp_rd(store_rd), .vsp_data(store_data), .store_req, .store_rsp);
    q1_wgt_mem u_wgt (.clock, .wgt_wr, .wgt_rd, .wgt_data, .wgt_scale);
    q1_act_mem u_act (.clock, .load_wr(act_load), .vpu_wr(act_vpu), .act_rd, .act_data, .act_meta);
    q1_acc_mem u_acc (.clock, .comp_port, .comp_data, .vpu_rd(acc_rd), .vpu_data(acc_data));
    q1_vsp_mem u_vsp (.clock, .load_wr(vsp_load), .vpu_rd(vsp_rd), .vpu_data(vsp_data),
        .vpu_wr(vsp_vpu), .store_rd, .store_data);

    wire [3:0] faults, occupied;
    for (genvar i = 0; i < 4; i++) begin : g_status
        assign faults[i] = engines[i].fault;
        assign occupied[i] = engines[i].busy;
        assign status.retire[i] = engines[i].retire && !abort;
        assign status.active[i] = engines[i].active;
        assign status.wait_dma[i] = engines[i].wait_dma;
    end
    assign status.engine_fault = faults;
    assign status.engine_busy = occupied;
    wire ok = !reset && !abort && !decode_err && !sem_overflow && !(|faults);
    assign launch_ready = ok && !busy;
    assign status.done = ok && busy && finish_seen && &empty && !(|occupied) && !dma_busy;
    assign status.busy = busy;
    assign status.decode_err = decode_err;
    assign status.sem_overflow = sem_overflow;
    assign status.fetch_wait_dma = wait_dma;
    assign status.wait_sem = wait_sem;
    always_ff @(posedge clock) begin
        if (reset || abort || status.done) busy <= 0;
        else if (start) busy <= 1;
    end
endmodule

`default_nettype wire
