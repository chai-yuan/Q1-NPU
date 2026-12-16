`default_nettype none

/*
============================================================================
q1_vpu_engine (Q1-NPU v4 通用 8 路 uFP24 微码后处理向量引擎顶层)
----------------------------------------------------------------------------
模块职责与设计边界：
- 顺序执行 OP_VPU_PROG / OP_VPU_CFG / OP_VPU_EXEC / OP_SYNC 四类主指令：
  - 内置 128×16b 微码 IMEM、PC、两级硬件循环、三路 2D AGU（src0 / src1 / dst）
    以及持久化寄存器堆 v0..v3（8×uFP24）与 s0..s3（uFP24）；配置、微码程序与
    标量寄存器跨 EXEC 保留，首次使用前由软件初始化；
  - OP_VPU_PROG 顺序装填 1..6 条微指令；OP_VPU_CFG 持久化配置步长、常数与
    dual_row 等模式；OP_VPU_EXEC 指定入口 PC、循环次数与三路基址触发微核运行。
- AGU 与双行扫描规则：
  - AGU 按成功访存推进，支持行回绕（REWIND）、零外步长 1D 参数广播与半头偏移；
  - 当 dual_row == 1 且访问 VM_ACC 时，外循环按奇偶步进：偶数外步仅翻转
    pair_sel（0->1），奇数外步按 outer_stride 递增 acc_addr 并清 pair_sel，
    确保单条 OP_VPU_EXEC 线性扫完整个 Prefill 2D Acc 分块。
- 单发射控制与子模块协作：
  - 每拍至多发射 1 条微指令，控制端统一处理寄存器相关性与写回槽冲突；
  - 算术委托 q1_vpu_alu，访存与量化打包委托 q1_vpu_lsu；因单发射决定多路 VSP
    读恒互斥，对外仅使用单路 vsp_rd / vsp_data 共享服务 src0 与 src1；
  - PWL 查找表由 q1_load_engine 经 pwl_wr 直接装填至 ALU，装填与查表互斥由
    主指令信号量保证。
- 退休、异常与中止契约：
  - 微核遇 HALT 须等待 ALU 与 LSU 全部排空且无遗留半字后才退休；
  - status.wait_dma 恒为 0；status.active 统计有效微指令发射拍；非法主指令/
    微指令、非法 (target, op) 组合或 HALT 遗留未拼完缓存置位 status.fault
    （持平至复位）；
  - abort 当拍立即撤销片上读写使能、退休与新发射，清空 ALU/LSU 在途状态。

内部模块拓扑：
  pwl_wr (from Load) --------+
                             v
  cmd (PROG/CFG/EXEC) --> +---------------------+     in_uop / a,b,c      +------------+
                          |  q1_vpu_engine CTRL |------------------------>| q1_vpu_alu |
                          | (IMEM/AGU/v0..3/s0..3)|<----------------------| (8路uFP24) |
                          +----------+----------+     out_valid/result    +------------+
                                     | req / store_data / dual_row / row1_stride
                                     v
                          +---------------------+
                          |     q1_vpu_lsu      |<--> acc_rd / vsp_rd / vsp_wr / act_wr
                          +---------------------+
============================================================================
*/
module q1_vpu_engine import q1_pkg::*; (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    input  wire pwl_wr_t        pwl_wr,
    output wire acc_rd_t        acc_rd,
    input  wire vec_t           acc_data,
    output wire vsp_rd_t        vsp_rd,
    input  wire beat_t          vsp_data,
    output wire vsp_wr_t        vsp_wr,
    output wire act_wr_t        act_wr
);
endmodule

`default_nettype wire
