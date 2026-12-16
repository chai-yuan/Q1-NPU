`default_nettype none

/*
============================================================================
q1_compute_engine (Q1-NPU v4 多量化分块矩阵乘累加计算引擎顶层)
----------------------------------------------------------------------------
模块职责与设计边界：
- 顺序执行 OP_SET_CODEBOOK、OP_GEMM 与 OP_SYNC 指令；OP_SET_CODEBOOK 与
  OP_SYNC 须等待 q1_accumulate 排空全部在途写回后才更新码本或退休。
- 负责外层 K/M/N 循环调度、Act 4 行复用缓冲与 Wgt 4 列预取，按格式将 144b
  权重原子组装为每列 K64 窗口（weight_slice_t），并随 OP_GEMM 下发 scale_bf16
  以覆盖 W_Q1 / W_TQ1 / W_W2 / W_Q4 / W_FP4 / W_I8（含 KV-Cache A8）与
  Q8_G128 / Q8_G32 组合（Q1/TQ1 配 Q8_G32 按 steps=1, split32=1 降速兼容）。
- 输出排布与边界处理：
  - Prefill 2D 模式按 4 行 × 4 列推进，M 尾行经宏掩码屏蔽；
  - Decode 1D 模式仅用阵列第 0 行，按 acc_base_offset 与宏轮转放置四元组；
  - K 与 N 尾部由软件填充；跨 K 仅首块允许覆盖（accum=0），其余读加写。
- 发射前预约机制：每次归约首拍先与 q1_accumulate 完成资源预约（检测在途
  {bank,addr,mask} RAW、16 路加法器、产品返回时隙及 1RW Acc 端口冲突），
  握手通过后再向 q1_core_array 连续发出全部 step，全部写回落定后才退休。
- 状态与中止契约：
  - status.wait_dma 恒为 0；status.active 统计有效点积发射拍（step_valid）；
  - 非法格式/维度/码本轮数或 Acc 越界置位 status.fault（持平至复位）；
  - abort 当拍禁止新预约与 Acc 写回、清阵列流水有效位并抑制退休。

内部模块拓扑：
  wgt_rd/data + act_rd/data/meta
        |
        v
  +-----------------------------+     reserve / tag / steps
  |    q1_compute_engine FSM    +-----------------------------+
  |  (循环/预取/码本/窗口组装)   |                             |
  +--------------+--------------+                             v
                 | step / act / weight                 +---------------+
                 v                                     | q1_accumulate |
  +-----------------------------+   product (tile_t)   | (预约+16路加)  |<--> comp_port
  |        q1_core_array        +--------------------->|               |     comp_data
  | (4×weight_decode + 16×dot)  |                      +---------------+
  +-----------------------------+
============================================================================
*/
module q1_compute_engine import q1_pkg::*; (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    output wire wgt_rd_t        wgt_rd,
    input  wire wgt_row_t       wgt_data,
    output wire act_rd_t        act_rd,
    input  wire beat_t          act_data,
    input  wire act_scale_t     act_meta,
    output wire acc_port_t      comp_port,
    input  wire tile_t          comp_data
);
endmodule

`default_nettype wire
