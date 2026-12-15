`default_nettype none

// OP_SET_CODEBOOK / GEMM / SYNC 顺序执行。码本在旧工作排空后更新。
// 负责 K/M/N 循环、Act 行复用和 Wgt 预取，按格式组装每列的 K64 窗口。
// Prefill 按四行四列推进，Decode 用第 0 行并按 acc_base_offset 放置四元组。
// K 和 N 的尾部由软件填充，M 尾行用宏掩码屏蔽。跨 K 仅首块允许覆盖。
//
// 每个归约先向 q1_accumulate 预约目标与写回时隙，再向 q1_core_array
// 连续发出全部 step。RAW 或端口冲突在首拍前等待。全部写回后才退休。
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
