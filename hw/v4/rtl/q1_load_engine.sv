`default_nettype none

// OP_LOAD / SYNC。按 2D 行发命令，连续行可合并。顺序保存每笔返回的目标、
// 行边界及指令末尾标记，元数据有余量才跨指令预发。SYNC 须等全部旧写入落定。
// Wgt 每 9 拍解 8 个 18 B 原子，逐行丢弃对齐填充。VSP/PWL 原样写 16 B。
// Q8 每 9 拍写 1 个 scale 字和 8 个数据字，裸 INT8 每 8 拍写一块并清 dequant_en。
// BF16 输入送 VSP。最后一笔本地写生效后才退休，不能以读命令被接收为准。
module q1_load_engine import q1_pkg::*; #(
    parameter int unsigned META_DEPTH = 8
) (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    output wire rd_req_t        load_req,
    input  wire rd_rsp_t        load_rsp,
    output wire wgt_wr_t        wgt_wr,
    output wire act_wr_t        act_wr,
    output wire vsp_wr_t        vsp_wr,
    output wire pwl_wr_t        pwl_wr
);
endmodule

`default_nettype wire
