`default_nettype none

// OP_VPU_PROG / CFG / EXEC / SYNC。拥有 128 × 16b IMEM、PC、两级循环、
// 三路 2D AGU、v0..v3 和 s0..s3。配置、程序和标量跨 EXEC 保留，首次使用前初始化。
// PROG 顺序装填 1..6 条。CFG 配步长与常数，EXEC 给出基址、循环次数和入口。
// AGU 按成功访存推进，支持行回绕、零外步长广播和半头偏移。
//
// 每拍至多发射一条微指令。控制端解决寄存器相关性和写回冲突，算术交给
// q1_vpu_alu，访存、量化打包交给 q1_vpu_lsu。HALT 等待两者排空才退休。
// PWL 由 Load 直接装填，装填与查表通过主指令依赖互斥。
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
    output wire vsp_rd_t [1:0]  vsp_rd,
    input  wire beat_t   [1:0]  vsp_data,
    output wire vsp_wr_t        vsp_wr,
    output wire act_wr_t        act_wr
);
endmodule

`default_nettype wire
