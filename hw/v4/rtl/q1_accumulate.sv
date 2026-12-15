`default_nettype none

// 阵列发射前的资源预约与 Acc 读改写。reserve 握手与归约首拍同拍，steps 为 1..6。
// 按固定返回时序检查在途 {bank,addr,mask}、加法器和 1RW 时隙，冲突则延迟发射。
// product 按预约顺序到达，不可反压。split32 先合并相邻两拍，再按 accum
// 与旧值相加，两种加法共用 16 路 uFP24。Decode 时仅更新指定宏。
// idle 覆盖预约至最后一次实际写入的整个区间，abort 禁止写回。
module q1_accumulate import q1_pkg::*; (
    input  wire            clock,
    input  wire            reset,
    input  wire            abort,
    input  wire            reserve_valid,
    output wire            reserve_ready,
    input  wire acc_tag_t  tag,
    input  wire [2:0]      steps,
    input  wire            product_valid,
    input  wire            product_last,
    input  wire tile_t     product,

    output wire acc_port_t comp_port,
    input  wire tile_t     comp_data,
    output wire            idle
);
endmodule

`default_nettype wire
