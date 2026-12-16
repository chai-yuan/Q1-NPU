`default_nettype none

/*
============================================================================
q1_accumulate (Q1-NPU v4 发射前资源预约、16 路 uFP24 累加与 Acc 读改写单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 负责阵列发射前的确定性资源预约与后端 Acc 读改写，替代出口宽结果 FIFO：
  - reserve_valid/reserve_ready 握手与归约首拍同拍，接收目标 tag 与总拍数
    steps (1..6)；要求 reserve_ready 不组合依赖 reserve_valid；
  - 依据阵列固定延迟与加法器流水级数，预先检查在途 {bank, addr, mask} RAW
    冒险、产品返回时隙（split32 占 2 拍，天然为 steps=1 && split32=1 的
    Q1/TQ1+G32 留出 1 拍防撞车间隔）、16 路加法器与 1RW Acc 端口时隙，任一
    冲突均在首拍前拉低 reserve_ready 推迟发射。
- 后端累加与写回（product 按预约顺序到达，无出口反压）：
  - 共享 16 路 uFP24 加法器：split32==1 时先合并相邻两拍部分和 (p_lo + p_hi)，
    再按 tag.accum 决定覆盖写或与 2 拍读回的 comp_data 相加写回（保障 W2+G32
    与 Q4/FP4/W8 全速无气泡）；
  - Prefill 2D 按 tag.mask 写回对应行宏；Decode 1D（tag.decode_1d==1）将阵列
    第 0 行送往 tag.mask 指定的单一物理宏并仅更新该宏。
- 状态与中止：idle 覆盖从首笔预约生效直至最后一笔 Acc 实际写回完成的整个区间；
  abort 当拍禁止发起新预约与 Acc 写使能，并丢弃在途未写回数据。
============================================================================
*/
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
