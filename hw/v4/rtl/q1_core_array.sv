`default_nettype none

// 4 × 4 锁步阵列。每拍四行各广播 64 个 INT8，四列各译一次权重，列内共享三值。
// 一次预约对应一串连续 step，码本和格式保持不变。G128 的两拍切换 K 半区，
// 多轮格式复用当前 K64。a_scale 在上游选好槽位，裸 INT8 用 BF16 的 1。
// 从 last 到首个 product_valid 为固定流水延迟。split32 时低、高半组依次返回，
// 否则只返回一拍。product_last 结束本次预约。无出口反压，禁止结果交织。
module q1_core_array import q1_pkg::*; (
    input  wire                       clock,
    input  wire                       reset,
    input  wire                       abort,
    input  wire                       step_valid,
    input  wire dot_step_t            step,
    input  wire codebook_t            codebook,
    input  wire act_slice_t    [3:0]  act,
    input  wire bf16_t     [3:0][1:0] a_scale,
    input  wire weight_slice_t [3:0]  weight,

    output wire                       product_valid,
    output wire                       product_last,
    output wire tile_t                product
);
endmodule

`default_nettype wire
