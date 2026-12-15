`default_nettype none

// 共享一套 8 路 uFP24 乘加。标量、PWL、exp2 多项式及倒数/逆平方根迭代复用该通路。
// a/b/c 为已读取的操作数，标量广播和立即数选择在引擎端完成，VFMA 的 c 为旧目的值。
// VEXP2_PREP 暂存每路指数偏移，配对 VLDEXP 前不可覆盖。多拍占用通过 in_ready 限流。
// 结果按序返回，out_uop 指明目的，无写回反压。标量或整行归约取 lane 0，
// dual_row 时两组四路独立归约，分别取 lane 0、4。idle 表示无未返回结果。
module q1_vpu_alu import q1_pkg::*; (
    input  wire          clock,
    input  wire          reset,
    input  wire          abort,
    input  wire pwl_wr_t pwl_wr,
    input  wire          dual_row,
    input  wire          in_valid,
    output wire          in_ready,
    input  wire uop_t    in_uop,
    input  wire vec_t    a,
    input  wire vec_t    b,
    input  wire vec_t    c,
    output wire          out_valid,
    output wire uop_t    out_uop,
    output wire vec_t    result,
    output wire          idle
);
endmodule

`default_nettype wire
