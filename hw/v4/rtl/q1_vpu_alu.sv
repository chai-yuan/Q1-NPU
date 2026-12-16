`default_nettype none

/*
============================================================================
q1_vpu_alu (Q1-NPU v4 共享 8 路 uFP24 向量算术、归约与非线性执行单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 共享单套 8 路 uFP24 乘加数据通路，统一承载向量算术（VADD/VSUB/VMUL/VFMA/
  VMAX/VMIN/VABS/VRELU）、归约（VRED_SUM/VRED_MAX）、非线性（VPWL/VEXP2_PREP/
  VLDEXP）以及标量算术与 SFU（SALU/SRECIP/SRSQRT 牛顿迭代）。
- 操作数与多拍占用契约：
  - a / b / c 由上游 q1_vpu_engine 读取、广播或选通立即数后送入（VFMA 的 c 为
    旧目的值）；
  - 多拍占用指令（如标量迭代）通过 in_ready 限流；VEXP2_PREP 内部暂存 8 路
    整数指数偏移，在配对 VLDEXP 消费前不可被新 VEXP2_PREP 覆盖；
  - 内置 PWL 查找表由 pwl_wr 直接装填，装填与查表互斥由外部主指令依赖保证。
- 结果返回与双行归约：
  - 结果严格按发射顺序经 out_valid / out_uop / result 返回，无写回反压；
  - 标量运算或整行 8 路归约结果置于 lane 0；dual_row == 1 时执行两组独立 4 路
    归约，结果分别置于 lane 0（低半行）与 lane 4（高半行）。
- 状态与中止：idle 表示无任何在途未返回运算；abort 当拍清流水有效位并丢弃
  未输出结果，不触发新写回。
============================================================================
*/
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
