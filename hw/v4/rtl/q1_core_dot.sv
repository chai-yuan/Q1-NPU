`default_nettype none

/*
============================================================================
q1_core_dot (Q1-NPU v4 单个 PE：64 路三值点积树与并行组合缩放器)
----------------------------------------------------------------------------
模块职责与设计边界：
- 执行 64 路三值 {-1, 0, +1} × INT8（激活范围 [-127, +127]）无乘法点积，内部
  引出低/高各 32 路独立子树和，禁止在整数域合并不同 scale 的分组。
- 多轮定点归约：
  - W_Q1 / W_TQ1 配 G128（split32=0）时两拍整数相加；配 G32（split32=1）时单拍
    直送两路子树和；
  - W_W2 / W_Q4 / W_FP4 按 radix3（×3 或 ×2）做霍纳递推；
  - W_I8 先完成高半 3 轮（单组 16b 有符号）、再完成低半 3 轮，最后按
    (acc_hi << 4) + acc_lo 合并为 20-bit 有符号整数和（最大幅值 520,192）。
- 并行缩放与输出：
  - a_scale 与 w_scale 在归约 step==0 即有效并保持稳定，本 PE 与点积树并行
    解包（按 scale_bf16 统一至内部浮点格式，叠加 exp_bias）并预乘组合缩放
    S_comb = w_scale × a_scale；
  - 出口共享单套最终缩放与规格化单元：split32==1 时按低、高顺序连续两拍输出
    uFP24（由上游预约保证两拍间隔不撞车），否则输出一拍，product_last 结束；
- 流水控制：四行四列严格锁步，数据通路只清有效位，abort 丢弃未输出结果。
============================================================================
*/
module q1_core_dot import q1_pkg::*; (
    input  wire                  clock,
    input  wire                  reset,
    input  wire                  abort,
    input  wire                  step_valid,
    input  wire dot_step_t       step,
    input  wire                  radix3,
    input  wire act_slice_t      act,
    input  wire trits_t          trits,
    input  wire bf16_t [1:0]     a_scale,
    input  wire [1:0][15:0]      w_scale,
    input  wire                  scale_bf16,
    input  wire signed [3:0]     exp_bias,

    output wire                  product_valid,
    output wire                  product_last,
    output wire ufp24_t          product
);
endmodule

`default_nettype wire
