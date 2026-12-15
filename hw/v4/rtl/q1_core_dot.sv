`default_nettype none

// 单个 PE。64 路三值 × INT8，激活范围 [-127,127]，低高各 32 路独立归约。
// Q1/TQ1 的 G128 两拍相加，多轮格式按码本基数递推，W8 在两半完成后按 16 合并。
// 每个 G32 的 W8 有符号和需 20 位。独立 scale 不得在整数域提前合并。
// 与点积并行形成权重 × 激活 scale，单套最终缩放器按低、高顺序输出 uFP24。
// 四行四列共享控制节拍。流水线只清有效位，abort 丢弃未输出结果。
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
