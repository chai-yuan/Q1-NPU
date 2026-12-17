`default_nettype none

/*
============================================================================
q1_core_array (Q1-NPU v4 4×4 锁步三值脉动/广播计算阵列)
----------------------------------------------------------------------------
模块职责与设计边界：
- 封装 4 个列广播权重译码器 (q1_weight_decode) 与 16 个单路点积 PE
  (q1_core_dot)，采用 4×4 锁步执行：每拍四行各广播 64 个 INT8 激活，四列各
  译码一次权重并在列内共享三值向量 trits_t。
- 格式与码本屏蔽边界：
  - 一次预约对应一串连续 step（1..6 拍），期间码本与格式保持不变；Q1/TQ1 配
    Act G128 的两拍切换 K64 半区，多轮格式复用当前 K64，W_4B G32 通过
    step.lane_mask 屏蔽半边三值；
  - 仅 W_W2 / W_4B 使用 codebook.{lut, passes, radix3, exp_bias}；
    W_Q1 / W_TQ1 / W_I8 由本阵列自动屏蔽码本（强制 exp_bias=0，W_I8 固定
    radix3=1 与 6 轮），避免残留码本污染；权重 scale 格式统一由 step.scale_bf16
    指定，切换格式无需排空码本。
- 缩放与输出时序：
  - a_scale 与 weight.scale 均为单路标量，在归约 step==0 即有效并保持稳定；
  - 从 step.last 到 product_valid 为固定流水延迟（DOT_LATENCY=5），单拍返回，
    出口无反压；abort 丢弃在途未输出结果。
============================================================================
*/
module q1_core_array import q1_pkg::*; (
    input  wire                  clock,
    input  wire                  reset,
    input  wire                  abort,
    input  wire                  step_valid,
    input  wire dot_step_t       step,
    input  wire codebook_t       codebook,
    input  wire act_slice_t [3:0] act,
    input  wire bf16_t      [3:0] a_scale,
    input  wire weight_slice_t [3:0] weight,

    output wire                  product_valid,
    output wire tile_t           product
);
    wire use_lut = step.fmt == W_W2 || step.fmt == W_4B;
    wire [3:0][3:0] valid;
    for (genvar col = 0; col < 4; col++) begin : g_col
        wire trits_t trits;
        q1_weight_decode u_decode (.step, .codebook, .codes(weight[col].codes), .trits);
        for (genvar row = 0; row < 4; row++) begin : g_row
            q1_core_dot u_dot (
                .clock, .reset, .abort, .step_valid, .step,
                .radix3(use_lut ? codebook.radix3 : step.fmt == W_I8),
                .act(act[row]), .trits, .a_scale(a_scale[row]), .w_scale(weight[col].scale),
                .scale_bf16(step.scale_bf16), .exp_bias(use_lut ? codebook.exp_bias : 4'd0),
                .product_valid(valid[row][col]), .product(product[row][col]));
        end
    end
    assign product_valid = valid[0][0];
endmodule

`default_nettype wire
