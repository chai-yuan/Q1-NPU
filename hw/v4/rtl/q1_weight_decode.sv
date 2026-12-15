`default_nettype none

// 单列组合译码，输出广播至四行。Q1/TQ1 直译，W2/Q4/FP4 按高位轮优先查码本。
// W8 高、低半各三轮。低半按有符号四位解释，高半含进位，+8 不可截成 -8。
// W8 采用固定平衡三进制映射。码点顺序在列端处理，Load 只搬运原子块。
module q1_weight_decode import q1_pkg::*; (
    input  wire dot_step_t   step,
    input  wire codebook_t   codebook,
    input  wire [511:0]      codes,
    output wire trits_t      trits
);
endmodule

`default_nettype wire
