`default_nettype none

/*
============================================================================
q1_weight_decode (Q1-NPU v4 单列多量化组合权重译码器)
----------------------------------------------------------------------------
模块职责与设计边界：
- 置于 4 列权重广播端（纯组合逻辑，输出 64 路三值 trits_t 广播至本列 4 行 PE），
  将当前 K64 权重码字 codes[511:0] 按 step.fmt 与 step.step 译为 {-1, 0, +1}。
- 格式译码规则（所有格式码点/半字节排布均在列端理顺，Load 仅搬运 144b 原子）：
  - W_Q1 / W_TQ1：直接按 1b / 2b 三值映射，不查码本；
  - W_W2 / W_Q4 / W_FP4：按高位轮优先索引 codebook.lut（保留 W_Q4 与 W_FP4
    独立枚举以支持 GGUF 拆半字节与连续半字节排布区分）；
  - W_I8：固定 6 轮平衡三进制拆分（高半 3 轮 + 低半 3 轮），低半按有符号 4 位
    [-8,+7] 解释，高半含低半符号位进位（范围 [-8,+8]，+8 不可截断为 -8）。
============================================================================
*/
module q1_weight_decode import q1_pkg::*; (
    input  wire dot_step_t   step,
    input  wire codebook_t   codebook,
    input  wire [511:0]      codes,
    output wire trits_t      trits
);
endmodule

`default_nettype wire
