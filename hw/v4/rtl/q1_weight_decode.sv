`default_nettype none

/*
============================================================================
q1_weight_decode (Q1-NPU v4 单列多量化组合权重译码器)
----------------------------------------------------------------------------
模块职责与设计边界：
- 置于 4 列权重广播端（纯组合逻辑，输出 64 路三值 trits_t 广播至本列 4 行 PE），
  将当前 K64 权重码字 codes[511:0] 按 step.fmt 与 step.step 译为 {-1, 0, +1}。
- 格式译码规则（所有 4-bit 格式统一为连续半字节排布）：
  - W_Q1 / W_TQ1：直接按 1b / 2b 三值映射，不查码本；
  - W_W2 / W_4B：按高位轮优先索引 codebook.lut（W_4B 统一覆盖 INT4 / Q4 /
    NF4 / FP4 / MXFP4，离线打包统一理顺为连续半字节）；
  - W_I8：固定 6 轮平衡三进制拆分（高半 3 轮 + 低半 3 轮），低半按有符号 4 位
    [-8,+7] 解释，高半含低半符号位进位（范围 [-8,+8]，+8 不可截断为 -8）。
- 半路掩码（step.lane_mask）：
  - 常规 G128 / G64 模式 lane_mask=2'b11 全路有效；
  - W_4B G32 无损兼容模式下由上游分两拍先后置 2'b01 / 2'b10，将被屏蔽半边的
    trits 强制置 00（乘 0），从而在不向 16 个 PE 引入 split32 双路硬件的前提
    下实现无损 G32 缩放。
============================================================================
*/
module q1_weight_decode import q1_pkg::*; (
    input  wire dot_step_t   step,
    input  wire codebook_t   codebook,
    input  wire [511:0]      codes,
    output wire trits_t      trits
);
    // [-8,+8] 的 9、3、1 位。直接列出三值避免除法和高半进位截断。
    function automatic logic [5:0] balanced(input logic signed [4:0] value);
        logic [5:0] digits;
        case (value[4] ? -value : value)
            1: digits = 6'b00_00_01;
            2: digits = 6'b00_01_10;
            3: digits = 6'b00_01_00;
            4: digits = 6'b00_01_01;
            5: digits = 6'b01_10_10;
            6: digits = 6'b01_10_00;
            7: digits = 6'b01_10_01;
            8: digits = 6'b01_00_10;
            default: digits = 0;
        endcase
        return value[4] ? {digits[4],digits[5],digits[2],digits[3],digits[0],digits[1]} : digits;
    endfunction
    wire [1:0] pass = codebook.passes - step.step[1:0] - 1'b1;
    wire [31:0] lut = codebook.lut[pass];
    for (genvar i = 0; i < 64; i++) begin : g_decode
        wire [7:0] byte_i = codes[8*i +: 8];
        wire [4:0] high = {byte_i[7],byte_i[7:4]} + 5'(byte_i[3]);
        wire [5:0] digits = balanced(step.step < 3 ? high : {byte_i[3],byte_i[3:0]});
        wire [3:0] idx = step.fmt == W_W2 ? {2'b0,codes[2*i +: 2]} : codes[4*i +: 4];
        logic [1:0] digit;
        always_comb begin
            case (step.fmt)
                W_Q1:  digit = codes[i] ? 2'b01 : 2'b10;
                W_TQ1: digit = codes[2*i +: 2];
                W_I8: case (step.step)
                    0,3: digit = digits[5:4];
                    1,4: digit = digits[3:2];
                    default: digit = digits[1:0];
                endcase
                default: digit = {lut[{1'b1,idx}],lut[{1'b0,idx}]};
            endcase
        end
        assign trits[i] = step.lane_mask[i >= 32] ? digit : 2'b00;
    end
endmodule

`default_nettype wire
