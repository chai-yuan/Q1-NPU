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
        localparam int Q4_BIT = (i/32)*128 + (i%16)*8 + ((i/16)%2)*4;
        wire [7:0] byte_i = codes[8*i +: 8];
        wire [4:0] high = {byte_i[7],byte_i[7:4]} + 5'(byte_i[3]);
        wire [5:0] digits = balanced(step.step < 3 ? high : {byte_i[3],byte_i[3:0]});
        wire [3:0] idx = step.fmt == W_W2 ? {2'b0,codes[2*i +: 2]} :
                         step.fmt == W_Q4 ? codes[Q4_BIT +: 4] : codes[4*i +: 4];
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
        assign trits[i] = digit;
    end
endmodule

`default_nettype wire
