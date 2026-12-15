`default_nettype none

// SIM / FPGA / ASIC 同步单口存储。en=1 时按 we 整字读或写，读在下一拍有效。
// 不复位数据，空闲及写周期的读值无约定。宏拼接、补位均在平台层内完成。
// Acc/VSP 额外的出口采样属于上层存储模块，不能在此重复增加延迟。
module q1_prim_sram_1rw #(
    parameter int unsigned WIDTH = 128,
    parameter int unsigned DEPTH = 1024
) (
    input  wire                     clock,
    input  wire                     en,
    input  wire                     we,
    input  wire [$clog2(DEPTH)-1:0] addr,
    input  wire [WIDTH-1:0]         wdata,
    output wire [WIDTH-1:0]         rdata
);
endmodule

`default_nettype wire
