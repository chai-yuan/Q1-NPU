`default_nettype none

// 同步 FIFO，复位只清控制状态。非空时展示队首，受阻保持，空队不组合旁通。
// 每端按 valid && ready 传输，free_count 为拍初空位数，含尚未被使用的全部容量。
module q1_prim_fifo #(
    parameter int unsigned WIDTH = 128,
    parameter int unsigned DEPTH = 16
) (
    input  wire                       clock,
    input  wire                       reset,
    input  wire                       in_valid,
    output wire                       in_ready,
    input  wire [WIDTH-1:0]           in_data,
    output wire                       out_valid,
    input  wire                       out_ready,
    output wire [WIDTH-1:0]           out_data,
    output wire [$clog2(DEPTH+1)-1:0] free_count
);
endmodule

`default_nettype wire
