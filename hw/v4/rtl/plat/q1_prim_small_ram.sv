`default_nettype none

// IMEM 等小表的单地址口。组合读、上升沿整字写，写拍读值不使用，内容不复位。
// PROG 可按地址顺序逐条装填，最后一个字写完才退休。
module q1_prim_small_ram #(
    parameter int unsigned WIDTH = 16,
    parameter int unsigned DEPTH = 128
) (
    input  wire                     clock,
    input  wire                     we,
    input  wire [$clog2(DEPTH)-1:0] addr,
    input  wire [WIDTH-1:0]         wdata,
    output wire [WIDTH-1:0]         rdata
);
endmodule

`default_nettype wire
