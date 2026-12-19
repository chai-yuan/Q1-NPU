`default_nettype none

/*
============================================================================
q1_prim_small_ram (Q1-NPU v4 平台抽象层：单地址口组合读小型查找表原语)
----------------------------------------------------------------------------
模块职责与设计边界：
- 面向单读/写互斥的小容量表封装平台实现（FPGA
  可映射分布式 LUTRAM，ASIC 映射紧凑寄存器组），保持三平台周期级一致。
- 读写时序与适用范围：
  - 单地址口：组合读出 rdata，上升沿当 we == 1 时整字写入 wdata；写拍的
    rdata 值不被使用，存储内容不复位；
  - 需要同步读的 IMEM 和 PWL 表使用 q1_prim_sram_1rw。
============================================================================
*/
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

    q1_plat_check u_plat_check ();

    // 小表计入逻辑面积，TARGET_ASIC_STUB 也保留完整阵列。
    logic [WIDTH-1:0] mem [0:DEPTH-1];

    always_ff @(posedge clock) begin
        if (we) begin
            mem[addr] <= wdata;
        end
    end

    assign rdata = mem[addr];

endmodule

`default_nettype wire
