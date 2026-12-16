`default_nettype none

/*
============================================================================
q1_prim_sram_1rw (Q1-NPU v4 平台抽象层：同步单口 1RW SRAM 原语)
----------------------------------------------------------------------------
模块职责与设计边界：
- 隔离 SIM / FPGA / ASIC 底层同步 1RW 存储物理实现（工艺宏例化、宏拼接与
  宽度补位均封装于本平台原语内，业务 RTL 禁止出现平台宏分支）。
- TARGET_ASIC_STUB 仅用于剥离 SRAM 宏后评估逻辑面积与时序，不保存存储内容。
- TARGET_SIM / TARGET_FPGA / TARGET_ASIC 的读写时序约定：
  - 上升沿采样控制与地址；en == 1 时按 we 执行整字写（we=1）或整字读（we=0），
    读数据在下一拍 rdata 有效（固定 1 拍延迟）；
  - 存储内容不复位，空闲拍（en=0）与写拍（en=1 && we=1）的 rdata 值无约定；
  - Acc / VSP 所需的额外 1 拍出口采样寄存器属于上层存储模块，严禁在本原语内
    重复增加读延迟。
============================================================================
*/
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

    q1_plat_check u_plat_check ();

`ifdef TARGET_ASIC_STUB

    // 沿用 v3 单寄存器占位模型，保留控制、地址和数据路径。
    logic [WIDTH-1:0] stub_reg;

    always_ff @(posedge clock) begin
        if (en) begin
            stub_reg <= wdata ^ WIDTH'({we, addr});
        end
    end

    assign rdata = stub_reg;

`else

    // TARGET_SIM 基准模型。TARGET_ASIC 和 TARGET_FPGA 暂用同一推断模板。
    logic [WIDTH-1:0] mem [0:DEPTH-1];
    logic [WIDTH-1:0] rdata_q;

    always_ff @(posedge clock) begin
        if (en && we) begin
            mem[addr] <= wdata;
        end
        if (en && !we) begin
            rdata_q <= mem[addr];
        end
    end

    assign rdata = rdata_q;

`endif

endmodule

`default_nettype wire
