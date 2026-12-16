`default_nettype none

/*
============================================================================
q1_prim_sram_1rw (Q1-NPU v4 平台抽象层：同步单口 1RW SRAM 原语)
----------------------------------------------------------------------------
模块职责与设计边界：
- 隔离 SIM / FPGA / ASIC 底层同步 1RW 存储物理实现（工艺宏例化、宏拼接与
  宽度补位均封装于本平台原语内，业务 RTL 禁止出现平台宏分支）。
- 周期级统一契约（跨平台比特级与周期级完全一致）：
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
    // TARGET_SIM 基准模型，也可作为未绑定工艺宏时的推断模板。
    logic [WIDTH-1:0] mem [0:DEPTH-1];
    logic [WIDTH-1:0] data_q;
    always_ff @(posedge clock) begin
        if (en) begin
            if (we) mem[addr] <= wdata;
            else    data_q <= mem[addr];
        end
    end
    assign rdata = data_q;
endmodule

`default_nettype wire
