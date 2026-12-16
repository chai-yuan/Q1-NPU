`default_nettype none

/*
============================================================================
q1_acc_mem (Q1-NPU v4 双区双模 uFP24 累加片上 1RW 存储体)
----------------------------------------------------------------------------
模块职责与设计边界：
- 物理规格：2 区 × 4 宏 × (256 × 96b) 同步 1RW SRAM（每区 12 KiB，总计
  24 KiB），每宏单字存放 4 列 uFP24 部分和。
- 固定 2 拍读延迟与出口采样：
  - 每宏读出口均加 1 级采样寄存器以切断 SRAM Tck2q 组合长路径，再按请求时的
    bank 与宏/宏对号选通输出，Compute 与 VPU 读延迟均为固定 2 拍（无反压）。
- 乒乓归属与双模寻址视图：
  - Compute 经 comp_port 独占一区做 1RW 读改写，VPU 经 vpu_rd 读另一区，切区
    前须确保旧访问全部返回；
  - Prefill 2D 模式同址四宏对应相邻四行，Decode 1D 模式相邻四元组轮转四宏；
  - VPU 按 pair_sel 读取对齐宏对（0 选宏 0/1，1 选宏 2/3），低编号宏进
    lane 0..3，高编号宏进 lane 4..7。
============================================================================
*/
module q1_acc_mem import q1_pkg::*; (
    input  wire            clock,
    input  wire acc_port_t comp_port,
    output wire tile_t     comp_data,
    input  wire acc_rd_t   vpu_rd,
    output wire vec_t      vpu_data
);
    wire tile_t [1:0] raw;
    tile_t [1:0] captured;
    logic [1:0] cb, vb, pair_q;
    always_ff @(posedge clock) begin
        captured <= raw;
        cb <= {cb[0], comp_port.bank};
        vb <= {vb[0], vpu_rd.bank};
        pair_q <= {pair_q[0], vpu_rd.pair_sel};
    end
    assign comp_data = captured[cb[1]];
    assign vpu_data = captured[vb[1]][{pair_q[1],1'b0} +: 2];
    for (genvar b = 0; b < 2; b++) begin : g_bank
        for (genvar m = 0; m < 4; m++) begin : g_macro
            wire comp = comp_port.bank == b && comp_port.en[m];
            wire vpu = vpu_rd.en && vpu_rd.bank == b && vpu_rd.pair_sel == (m >= 2);
            q1_prim_sram_1rw #(.WIDTH(96), .DEPTH(256)) u_mem (
                .clock, .en(comp || vpu), .we(comp && comp_port.we),
                .addr(comp ? comp_port.addr : vpu_rd.addr),
                .wdata(comp_port.data[m]), .rdata(raw[b][m]));
        end
    end
endmodule

`default_nettype wire
