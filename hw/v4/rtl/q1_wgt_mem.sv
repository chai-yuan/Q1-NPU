`default_nettype none

/*
============================================================================
q1_wgt_mem (Q1-NPU v4 双区四列权重片上 1RW 存储体)
----------------------------------------------------------------------------
模块职责与设计边界：
- 物理规格：2 区 × 4 列 × (128 × 144b) 同步 1RW SRAM（每区 18 KiB，总计
  36 KiB），封装底层 q1_prim_sram_1rw 原语。
- 访问契约：
  - q1_load_engine 经 wgt_wr 单拍写指定区与列（按列 0..3 条带化写入 18 B
    原子块），q1_compute_engine 经 wgt_rd 单拍同址读取目标区全部 4 列；
  - 读延迟固定 1 拍（不加额外出口采样寄存），输出按上拍 wgt_rd.bank 选区；
  - 同区读写互斥由指令流信号量调度保证，存储口不提供反压；原子内码点位序与
    FP16/BF16 缩放格式均由计算端解释。
============================================================================
*/
module q1_wgt_mem import q1_pkg::*; (
    input  wire           clock,
    input  wire wgt_wr_t  wgt_wr,
    input  wire wgt_rd_t  wgt_rd,
    output wire wgt_row_t wgt_data
);
    wire wgt_row_t [1:0] rows;
    logic bank_q;
    always_ff @(posedge clock) bank_q <= wgt_rd.bank;
    assign wgt_data = rows[bank_q];
    for (genvar b = 0; b < 2; b++) begin : g_bank
        for (genvar c = 0; c < 4; c++) begin : g_col
            wire wr = wgt_wr.en && wgt_wr.bank == b && wgt_wr.col == c;
            q1_prim_sram_1rw #(.WIDTH(144), .DEPTH(128)) u_mem (
                .clock, .en(wr || (wgt_rd.en && wgt_rd.bank == b)), .we(wr),
                .addr(wr ? wgt_wr.addr : wgt_rd.addr), .wdata(wgt_wr.data), .rdata(rows[b][c]));
        end
    end
endmodule

`default_nettype wire
