`default_nettype none

/*
============================================================================
q1_wgt_mem (Q1-NPU v4 双区权重数据与缩放分离片上 1RW 存储体)
----------------------------------------------------------------------------
模块职责与设计边界：
- 物理规格：2 区乒乓结构，每区总计 9 KiB（全 2 的幂次位宽，总计 18 KiB），
  封装底层 q1_prim_sram_1rw 原语：
  - Data SRAM：4 列 × (128 × 128b) = 8 KiB/区，存纯权重码字；
  - Scale SRAM：1 × (64 × 128b) = 1 KiB/区，逻辑上为 128 × 64b（每字存相邻
    两组 4 列 × 16b scale，读口按 scale_addr[0] 选低/高 64b）。
- 访问契约：
  - q1_load_engine 经 wgt_wr 单拍写 Data（按列 0..3 条带化写 16 B 码字，支持
    TQ1 紧凑解包偶发双列同写，利用 4 颗独立列宏实现零新增端口）或单拍写 Scale
    （每次写 16 B = 2 组 4 列 scale）；
  - q1_compute_engine 经 wgt_rd 同拍独立读取目标区全部 4 列码字与 4 列 scale；
  - 读延迟固定 1 拍（不加额外出口采样寄存），输出按上拍 wgt_rd.bank 与
    scale_addr[0] 选区/选半字；同区读写互斥由指令流信号量保证，无反压。
============================================================================
*/
module q1_wgt_mem import q1_pkg::*; (
    input  wire             clock,
    input  wire wgt_wr_t    wgt_wr,
    input  wire wgt_rd_t    wgt_rd,
    output wire wgt_data_t  wgt_data,
    output wire wgt_scale_t wgt_scale
);
    wire wgt_data_t [1:0] data_rows;
    wire beat_t     [1:0] scale_rows;
    logic bank_q, scale_hi_q;
    always_ff @(posedge clock) begin
        bank_q <= wgt_rd.bank;
        scale_hi_q <= wgt_rd.scale_addr[0];
    end
    assign wgt_data = data_rows[bank_q];
    assign wgt_scale = scale_hi_q ? scale_rows[bank_q][127:64] : scale_rows[bank_q][63:0];
    for (genvar b = 0; b < 2; b++) begin : g_bank
        wire sw = wgt_wr.scale_en && wgt_wr.bank == b;
        q1_prim_sram_1rw #(.WIDTH(128), .DEPTH(64)) u_scale (
            .clock, .en(sw || (wgt_rd.scale_en && wgt_rd.bank == b)), .we(sw),
            .addr(sw ? wgt_wr.scale_addr : wgt_rd.scale_addr[6:1]),
            .wdata(wgt_wr.scale_data), .rdata(scale_rows[b]));
        for (genvar c = 0; c < 4; c++) begin : g_col
            wire dw0 = wgt_wr.data_en  && wgt_wr.bank == b && wgt_wr.col  == c;
            wire dw1 = wgt_wr.data_en1 && wgt_wr.bank == b && wgt_wr.col1 == c;
            wire dw  = dw0 || dw1;
            q1_prim_sram_1rw #(.WIDTH(128), .DEPTH(128)) u_data (
                .clock, .en(dw || (wgt_rd.data_en && wgt_rd.bank == b)), .we(dw),
                .addr(dw0 ? wgt_wr.data_addr : dw1 ? wgt_wr.data_addr1 : wgt_rd.data_addr),
                .wdata(dw0 ? wgt_wr.data : wgt_wr.data1), .rdata(data_rows[b][c]));
        end
    end
endmodule

`default_nettype wire
