`default_nettype none

/*
============================================================================
q1_act_mem (Q1-NPU v4 双区激活数据与缩放因子片上 1RW 存储体)
----------------------------------------------------------------------------
模块职责与设计边界：
- 物理规格：2 区乒乓结构，每区包含独立 1RW 的激活数据体（1024 × 128b，
  每区 16 KiB）与激活缩放表（128 × 65b，存 {dequant_en, 4×BF16 scale}）；
  同一 Block128 的 8 个连续数据字共用 data_addr[9:3] 对应的 scale_addr。
- 访问契约：
  - 每区同一时刻仅归属一个所有者（由信号量调度保证，无反压）：q1_load_engine
    与 q1_vpu_engine 可同时写不同区（片上回环直写空闲区），q1_compute_engine
    独占另一区只读；
  - 允许 data_en 与 scale_en 独立或同拍使能，生产者须待本区数据与 scale 全部
    写完后才通过退休释放交接；
  - 数据与缩放读口均为固定 1 拍返回，输出按上拍 act_rd.bank 选区。
============================================================================
*/
module q1_act_mem import q1_pkg::*; (
    input  wire             clock,
    input  wire act_wr_t    load_wr,
    input  wire act_wr_t    vpu_wr,
    input  wire act_rd_t    act_rd,
    output wire beat_t      act_data,
    output wire act_scale_t act_meta
);
    wire beat_t [1:0] data;
    wire act_scale_t [1:0] meta;
    logic bank_q;
    always_ff @(posedge clock) bank_q <= act_rd.bank;
    assign act_data = data[bank_q];
    assign act_meta = meta[bank_q];
    for (genvar b = 0; b < 2; b++) begin : g_bank
        wire ld = load_wr.bank == b && (load_wr.data_en || load_wr.scale_en);
        wire act_wr_t wr = ld ? load_wr : vpu_wr;
        wire dw = wr.bank == b && wr.data_en;
        wire sw = wr.bank == b && wr.scale_en;
        q1_prim_sram_1rw #(.WIDTH(128), .DEPTH(1024)) u_data (
            .clock, .en(dw || (act_rd.bank == b && act_rd.data_en)), .we(dw),
            .addr(dw ? wr.data_addr : act_rd.data_addr), .wdata(wr.data), .rdata(data[b]));
        q1_prim_sram_1rw #(.WIDTH(65), .DEPTH(128)) u_scale (
            .clock, .en(sw || (act_rd.bank == b && act_rd.scale_en)), .we(sw),
            .addr(sw ? wr.scale_addr : act_rd.scale_addr), .wdata(wr.meta), .rdata(meta[b]));
    end
endmodule

`default_nettype wire
