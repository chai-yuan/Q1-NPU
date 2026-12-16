`default_nettype none

/*
============================================================================
q1_vsp_mem (Q1-NPU v4 四体独立 128-bit 向量暂存片上 1RW 存储体)
----------------------------------------------------------------------------
模块职责与设计边界：
- 物理规格：4 个独立 VSP_DEPTH × 128b 同步 1RW Bank（VSP_DEPTH 集中定义于
  q1_pkg，默认 512 字 = 32 KiB，紧凑档 256 字 = 16 KiB），统一存放 BF16
  （8×16b）与 Q8（16×8b / 16 B 头字）整字数据。
- 四路访问与低开销互连：
  - 对接 load_wr、vpu_rd（单发射 VPU 合并单读口）、vpu_wr 与 store_rd 共 4 路
    访问者：每 Bank 地址/使能口为规整 4:1 MUX，写数据口为 2:1 MUX；
  - 同 Bank 每拍至多服务 1 个读或写（由指令调度与信号量保证，无反压）；只要
    目标 Bank 互异，四路访问可同拍完全并行。
- 固定 2 拍读延迟：
  - 每 Bank 读出口均加 1 级 128-bit 采样寄存器隔断 SRAM 时序路径，再按请求时
    寄存的 bank 分别经 4:1 MUX 返回给 vpu_data 与 store_data，整字写入。
============================================================================
*/
module q1_vsp_mem import q1_pkg::*; (
    input  wire                clock,
    input  wire vsp_wr_t       load_wr,
    input  wire vsp_rd_t       vpu_rd,
    output wire beat_t         vpu_data,
    input  wire vsp_wr_t       vpu_wr,
    input  wire vsp_rd_t       store_rd,
    output wire beat_t         store_data
);
    wire beat_t [3:0] raw;
    beat_t [3:0] captured;
    logic [1:0][1:0] vb, sb;
    always_ff @(posedge clock) begin
        captured <= raw;
        vb <= {vb[0], vpu_rd.bank};
        sb <= {sb[0], store_rd.bank};
    end
    assign vpu_data = captured[vb[1]];
    assign store_data = captured[sb[1]];
    for (genvar b = 0; b < 4; b++) begin : g_bank
        wire ld = load_wr.en && load_wr.bank == b;
        wire vw = vpu_wr.en && vpu_wr.bank == b;
        wire vr = vpu_rd.en && vpu_rd.bank == b;
        wire st = store_rd.en && store_rd.bank == b;
        q1_prim_sram_1rw #(.WIDTH(128), .DEPTH(VSP_DEPTH)) u_mem (
            .clock, .en(ld || vw || vr || st), .we(ld || vw),
            .addr(ld ? load_wr.addr : vw ? vpu_wr.addr : vr ? vpu_rd.addr : store_rd.addr),
            .wdata(ld ? load_wr.data : vpu_wr.data), .rdata(raw[b]));
    end
endmodule

`default_nettype wire
