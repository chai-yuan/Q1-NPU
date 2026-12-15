`default_nettype none

// 四个独立的 VSP_DEPTH × 128b 1RW Bank。每 Bank 每拍至多一个访问，由调度保证。
// 读延迟两拍，先在每 Bank 采样，再按请求时的 bank 返回给原读者。整字写入。
// 端口数表示可能的访问者，不能据此假设五个访问可同时成立。
module q1_vsp_mem import q1_pkg::*; (
    input  wire                clock,
    input  wire vsp_wr_t       load_wr,
    input  wire vsp_rd_t [1:0] vpu_rd,
    output wire beat_t   [1:0] vpu_data,
    input  wire vsp_wr_t       vpu_wr,
    input  wire vsp_rd_t       store_rd,
    output wire beat_t         store_data
);
endmodule

`default_nettype wire
