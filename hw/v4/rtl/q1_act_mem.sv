`default_nettype none

// 两区，每区 Data 1024 × 128b 和 Scale 128 × 65b 各一个独立 1RW 口。
// 同一 Block128 的八个数据字共用 data_addr[9:3] 对应的 scale_addr。
// 每区仅一个所有者。Load 与 VPU 可写不同区，Compute 只读，两个读口均下一拍返回。
// 允许单独写 scale，生产者写完数据和 scale 后才能交接。
module q1_act_mem import q1_pkg::*; (
    input  wire             clock,
    input  wire act_wr_t    load_wr,
    input  wire act_wr_t    vpu_wr,
    input  wire act_rd_t    act_rd,
    output wire beat_t      act_data,
    output wire act_scale_t act_meta
);
endmodule

`default_nettype wire
