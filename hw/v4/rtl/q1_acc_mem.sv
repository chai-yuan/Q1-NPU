`default_nettype none

// 两区，每区 4 × 256 × 96b。每宏一字为四列 uFP24，读延迟两拍，先采样再选宏。
// Compute 独占一区做 1RW，VPU 可读另一区。两方均以 {addr,宏号} 定位四元组。
// Prefill 同址四宏对应四行，Decode 相邻四元组轮转四宏。VPU 取对齐的一对宏，
// 低编号宏进 lane 0..3，高编号宏进 lane 4..7。切区前旧访问须全部返回。
module q1_acc_mem import q1_pkg::*; (
    input  wire            clock,
    input  wire acc_port_t comp_port,
    output wire tile_t     comp_data,
    input  wire acc_rd_t   vpu_rd,
    output wire vec_t      vpu_data
);
endmodule

`default_nettype wire
