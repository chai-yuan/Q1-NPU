`default_nettype none

// 两区，每区 4 × 128 × 144b。Load 每拍写一列，Compute 同址读四列，下一拍返回。
// 同区读写互斥。原子按列 0..3 条带化，位序和 FP16/BF16 格式由计算端解释。
module q1_wgt_mem import q1_pkg::*; (
    input  wire           clock,
    input  wire wgt_wr_t  wgt_wr,
    input  wire wgt_rd_t  wgt_rd,
    output wire wgt_row_t wgt_data
);
endmodule

`default_nettype wire
