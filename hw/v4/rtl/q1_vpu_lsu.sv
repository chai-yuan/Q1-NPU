`default_nettype none

// VLD 从 Acc 对齐宏对或 VSP 的 8 × BF16 读入，固定两拍后返回寄存器号和值。
// VST 将 8 路转为 BF16 整字写 VSP。VQUANT_ST 输入已乘量化倍率，舍入饱和到
// [-127,127]，同一目的字先低后高两次握手凑齐 16 B。一次仅保留一个未拼完的字。
// Q8 数据与 scale 可分时提交。VST_SCALE 表示量化写的头部动作，addr 为 Act
// 数据块首字或 VSP 预留头字。G128 用 scales[0]，G32 同时给出四个值。
// 不得跨 HALT 遗留半字。idle 表示无待读返回、待写或半字，abort 丢弃残留。
module q1_vpu_lsu import q1_pkg::*; (
    input  wire                clock,
    input  wire                reset,
    input  wire                abort,
    input  wire                req_valid,
    output wire                req_ready,
    input  wire vmem_req_t     req,
    input  wire vec_t          store_data,
    input  wire bf16_t   [3:0] scales,
    output wire                wb_valid,
    output wire [1:0]          wb_reg,
    output wire vec_t          wb_data,
    output wire                idle,

    output wire acc_rd_t       acc_rd,
    input  wire vec_t          acc_data,
    output wire vsp_rd_t [1:0] vsp_rd,
    input  wire beat_t   [1:0] vsp_data,
    output wire vsp_wr_t       vsp_wr,
    output wire act_wr_t       act_wr
);
endmodule

`default_nettype wire
