`default_nettype none

/*
============================================================================
q1_vpu_lsu (Q1-NPU v4 向量访存、双行解交错与 BF16/Q8 量化打包单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 承担 VPU 对片上 Acc / VSP / Act 三类存储的读写、格式转换与量化打包，经由
  单路 req_valid/req_ready 接收微访存请求（单发射 VPU 仅需单路 vsp_rd/vsp_data）。
- 合法 (target, op) 访问矩阵（越界或非法组合由上游引擎拦截报 fault）：
  - VM_ACC：仅支持 VLD_DATA（按 req.addr[8:0] = {acc_addr[7:0], pair_sel}
    读取对齐宏对，固定 2 拍返回 wb_valid/wb_reg/wb_data）；
  - VM_ACT：仅支持 VST_Q8 与 VST_SCALE（scale_addr = req.addr[9:3]）；
  - VM_VSP：支持 VLD_DATA（8×BF16 转 uFP24，固定 2 拍返回）、VST_BF16、
    VST_Q8 与 VST_SCALE。
- 写回转换、打包与双行解交错（dual_row）：
  - 常规模式（dual_row == 0）：VST_BF16 将 8 路 uFP24 转为 8×BF16 整字写 VSP；
    VST_Q8 将已乘量化倍率的 8 路输入舍入饱和至 [-127,+127]，先低后高 2 次握手
    凑齐 16 B 写入同一目的字（仅保留一个未拼完半字）；
  - 双行模式（dual_row == 1，用于 Prefill 从 Acc 读出 [行0四列, 行1四列] 恢复
    标准行主序）：利用内部双行拼包缓存，VST_BF16 每 2 拍凑齐两行各 8×BF16、
    VST_Q8 每 4 拍凑齐两行各 16×INT8，随后连续两拍分别写入 req.addr（行 0）
    与 req.addr + row1_stride（行 1），零额外微指令保持满速 8 路吞吐；
  - VST_SCALE 独立提交单行头部（Act Scale 字或 VSP 16 B 预留头字）：G128 用
    scales[0]，G32 同时提交 scales[3:0]；数据与 scale 可分时提交。
- 排空与中止：不得跨 HALT 遗留未拼完半字或双行打包残态；idle 表示无在途读返回、
  待写回或未拼完缓存；abort 当拍立即撤销全部读写使能并丢弃残留缓存。
============================================================================
*/
module q1_vpu_lsu import q1_pkg::*; (
    input  wire                clock,
    input  wire                reset,
    input  wire                abort,
    input  wire                dual_row,
    input  wire [9:0]          row1_stride,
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
    output wire vsp_rd_t       vsp_rd,
    input  wire beat_t         vsp_data,
    output wire vsp_wr_t       vsp_wr,
    output wire act_wr_t       act_wr
);
endmodule

`default_nettype wire
