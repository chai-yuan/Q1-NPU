`default_nettype none

/*
============================================================================
q1_load_engine (Q1-NPU v4 外部数据加载引擎：Cmd-Gen / Data-Recv 解耦搬运)
----------------------------------------------------------------------------
模块职责与设计边界：
- 执行 OP_LOAD 与 OP_SYNC 指令，彻底剥离 BF16 动态量化逻辑，专注将外部内存
  中的权重、激活、VSP 数据及 PWL 查找表搬运至片上 1RW SRAM。
- 采用 Cmd-Gen / Data-Recv 解耦流水（内部元数据 FIFO 深度 META_DEPTH，默认 8）：
  - 前端按 2D 行生成 128-bit 读命令，连续行自动合并；当元数据 FIFO 有余量时，
    允许在当前指令尚未返回完毕前跨指令预发后续 OP_LOAD 的读命令；
  - 后端按序消费返回数据与元数据（目标体/Bank、行边界、指令末标记与 push_mask）；
  - 遇 OP_SYNC 时须等全部旧读命令返回且本地写入完全落定后再退休，杜绝乱序冒险。
- 四类目标写通路（片上写口无反压，单拍匹配 128-bit DMA 线速）：
  - Wgt (wgt_wr)：9 拍 16 B -> 8 个 18 B 权重原子齿轮箱，按列条带化写入，逐行
    丢弃 16 B 对齐填充；
  - Act (act_wr)：Q8_G128/G32 统一按 144 B 超块直通（第 0 拍写 65-bit scale 并
    置 dequant_en，后 8 拍写 128-bit 数据）；裸 INT8 按 8 拍写数据并清 dequant_en；
  - VSP (vsp_wr) / PWL_LUT (pwl_wr)：16 B 原样直通写入（首层 BF16 输入送 VSP
    交由 VPU 量化；PWL_LUT 经本引擎直接装填至 VPU）。
- 退休、异常与中止契约：
  - status.retire 必须与该指令最后一笔本地 SRAM 写使能同拍（或晚 1 拍，若写口
    存在流水寄存则随之对齐）拉高，绝不能以读命令被接收或早于写使能的拍为准；
  - 非法目标/格式、零尺寸、未对齐 dram_addr/stride 或片上地址越界置位
    status.fault（持平至复位）；
  - abort 当拍立即撤销全部片上写使能（wgt/act/vsp/pwl）、load_req.cmd.valid、
    status.retire 与 cmd_ready。
============================================================================
*/
module q1_load_engine import q1_pkg::*; #(
    parameter int unsigned META_DEPTH = 8
) (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    output wire rd_req_t        load_req,
    input  wire rd_rsp_t        load_rsp,
    output wire wgt_wr_t        wgt_wr,
    output wire act_wr_t        act_wr,
    output wire vsp_wr_t        vsp_wr,
    output wire pwl_wr_t        pwl_wr
);
endmodule

`default_nettype wire
