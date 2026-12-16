`default_nettype none

/*
============================================================================
q1_store_engine (Q1-NPU v4 纯流式 2D 外部写回引擎)
----------------------------------------------------------------------------
模块职责与设计边界：
- 执行 OP_STORE 与 OP_SYNC 指令，剥离全部后处理算术与参数缓存，仅从片上 VSP
  连续读取 128-bit（16 B）字流式写回外部内存（不直读 Acc）。
- 2D 突发合并与写命令/数据顺序契约：
  - 行尾非整 16 B 有效字节经 16-bit strb 标记；仅当行间物理地址连续且每行整拍
    对齐（bytes_per_row[3:0] == 0）时跨行合并为单笔写命令，其余按行发命令；
  - 与 q1_soc_dma 保持顺序约定：每笔合并或单行写命令的 store_req.cmd 必须先于
    或同拍于该命令首拍 store_req.data 完成握手；
  - 跨行可连续推送命令与数据，无需逐行干等写响应。
- 固定读延迟与反压适配：
  - q1_vsp_mem 读延迟固定 2 拍且无反压，发起 vsp_rd 前须为在途返回预留内部
    弹性缓冲槽位（约 4 × 128b），保证满速 II=1 流水同时在 store_rsp.data_ready
    拉低时严格保持 data / strb / last 稳定不丢数。
- 退休、异常与中止契约：
  - 一次只处理一条 OP_STORE，收齐本条指令全部写命令对应的 store_rsp.done 脉冲后
    统一退休并释放 VSP Bank；遇 OP_SYNC 时旧写已全部结束，直接安全退休；
  - 非法尺寸、未对齐 dram_addr/stride 或 VSP 地址越界置位 status.fault（持平至复位）；
  - abort 当拍立即撤销 vsp_rd.en、store_req.cmd.valid、store_req.data_valid、
    status.retire 与 cmd_ready。
============================================================================
*/
module q1_store_engine import q1_pkg::*; (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    output wire vsp_rd_t        vsp_rd,
    input  wire beat_t          vsp_data,
    output wire wr_req_t        store_req,
    input  wire wr_rsp_t        store_rsp
);
endmodule

`default_nettype wire
