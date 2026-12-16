`default_nettype none

/*
============================================================================
q1_core_top (Q1-NPU v4 协议无关 128-bit 计算核心与面积考核顶层)
----------------------------------------------------------------------------
模块职责与设计边界：
- 组装 Q1-NPU v4 协议无关计算核心的全部功能子模块与片上分区 1RW SRAM，对外仅
  暴露任务提交/状态口（对接 q1_soc_ctrl）、dma_busy 保险门控，以及三路固定
  128-bit 顺序流式外部搬运口（fetch_req/rsp、load_req/rsp、store_req/rsp）。
- 外部 AXI 位宽转换、4 KiB 切分、全局基址重定位、错误汇总与排空编排均属 SoC
  壳层，本核不引入跨平台架构参数分叉。
- 内部包含前端与四大解耦执行引擎，引擎间仅通过 12 路全连接信号量与分区 1RW
  SRAM 交接（片上访存冲突由指令流调度规避，存储口无反压）：
  - 前端：q1_fetch_unit（信用制双缓冲取指与公共头校验）、q1_dispatch（四条
    16 项顺序队列 + q1_semaphore_unit）
  - 四大执行引擎：q1_load_engine、q1_compute_engine、q1_vpu_engine、
    q1_store_engine
  - 片上存储：Wgt (2区)、Act (2区 Data+Scale)、Acc (2区)、VSP (4 Bank) 与
    VPU 内置 PWL LUT / IMEM
- 任务收尾与异常/中止契约：
  - Ctrl 通过 launch_valid/launch_ready 提交单批上下文，Core 独占至结束；
  - OP_FINISH 不入队列而由本顶层统一收尾：仅当 finish_seen、四队列全空、
    四引擎均空闲且外部 dma_busy == 0 时输出单拍 status.done；
  - 所有核内错误信号（decode_err / sem_overflow / engine_fault[3:0]）均持平
    至复位；
  - abort 当拍优先于一切提交，立即撤销核内写使能、退休与 done，并可直接撤销
    Core <-> DMA 侧的 req.valid（q1_soc_dma 同拍停接 Core，外部 AXI *VALID
    保持由 DMA 独立兜底），等待外层排空后由同步 reset 清核。

内部模块拓扑：
  launch / abort / status <--> q1_soc_ctrl        fetch/load/store (128b) <--> q1_soc_dma
                                                        |
                                                        v
                                           +-------------------------+
                                           |      q1_fetch_unit      |
                                           +------------+------------+
                                                        v
                                           +-------------------------+
                                           |       q1_dispatch       |
                                           | (4x16 队列 + 12 信号量)  |
                                           +--+-----+-------+-----+--+
                                              v     v       v     v
                                           [Load] [Comp]  [VPU] [Store]
                                              |    ^  |   ^  |     ^
                                              v    |  v   |  v     |
  +-----------------------------------------------------------------------------------+
  | Wgt SRAM 0/1 | Act SRAM 0/1 (Data+Scale) | Acc SRAM 0/1 | VSP SRAM 0..3 | PWL LUT |
  |   L写 / C读  |     L写 / VPU回写 / C读   |  C读写 / V读 | L/V写 / V/S读 | L写/V读 |
  +-----------------------------------------------------------------------------------+
============================================================================
*/
module q1_core_top import q1_pkg::*; (
    input  wire               clock,
    input  wire               reset,
    input  wire               abort,
    input  wire               launch_valid,
    output wire               launch_ready,
    input  wire launch_t      launch,
    output wire core_status_t status,

    input  wire               dma_busy,
    output wire rd_req_t      fetch_req,
    input  wire rd_rsp_t      fetch_rsp,
    output wire rd_req_t      load_req,
    input  wire rd_rsp_t      load_rsp,
    output wire wr_req_t      store_req,
    input  wire wr_rsp_t      store_rsp
);
endmodule

`default_nettype wire
