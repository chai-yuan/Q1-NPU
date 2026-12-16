# Q1-NPU v4 仿真与外围环境后续改造备忘

本文件记录在审阅 `hw/v4/rtl/` 期间发现的、属于仿真平台/外围工具链而非 RTL 核心设计本身的后续待办项。

---

## 1. 仿真顶层观测解耦（来自 `q1_soc_top` 审阅）
- **背景**：v4 `q1_soc_top` 保持 SIM / FPGA / ASIC 端口 100% 一致，不在业务 RTL 中引入 `` `ifdef TARGET_SIM `` 调试端口，也不强制约定内部观测线 `u_soc.soc_busy / soc_done / soc_error`。
- **后续动作**：适配 v4 仿真顶层（如 `hw/sim/sim_top/bnn_sim_top.sv` 与 `bnn_sim_cmd_stream.sv`）时，将任务完成/忙碌/错误检测统一改为通过 `s_axi_control_*` 轮询状态寄存器 + 监听 `irq`，移除对 `q1_soc_top` 内部信号的层次化引用。

---

## 2. 上层软件/汇编助记符区分 `W8` 与 `A8`（来自 `Compute` 子系统审阅）
- **背景**：硬件枚举 `q1_pkg::weight_e` 仅保留单一 `W_I8` 译码路径，缩放格式通过 `OP_GEMM` -> `dot_step_t.scale_bf16` 切换（避免硬件冗余分支和切格式时的码本排空）。
- **后续动作**：在上层编译器/汇编器/软件指令封装中，按语义提供 `W8`（`W_I8 + scale_bf16=0`，FP16 缩放权重）与 `A8` / `KV8`（`W_I8 + scale_bf16=1`，BF16 缩放 KV-Cache 右矩阵）两个助记符别名以提升可读性。
