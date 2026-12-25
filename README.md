# Q1-NPU

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Q1-NPU** 是一个面向分组缩放 1-bit 权重（GGUF `Q1_0` / `W1A8`）的开源神经网络推理加速器全栈项目，覆盖自定义指令集、可综合 SystemVerilog RTL、Verilator 协同仿真、55nm ASIC / FPGA PPA 评估以及零第三方依赖的 C11 驱动与推理软件栈，目标是在端侧 / FPGA / ASIC 平台上高效运行 1-bit 大语言模型（如 Qwen3 系列）与通用低比特推理负载。

---

## 当前进度与阶段状态

目前项目已迭代至 **v3.1**，打通了从 GGUF 模型加载、C11 推理软件栈、TCP 远程 Verilator 协同仿真到 55nm 综合后 STA 与 FPGA（`xczu3eg`）OOC 布局布线的完整闭环，并已在仿真中跑通 Qwen3 与 MAE 端到端推理。

当前 **v3.1 架构已冻结进入收尾与上板阶段**：工作重点转向 FPGA 真实板级 SoC 集成、Linux 驱动与实机跑分；v3 未实施的微架构优化、位平面混合精度及片上归约融合等想法已统一归档至 [`hw/v4/IDEAS.md`](hw/v4/IDEAS.md)，作为下一代架构的设计输入。

| 模块 / 方向 | 状态 | 当前情况与后续计划 |
| :--- | :---: | :--- |
| **核心 RTL (`hw/v3`)** | 已冻结 (`v3.1`) | `4×4` 微阵列（峰值 `1024 MACs/cyc`）、Load/Compute/Store 解耦流水线与流式 `uFP24` Epilogue 已跑通并完成 PPA 瘦身（55nm `1.72 mm²`，FPGA `46.7K LUT`） |
| **仿真与验证 (`hw/sim`)** | 已完成 | Verilator 单元测试与 TCP 远程 RTL 协同仿真（`v2` / `v3`）及硬件性能计数器均已打通 |
| **C11 软件栈 (`sw`)** | 进行中 | 完成 `driver / isa / accel / model` 分层、软硬统一后端，支持 Qwen3 与 MAE 推理包；待补充 FPGA 真机驱动（Linux DMA/MMIO） |
| **55nm ASIC 评估 (`hw/sta`)** | 已完成（综合后） | 完成 `v3.1` Yosys + OpenSTA 综合后时序与真实 SRAM 面积评估（SS `194.2 MHz` / TT `419.1 MHz`，总面积 `1.7217 mm²`）；尚未开展 P&R 与流片级签核 |
| **FPGA 实现 (`hw/fpga`)** | 进行中 | 完成 `xczu3eg` 非工程模式 OOC 综合与布局布线评估（`198.4 MHz`，`46.7K LUT / 35.6K FF / 41 BRAM / 72 DSP`）；**下一步集成 SoC Block Design 生成比特流并完成板级实测** |
| **工具与模型契约 (`tools`, `sw/tools`)** | 已完成 | 提供 GGUF 结构声明与随机合法模型生成、单文件纯 CPU 校验工具（`q1-infer-soft --check`）、NumPy 参考与精度比对脚本；训练任务已解耦出本仓库 |
| **下一代架构构想 (`hw/v4`)** | 规划中 | 已归档 v3 未完成优化、位平面 `W2/W4/W8` 混合精度、KV-Cache Attention 与片上流式归约等设想（见 [`hw/v4/IDEAS.md`](hw/v4/IDEAS.md)） |

---

## 参考项目

本仓库在 [`references/`](references/) 下以 Git Submodule 形式收录了若干优秀开源加速器与推理参考项目供学习与对照：

- **[Apache TVM VTA](https://github.com/apache/tvm-vta)**（[`references/tvm-vta`](references/tvm-vta)）：**本项目架构设计受启发最大的参考对象**，Q1-NPU v3 的 Load / Compute / Store 解耦指令队列、任务依赖同步机制与软件驱动分层均深受 VTA 启发。
- **[Gemmini](https://github.com/ucb-bar/gemmini)**（[`references/gemmini`](references/gemmini)）：参考其加速器微架构组织与端到端系统集成思路。
- **[RedMulE](https://github.com/pulp-platform/redmule)**（[`references/redmule`](references/redmule)）：参考其紧凑矩阵引擎与低精度硬件设计。
- **[TriXium](https://github.com/enjoy-digital/trixium)**（[`references/trixium`](references/trixium)）：面向 FPGA 的开源三值 LLM 加速器，与本项目目标高度相近，用于对照系统架构与带宽利用策略。
- **[NVIDIA NVDLA](https://github.com/nvdla/hw)**（[`references/nvdla`](references/nvdla)）提供 1,024 路 INT8 MAC 的[配置](references/nvdla/spec/defs/nv_medium_1024_full.spec)，用于研究卷积缓存、数据复用和后处理流水线。面积与模型对照见[总表](hw/sta/compare/README.md)。
- **[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)**（[`references/stable-diffusion.cpp`](references/stable-diffusion.cpp)）：基于 GGML 的纯 C/C++ 扩散模型推理与量化转换工具，用作 FLUX.2-klein 等图像生成/编辑模型在 `Q4_0` / `MXFP4` 下的独立参考实现与外部真值标杆。

---

## 目录导航与文档

- [`hw/`](hw/README.md)：硬件 RTL（[`v3/SPEC.md`](hw/v3/SPEC.md)、[`v3/BENCHMARKS.md`](hw/v3/BENCHMARKS.md)、[`v4/IDEAS.md`](hw/v4/IDEAS.md)）、仿真框架（`sim/`）、55nm STA（[`sta/`](hw/sta/README.md)）与 FPGA 评估（[`fpga/`](hw/fpga/README.md)）
- [`sw/`](sw/README.md)：C11 驱动、ISA 编码、插件化推理引擎（`q1-infer`）、单文件纯 CPU 校验/推理工具（`q1-infer-soft`）及各模型 GGUF 结构声明（`gguf_spec.py`）
- [`tools/`](tools/)：板级运维（`board/`）、NumPy 数值参考与精度分析工具（`precision/`）

---

## 许可证

本仓库自有代码基于 **[Apache License 2.0](LICENSE)** 开源。`references/` 及 `hw/icsprout55-pdk` 等第三方 Git Submodule 各自沿用其原有开源许可证。
