# Q1-NPU 硬件子系统 (`hw/`)

本目录包含 Q1-NPU 各代可综合 RTL 实现（历史归档 `v2/`、当前冻结基线 `v3/`、下一代构想 `v4/`），以及供各代硬件复用的公共仿真基础设施（`sim/`）、55nm 综合后时序面积分析流程（`sta/`）与 Vivado FPGA 综合/布局布线评估流程（`fpga/`）。

## 目录结构

```text
hw/
├── Makefile                   # 硬件顶层快捷入口（通过 HW=v2|v3 选择目标代际，默认 HW=v2）
├── v2/                        # 第二代硬件（历史基线：1×4 阵列与 64-bit 原子指令集）
│   ├── README.md              # v2 微架构设计、算术契约与 64-bit 指令集说明
│   └── rtl/                   # v2 可综合 SystemVerilog RTL 实现
├── v3/                        # 第三代硬件（当前 v3.1 冻结基线：4×4 微阵列、三队列解耦与流式 Epilogue）
│   ├── SPEC.md                # v3 架构与 128-bit 指令集规格书
│   ├── BENCHMARKS.md          # v3.0 / v3.1 55nm ASIC、FPGA OOC 与仿真性能基准记录
│   ├── q1_v3_arch.d2 / .svg   # v3 微架构拓扑图
│   └── rtl/                   # v3 可综合 SystemVerilog RTL 实现
├── v4/                        # 下一代架构审阅稿与 RTL 接口框架
│   ├── README.md              # v4 数据流、接口类别和实现边界
│   ├── REVIEW.md              # 当前构想审阅记录与实现前约束
│   ├── IDEAS.md               # v3 未实施的优化与扩展设想（混合精度位平面、流式归约等）
│   └── rtl/                   # 仅接口与功能约定的 v4 空模块
├── probe/                     # 平台接入、AXI4 带宽/延迟剖析与板级自检探针核（与 q1_soc_top 同端口签名）
│   ├── README.md              # 寄存器手册、测试模式与延迟/带宽测绘说明
│   └── rtl/                   # 探针核 RTL 与纯 Verilog-2001 Vivado BD 包装层
├── sim/                       # 公共仿真验证环境
│   ├── sim_top/               # Verilator 统一仿真顶层（AXI4-Lite Master + 64b AXI4 Slave BFM）
│   ├── simple_test/           # Verilator + DPI-C 离线回归：CLI 运行器与固定用例
│   └── remote_sim/            # Verilator + TCP 协同仿真：MMIO 寄存器 / AXI 内存 RPC 服务端与客户端
├── sta/                       # 公共 55nm 综合与静态时序面积分析流程（sv2v + Yosys + OpenSTA）
├── fpga/                      # Vivado 板级 SoC 构建与双视图报告流程（common/ + fz3b/）
└── icsprout55-pdk/            # ICS55 开源 55nm PDK 子模块（默认跟踪 ics55-v1 7T H7C 库）
```

公共 `sim/`、`sta/` 与 `fpga/` 均通过 `HW=v2|v3` 定位目标代际的 RTL 源码目录（`hw/Makefile` 与 `hw/sta` 默认 `HW=v2`，`hw/fpga` 默认 `HW=v3`）。

## 快速开始

可在仓库根目录通过顶层 `hw/Makefile` 调用（以当前主力 `HW=v3` 为例）：

```sh
# 构建 simple_test 与 remote_sim 两个仿真器
make -C hw HW=v3 build

# 运行离线回归和 TCP 协同仿真专项测试
make -C hw HW=v3 test

# 启动 TCP 协同仿真服务端（默认监听 127.0.0.1:12345，供 sw/ ACCE=remote 连接）
make -C hw HW=v3 remote-run

# 运行 55nm Yosys + OpenSTA 综合后时序与面积分析
make -C hw HW=v3 sta

# 运行 Vivado FPGA 非工程模式 OOC 综合与布局布线评估
make -C hw HW=v3 fpga
```

## 离线回归仿真 (`sim/simple_test/`)

[`sim/simple_test/`](sim/simple_test/README.md) 提供基于 Verilator + DPI-C 的命令流/内存镜像离线回归环境，支持 `HW=v2` 固定用例及 `HW=v3` 算子/后处理烟雾与精度回归：

```sh
make -C hw/sim/simple_test HW=v3 test   # 构建、运行并校验 v3 用例
make -C hw/sim/simple_test HW=v2 test   # 构建、运行并校验 v2 固定用例
```

详细说明见 [`sim/simple_test/README.md`](sim/simple_test/README.md)。

## 远程协同仿真 (`sim/remote_sim/`)

`sim/remote_sim/` 以 SoC 接入顶层（`q1_soc_top`）为被测核心提供全真 SoC 模式的 TCP 协同仿真：上层软件栈像在 Zynq ARM 上操作真实内存映射外设一样，通过 `MMIO_WRITE / MMIO_READ` 读写 `s_axi_control` 寄存器，并通过突发级 `READ_A/READ_R` 与 `WRITE_A/WRITE_R` 响应 `m_axi_gmem` 64/128-bit AXI4 主接口的内存事务与 `RRESP/BRESP` 响应编码。绕开驱动编写直连测试时请参见 [`sim/remote_sim/PROTOCOL.md`](sim/remote_sim/PROTOCOL.md)。

```sh
make -C hw/sim/remote_sim HW=v3         # 构建 build/Vbnn_sim_top
make -C hw/sim/remote_sim HW=v3 test    # 检查 MMIO 字节使能和 DMA 传输中复位
make -C hw/sim/remote_sim HW=v3 run     # 在 127.0.0.1:12345 启动 server
```

`remote_sim/tests/` 共用一个 TCP 客户端。`HW=v2` 检查 MMIO 字节使能，`HW=v3` 另测 DMA 传输中的软复位与恢复，`HW=probe` 检查 DDR 时序和带宽模型，`HW=v4` 在指定读拍和写子突发上注入 AXI 错误并检查排空。v4 可指定 `AXI_DATA_WIDTH=64` 或 `128`。

固定镜像与算子精度由 `simple_test` 验证。软件栈可通过 `make -C sw test-remote-v3` 或 `make -C sw test-remote-v4` 进行端到端协同仿真自检。

## 55nm 时序与面积分析 (`sta/`)

[`sta/`](sta/README.md) 使用 `sv2v` → `yosys` → `opensta` 对目标顶层做 post-synthesis 分析，自动输出各 corner 的 Fmax、逻辑与真实 SRAM 面积以及关键路径报告：

```sh
make -C hw/sta HW=v3               # v3 (q1_core_top) 综合 + STA 报告
make -C hw/sta HW=v3 FAMILY=H7CL   # 切换库族
```

## FPGA 板级实现与报告流程 (`fpga/`)

[`fpga/`](fpga/README.md) 按板卡组织（`common/` + `fz3b/`），采用单 Vivado 进程顺序执行完整 SoC 综合、布局布线、比特流生成（含 `fpga_manager` `.bit.bin` 转换）并自动提取 `q1_soc_top` 关键模块与整板双视图报告：

```sh
make -C hw/fpga                    # 默认 fz3b + v3 完整流程 -> .bit + .bit.bin + report.md
make -C hw/fpga HW=probe           # 构建轻量探针核用于板级快速点亮与 DDR 测绘
make -C hw/fpga synth              # 仅综合快速摸底资源
```

各代硬件详细架构与基准数据请参见 [`v3/SPEC.md`](v3/SPEC.md)、[`v3/BENCHMARKS.md`](v3/BENCHMARKS.md) 与 [`v2/README.md`](v2/README.md)。
