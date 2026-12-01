# Q1-NPU 硬件子系统 (`hw/`)

本目录包含 Q1-NPU 各代可综合 RTL 实现（当前为第二代 `v2/`），以及供各代硬件复用的公共仿真基础设施（`sim/`）与 post-synthesis 时序面积分析流程（`sta/`）。

## 目录结构

```text
hw/
├── Makefile                   # 硬件顶层快捷入口（默认 HW=v2）
├── v2/                        # 第二代硬件（BNN v2 计算核心与 Zynq SoC AXI 接入层）
│   ├── README.md              # v2 微架构设计、算术契约与 64-bit 原子指令集说明
│   └── rtl/                   # v2 可综合 SystemVerilog RTL 实现
├── sim/                       # 公共仿真验证环境
│   ├── sim_top/               # Verilator 统一仿真顶层（AXI4-Lite Master + 64b AXI4 Slave BFM）
│   ├── simple_test/           # Verilator + DPI-C 离线回归：CLI 运行器与固定用例
│   └── remote_sim/            # Verilator + TCP 协同仿真：MMIO 寄存器 / AXI 内存 RPC 服务端与客户端
├── sta/                       # 公共综合与静态时序面积分析流程（sv2v + Yosys + OpenSTA）
└── icsprout55-pdk/            # ICS55 开源 55nm PDK 子模块（默认跟踪 ics55-v1 7T H7C 库）
```

公共 `sim/` 与 `sta/` 均通过 `HW ?= v2`（及 `RTL_DIR`）定位目标代际的 RTL 源码目录（默认 `hw/v2/rtl/`）。

## 快速开始

可在仓库根目录通过顶层 `hw/Makefile` 调用，或直接进入对应子目录构建运行：

```sh
# 构建 simple_test 与 remote_sim 两个仿真器
make -C hw build

# 运行全套硬件回归（离线固定用例校验 + TCP 协同仿真端到端比对）
make -C hw test

# 启动 TCP 协同仿真服务端（默认监听 127.0.0.1:12345，供 sw/ ACCE=remote 连接）
make -C hw remote-run

# 运行 Yosys + OpenSTA post-synthesis 时序与面积分析
make -C hw sta
```

## 离线回归仿真 (`sim/simple_test/`)

[`sim/simple_test/`](sim/simple_test/README.md) 提供基于 Verilator + DPI-C 的命令流/内存镜像离线回归环境，当前内置取自 Qwen3-zh-5k 第 0 层 `blk.0.attn_q.weight`（K=512、N=512、G=128，M=16）的固定 W1A8 回归用例：

- `full_i8`：`BNN_OP_GEMM`，K=512，跨 4 个 K 块累加；
- `tile_i8`：`BNN_OP_GEMM`，K=128；
- `tile_f32`：`BNN_OP_GEMM_F32`，K=128，FP32 输入为 INT8 值的精确 `2^-6` 缩放。

```sh
make -C hw/sim/simple_test test    # 构建、运行并校验固定用例
make -C hw/sim/simple_test run     # 只运行
make -C hw/sim/simple_test check   # 校验上一次运行结果
make -C hw/sim/simple_test gen     # 从 Qwen3-zh-5k GGUF 重新生成用例（需要 numpy）
```

详细说明见 [`sim/simple_test/README.md`](sim/simple_test/README.md)。

## 远程协同仿真 (`sim/remote_sim/`)

`sim/remote_sim/` 以 SoC 接入顶层（`bnn_soc_top`）为被测核心提供全真 SoC 模式的 TCP 协同仿真：上层软件栈像在 Zynq ARM 上操作真实内存映射外设一样，通过 `MMIO_WRITE / MMIO_READ` 读写 `s_axi_control` 寄存器（校验 `CORE_ID`、配置 `DATA_BASE`、写入 `CMD_LO / CMD_HI`、触发 `CTRL_STATUS.LAUNCH` 并轮询 `DONE / ERROR`），同时在后台响应仿真器 `m_axi_gmem` 64-bit AXI4 主接口发起的 `READ_BURST / READ / WRITE` 内存事务。核心 `BUSY` 期间，状态轮询默认按 `--mmio-poll-cycles 128` 节流（核心一旦转为空闲立即放行），仿真在无工作且无待处理 MMIO 请求时暂停推进时钟。

主循环内置周期级性能探针：每拍采样一次，统计每个探针的命中周期数、触发次数、平均/最长持续时间，进程退出时打印汇总及墙钟/仿真速度/等待主机的时长。`--probe-interval N` 每 N 拍打印一行增量，`--no-probes` 完全关闭采样与报告。

```sh
make -C hw/sim/remote_sim          # 构建 build/Vbnn_sim_top
make -C hw/sim/remote_sim test     # 用 tests/mock_client.py 跑通固定用例并比对输出
make -C hw/sim/remote_sim run      # 在 127.0.0.1:12345 启动 server
```

软件栈可通过 `make -C sw ACCE=remote` 构建远程协同仿真后端直连该服务，或执行 `make -C sw test-remote` 一键完成自检。

## 时序与面积分析 (`sta/`)

`sta/` 使用 `sv2v` → `yosys` → `opensta` 对目标顶层（默认 `TOP=bnn_core_top`）做 post-synthesis 分析，自动输出每个 corner 的 Fmax、逻辑面积、DFF/组合单元数以及关键路径。默认使用 ICS55 H7CR (RVT) 和 4 个 setup corner，SRAM 使用 `TARGET_ASIC` 占位模型。

```sh
make -C hw/sta                     # 综合 + STA + reports/<run>/report.md
make -C hw/sta FAMILY=H7CL
```

详细配置项、Corner 选择与限制说明见 [`sta/README.md`](sta/README.md)。各代硬件微架构与指令集说明请参见对应代际目录文档（如 [`v2/README.md`](v2/README.md)）。
