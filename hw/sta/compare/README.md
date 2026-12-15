# Q1 与开源加速器对照

| 指标 | Q1 v3.1 | TriXium | TVM VTA | Gemmini | NVDLA-1024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 参考源码版本 | `e0196c9` | `5833eb0` | `d4a15f6` | `b82d49c` | [`1a65f1f`](../../../references/nvdla/spec/defs/nv_medium_1024_full.spec) |
| **55 nm 规约** · 来源 | ICS55 综合 | 部件估算 | 部件估算 | 论文＋宏估算 | ICS55 综合 |
| 配置 | 4×4 | YPCB 8 通道 | 16×16 | 16×16 | `nv_medium_1024_full` |
| 面积边界 | 整核含 SRAM | 点积＋部分存储 | 点积＋五类存储 | 系统扣 Rocket | 整核逻辑，SRAM 黑盒 |
| 整核标准单元数 | 353,270 | — | — | — | 1,924,043 |
| 整核 DFF 数 | 54,237 | — | — | — | 309,606 |
| **已计逻辑（mm²）** | **0.9369** | ≈0.218 | ≈0.260 | ≈1.05 | **5.5795** |
| SRAM 实例数 | 18 | — | — | — | 80 |
| SRAM 容量（KiB） | 115.03 | 864 | 480 | 320 | 588.56 |
| 单列 SRAM（mm²） | 0.7848 | ≈6.00 | ≈2.67 | ≈1.78 | — |
| 逻辑与 SRAM 合计（mm²） | 1.7217 | ≈6.22 | ≈2.93 | ≈2.83 | — |
| 峰值计算类型 | W1A8 | 三值 × INT8 | INT8 | INT8 | INT8 |
| 峰值 MAC/周期 | 1,024 | 1,024 | 256 | 256 | 1,024 |
| 194.2 MHz 假设峰值（GMAC/s） | 198.86 | 198.86 | 49.72 | 49.72 | 198.86 |
| 55 nm 整核 SS Fmax（MHz） | 194.2 | — | — | — | — |
| **已有 ICS55 点积** · 维度 | 128 | 128 | 128 | — | — |
| 权重 × 激活 | 二值 × INT8 | 三值 × INT8 | INT8 × INT8 | — | — |
| II（周期/组） | 2 | 1 | 1 | — | — |
| 标准单元数 | 4,095 | 10,854 | 59,205 | — | — |
| DFF 数 | 121 | 1,654 | 2,132 | — | — |
| 单实例面积（µm²） | 9,253.7 | 27,201.2 | 130,144.6 | — | — |
| 每拍一组估算面积（µm²） | 18,507.4 | 27,201.2 | 130,144.6 | — | — |
| TT 25 °C Fmax（MHz） | 556.1 | 813.6 | 469.1 | — | — |
| SS −40 °C Fmax（MHz） | 305.0 | 446.6 | 250.1 | — | — |
| SS 125 °C Fmax（MHz） | 306.8 | 446.9 | 253.0 | — | — |
| 峰值密度（Gdot/s/mm²） | 16.48 | 16.42 | 1.92 | — | — |
| **原始 ASIC** · 来源 | 仓库基线 | — | — | 论文 | NVIDIA 估算（256 KB CBUF） |
| 工艺（nm） | 55 | — | — | 22 | 28 / 16 |
| 面积边界 | `q1_core_top` | — | — | 系统含 Rocket | 整核含内部存储 |
| 面积（mm²） | 1.7217 | — | — | 1.029 | 3.0 / 1.8 |
| **FPGA** · 来源 | 仓库 OOC | 上游布局 | — | — | — |
| 器件 | XCZU3EG | XC7K480T | — | — | — |
| LUT | 46,743 | 216,000 | — | — | — |
| FF | 35,551 | — | — | — | — |
| BRAM tiles | 41 | 856.5 | — | — | — |
| DSP | 72 | — | — | — | — |
| **模型** · 来源 | 仓库仿真 | 上游实板 | 论文 | 论文仿真 | NVIDIA 估算 |
| Qwen3-Nano · Prefill 45 token（周期） | 892,523 | — | — | — | — |
| Qwen3-Nano · Prefill 194.2 MHz 折算（tok/s） | ≈9,791 | — | — | — | — |
| Qwen3-Nano · Decode 3 token（总周期） | 407,243 | — | — | — | — |
| Bonsai 1.7B · YPCB Decode（tok/s） | — | 35.2 | — | — | — |
| Bonsai 8B · YPCB Decode（tok/s） | — | 8.11 | — | — | — |
| Bonsai 1.7B · FK33 Decode（tok/s） | — | 106.3 | — | — | — |
| Bonsai 8B · FK33 Decode（tok/s） | — | 30.3 | — | — | — |
| ResNet-18 · Pynq-Z1 / Cortex-A9 | — | — | 4.4× | — | — |
| ResNet-18 · Ultra96 / Cortex-A53 | — | — | 4.7× | — | — |
| ResNet-50 · 1 GHz（帧/s） | — | — | — | 22.8 | 153 |
| ResNet-50 · SDRAM 带宽（GB/s） | — | — | — | — | 15 |
| AlexNet · 1 GHz（帧/s） | — | — | — | 79.3 | — |
| MobileNetV2 · 1 GHz（帧/s） | — | — | — | 18.7 | — |

## 结果解读

2026-12-15 汇总。`≈` 表示估算，`—` 表示缺项或不适用。新增设计时参照[一次性综合指南](ANALYSIS.md)。

**整核逻辑面积**可直接核对 Q1 和 NVDLA-1024。两者均用 ICS55 H7CR 映射，扣除 SRAM 后，NVDLA 的逻辑面积约为 Q1 的 5.96 倍。这个比值包含精度、算子和接口的差异。TriXium 和 VTA 只统计了部分模块。

**峰值吞吐**按 `GMAC/s = MAC/周期 × 194.2 / 1000` 计算。194.2 MHz 来自 Q1 最差角，其他设计仅作同频假设。模型成绩沿用各自平台的测试条件，Q1 的 Nano Prefill 与 TriXium 的 1.7B Decode 无法直接计算加速比。

## 整核与模型数据来源

### Q1 v3.1

[冻结基线 `e6a93a7`](../../v3/BENCHMARKS.md) 的 `q1_core_top` 含 0.9369301 mm² 逻辑和 0.7847921 mm² SRAM。[18 颗宏](../../v3/SPEC.md)包括 4 颗 `1024×128`、2 颗 `128×33`、8 颗 `256×128` 和 4 颗 `256×144`。FPGA 数据来自 `q1_soc_top` 独立布局布线。

[两次 Verilator 回归](../../v3/BENCHMARKS.md#功能验证与性能测试)使用不同输入。45 token Prefill 按 194.2 MHz 折算。另一次在 21 token Prefill 后生成 3 token，未计实板主机耗时。

### NVDLA-1024

本地综合使用 [nv_medium_1024_full](../../../references/nvdla/spec/defs/nv_medium_1024_full.spec) 的 `NV_nvdla` 顶层。[分区统计](nvdla-1024-partitions.csv)每行已按实例数汇总。两个 CMAC 分区合计 1.2927 mm²，SDP 占 1.3197 mm²，双访存接口、CDP、PDP 和控制等所在的 `partition_o` 占 1.8557 mm²。全核时序单元占 2.0139 mm²，组合单元占 3.5656 mm²。

[SRAM 清单](nvdla-1024-sram.csv)共 18 种、80 个黑盒，合计 4,821,512 位，其中 CBUF 占 512 KiB。映射前后黑盒实例数一致，Yosys `check` 报告 0 个问题。逐项累加 Liberty 面积为 5,579,537.88 µm²，与 `stat -liberty` 一致。[生成配置和兼容处理](ANALYSIS.md#nvdla-1024)记录了本次综合边界。

[NVIDIA Primer](https://nvdla.org/primer.html#example-area-and-performance-with-nvdla) 的 28/16 nm 面积含内部存储，采用 **256 KB CBUF**。153 帧/s 是该示例在 1 GHz、15 GB/s SDRAM 带宽下的 INT8 ResNet-50 估算。

### TriXium、VTA 与 Gemmini

存储估算采用 [ICS55 SRAM](../../icsprout55-pdk/IP/SRAM/) 的 `ss1p08v125ccmax` Liberty 面积。`1024×128` 单端口宏每颗 16 KiB、0.08899946 mm²，`128×144` 宏每颗 0.02700249 mm²。容量按有效位数统计，面积含补齐的位宽和深度。端口冲突、仲裁和时序尚未验证。

- **TriXium** 按 [YPCB `ypcb_pff2`](../../../references/trixium/doc/boards.md#ypcb-00338-1p1) 的 8 个通道计入 8 个三值点积。[共享存储](../../../references/trixium/gateware/core/core.py) 256 KiB 和 [8 路读 FIFO](../../../references/trixium/gateware/memory/axi.py)（每路 `2048×256` 位）共用 48 颗 16 KiB 宏。[每路 X 缓冲](../../../references/trixium/gateware/core/pipe.py)为 `96×1024` 位，按读宽共拼 64 颗 `128×144` 宏。未计 Q8、解包、缩放累加、向量单元、控制和其他缓冲。若 FIFO 深度降至 512 拍，小计从约 6.22 降至 4.08 mm²。
- **VTA** 按[仓库 sim 配置](../../../references/tvm-vta/config/vta_config.json)的 256 路乘法估为两个 128 路点积。微操作、输入、权重、累加、[输出](../../../references/tvm-vta/config/pkg_config.py)分别为 32、32、256、128、32 KiB，合计 30 颗 16 KiB 宏。未计累加逻辑、张量 ALU、调度、DMA 和队列。[Moreau 等，§5、Fig. 8](https://arxiv.org/pdf/1807.04188v3)报告 ResNet-18 相对各板 CPU 的加速比。
- **Gemmini** 按 [Genc 等，Fig. 6、§IV](https://arxiv.org/pdf/1911.09925v3) 扣除 Rocket、Scratchpad 和 Accumulator 后缩放逻辑，`(1.029 − 0.171 − 0.544 − 0.146) × (55/22)² = 1.05 mm²`。256 + 64 KiB 存储折合 20 颗 16 KiB 宏，未另计多端口开销。模型速度来自带硬件 im2col 的 Rocket 系统 FireSim 仿真。

TriXium [实板成绩](../../../references/trixium/doc/results.md#on-the-cards)使用 Ternary-Bonsai、batch 1、短上下文、贪心解码。YPCB 使用双 DDR3-1066，系统频率 125 MHz，资源含 CPU 和 DDR 控制器。1.7B 和 8B 分别运行 `bench 64` 和 `bench 32`。[FK33 reset-less 构建](../../../references/trixium/doc/timeline.md)使用 16 通道 HBM2，系统频率 212.5 MHz，两种模型每 token 分别需要 1,998,309 和 7,020,640 周期。

### RedMulE 架构参考

[RedMulE 论文 §5.2.4、Fig. 9、§5.4.1](https://arxiv.org/pdf/2301.03904v2) 的 12×4 浮点引擎含 48 个 CE，22 nm 下引擎占 0.15 mm²，8 核 PULP 集群占 0.64 mm²。仅缩放引擎得到 `0.15 × (55/22)² = 0.9375 mm²`，未计集群共享存储和 CPU。TinyTransformer 整网相对 8 核 INT8 软件加速 3.9×。

## 历史点积实验

三个 128 维点积均不含 SRAM、访存控制和片外接口。Verilator 5.032 用 64 组共同输入检查了 ±1 权重下的结果，全部通过。

- [Q1 `q1_core_dot`](../../v3/rtl/q1_core_dot.sv) 取 `s2_dot_q`，保留两拍复用的 64 路归约、半组寄存和合并，裁掉 FP16 缩放。激活范围为 −127 到 127。
- [TriXium `ChannelPipe`](../../../references/trixium/gateware/core/pipe.py) 用 Migen 0.9.2 和 LiteX 2024.12 导出 `_ternary_lanes` 与 `_adder_tree`，保留分组使能，末端增设 16 位寄存器。输入为已展开的 2-bit 码。
- [VTA `DotProduct`](../../../references/tvm-vta/hardware/chisel/src/main/scala/core/TensorGemm.scala) 将 `blockIn` 从 16 改为 128，保留原生 24 位组合输出。

本轮使用 `synth -flatten -noshare -noabc` 和 [Q1 的 ABC 映射约束](../Makefile)。OpenSTA 3.1.0 使用理想时钟、0.1 ns 不确定度和 0 ns 输入输出延迟，最差角均为 SS 1.08 V、−40 °C。`II` 为连续满载时相邻结果的周期间隔。每拍一组的面积按 `单实例面积 × II` 估算，未计分发和汇合逻辑。`Gdot/s/mm² = 最差 Fmax(MHz) × 1000 / (II × 单实例面积(µm²))`。

同频每拍一组时，两个 Q1 实例比一个 TriXium 实例小约 32%。二者组合面积分别为 17,016.7 和 17,012.5 µm²，差异主要来自时序单元。按各自 Fmax 折算，两者的峰值点积密度相差不到 1%。
