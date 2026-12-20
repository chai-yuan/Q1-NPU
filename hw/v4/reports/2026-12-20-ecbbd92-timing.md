# v4 提频试验：阵列与 VPU 流水边界

2026-12-20 · 基线 `ecbbd92` · `q1_core_top` · ICS55 H7CR · 35 颗真实 SRAM 宏

**P1 已采用 D 方案，正式 RTL 在 125 MHz 约束下三个角均通过综合后 setup STA。** 对比 `ecbbd92`，最差角从 99.183 提高到 129.260 MHz（+30.32%），总面积从 1.7439 降到 1.7207 mm²（−1.33%）。

## 正式 RTL 的接口兼容性

与 `ecbbd92` 对照，24 个模块的端口和参数声明均未变。正式版沿用 [D 版实验补丁](2026-12-20-ecbbd92-timing/lean.patch) 的流水划分：`q1_core_dot` 从归约末拍到结果有效固定为 4 拍。v4 仅在 `q1_core_array` 内例化 PE，加上阵列共享入口的 1 拍，`DOT_LATENCY` 仍为 5 拍。Acc 的预约、读写和中止时序保持不变。

独立 PE 与 `ecbbd92` 对照 14,058 拍，确认结果提前 1 拍返回；按有效位对齐后，4,288 个可比结果逐位一致。比较 Compute 和 VPU 时无需调整时序，逐拍差分通过。AXI64 和 AXI128 均通过 46 项冒烟测试，理想外存下各 39 组 GEMM 的 CSV 与 P0 完全一致。

## 正式版 125 MHz 综合复核

| 工艺角 | 有效频率（MHz） | 8.000 ns 约束下最差 setup 余量 |
|---|---:|---:|
| TT 25°C | 245.753 | +3.931 ns |
| SS −40°C | 129.260 | +0.264 ns |
| SS 125°C | 131.582 | +0.400 ns |

上表来自固定 4 拍 PE 的 `hw/sta/reports/v4-p1-fixed-125mhz-20261220/report.md`。逻辑面积 0.8034 mm²，SRAM 面积 0.9173 mm²。移除独立 PE 的兼容分支前后，整核三个角的频率与余量一致，均为 35,614 个触发器、280,261 个组合单元和 35 颗 SRAM。两次独立映射的单元选型略有差异。最差路径落在 Load 描述符 `u_load_desc[21]`，距 130 MHz 还差约 0.044 ns。

## 实验对照结果

| 整核版本 | 阵列延迟 | TT 25°C | SS −40°C | SS 125°C | DFF | 总面积 mm² |
|---|---:|---:|---:|---:|---:|---:|
| 上次 P0 写回旁路版 | 5 拍 | 198.355 | 98.696 | 103.571 | 34,950 | 1.7423 |
| 基线 `ecbbd92` 复测 | 5 拍 | 199.275 | 99.183 | 103.988 | 34,950 | 1.7439 |
| A：寄存列译码，保留两级点积树 | 6 拍 | 232.568 | 117.381 | 116.737 | 37,682 | 1.7599 |
| B：寄存列译码，合并点积树 | 5 拍 | 232.606 | 117.827 | 117.350 | 35,618 | 1.7552 |
| C：B + 调整 FMA 乘积规格化位置 | 5 拍 | 247.304 | 126.857 | 127.979 | 35,614 | 1.7555 |
| **D：C + 分组负权补偿、缩窄移位量** | **5 拍** | **244.406** | **126.984** | **127.706** | **35,614** | **1.7237** |

频率单位为 MHz。用 [hw/sta](../../sta/README.md) 的 Yosys 0.70 和 OpenSTA 3.1.0，SS 1.08 V 125°C 映射，TT 1.2 V、SS 1.08 V，100 ns 探测周期，时钟不确定度 0.1 ns。取三个角中最低的有效频率。面积是标准单元与宏面积之和，SRAM 固定占 0.9173 mm²。ABC 有限时的单元尺寸优化，比较时以同轮复测为准，约 0.5 MHz 的小幅波动不宜单独解读为优化收益。

**125 MHz 复核。** 将 D 的整核网表按 8.000 ns 重新跑 STA，TT、SS −40°C、SS 125°C 的最差 setup 余量依次为 +3.908、+0.125、+0.170 ns。若目标为 120 MHz，同网表最差余量约 +0.458 ns。以上是综合后内部路径的 setup 结果，采用理想时钟，未计布线、CTS、OCV 和外部 I/O 延迟；不能据此承诺布局布线后的工作频率。

## 对应的关键路径

下表是整核网表按捕获端分组复查的 SS −40°C 所需周期，包含 setup 和时钟不确定度。`—` 表示该级在该版本不存在。

| 终点 | 基线 | B | C | D |
|---|---:|---:|---:|---:|
| 译码后寄存器 `trits_q` | — | 4.159 ns | 4.149 ns | 4.186 ns |
| PE 首级寄存器 `groups` / `sum64` | 10.082 ns | 5.790 ns | 5.790 ns | 5.980 ns |
| 权重预取状态 | 9.149 ns | 4.780 ns | 4.756 ns | 4.729 ns |
| PWL → `product1` | 8.487 ns | 8.487 ns | 7.817 ns | 7.875 ns |
| IMEM → `exp_shift` | 7.892 ns | 7.883 ns | 7.883 ns | 6.845 ns |

1. **拆开权重译码和点积。** 原始路径从 `cfg.fmt` 出发，窗口选通到 `codes[61]` 已用 2.684 ns，三值码广播到 `trits[15]` 时为 5.411 ns，再送到 PE 的 8 路部分和寄存器。A、B 都在 [阵列入口](../rtl/q1_core_array.sv) 按列寄存三值码，按行寄存激活，同时对齐缩放和控制。B 把 [PE](../rtl/q1_core_dot.sv) 的两级整数归约合为一级，回收一拍。相较 A，B 少 2,064 个触发器，保持 `DOT_LATENCY=5` 和 Acc 读写时序。
2. **缩短预约与预取控制。** 原来从 `m[3]` 经过 `m/4 × cols + acc_base + n`、预约冲突检查、`issue`、窗口释放再到预取计数器，仅拆点积树仍会遇到约 109 MHz 的瓶颈。A 起在 [Compute](../rtl/q1_compute_engine.sv) 维护 10 位目的游标和 4 位尾行掩码，只在归约末拍成功发射时推进。N 结束且还有 slice 时回到同一行首，跨 M 组顺延，跨 K 块回到 `acc_base`。冲突检查仍由原预约表负责。
3. **重排乘加流水。** B 的最慢路径已经变成 SS 125°C 的 PWL → `product1`，所需周期 8.522 ns。C 在 [FMA](../rtl/q1_pkg.sv) 的 S1 并行计算未调整的指数和完整 32 位乘积，S2 对阶前再看乘积最高位做移位和指数修正。零乘积的指数保持 −256，保留 sticky 与最终 RTZ 截断。SS 125°C 下两级分别为 7.814 和 6.182 ns。向量算术仍为 4 拍、II=1。
4. **用部分 PE 时序余量换面积。** D 以 `−x = ~x + 1` 将负权路的取负拆为按位取反和每 8 路一次的补偿，补偿值为该组负权的个数（0..8）。8 位有符号项先归约为 9 位、10 位，组内补偿合入 11 位和，最终仍为 14 位。D 的组合单元比 C 少 11,533 个，逻辑面积为 0.8064 mm²。另将 [VPU](../rtl/q1_vpu_alu.sv) `floor_int` 范围判断后的移位量缩为 3 位，指数 127..134 恰对应 0..7。

若要超过 **130 MHz**，周期预算为 7.692 ns。D 的 SS −40°C 下，PWL 读出到乘积寄存器还差约 0.183 ns，`cmd[117]` 到 [Load](../rtl/q1_load_engine.sv) 描述符的路径还差约 0.081 ns。下一步应一起排查 BF16 系数选通和 Load 的行数、边界检查对描述符写使能的影响。只继续切分 PE 无法解决这两条路径。

## 软件与数值

- [GEMM](../../../sw/tests/test_v4_perf.c) AXI128 理想外存下，A 至 D 均为 39/39 达标。A 的 39 例周期合计从 536,802 增至 537,036；Q1 主基准 `M=32, K=512, N=3840, Ntile=128` 从 66,254 增至 66,284 拍。B、C、D 的理想外存和 `ddr4_zu3eg` 两份 CSV 分别与上次 P0 写回旁路版完全一致。DDR 的 39 例数值、计数器均通过，仍有 17 例低于理想吞吐门槛。
- D 的 AXI64 理想外存 39/39 达标，CSV 与上次 P0 完全一致。AXI64、AXI128 的[冒烟](../../../sw/tests/test_v4_smoke.c)和 AXI 错误恢复均通过。AXI128 另用 `TARGET_ASIC` 和 PDK 的 `*_core.v` 功能模型复测，忽略延迟的冒烟结果与 `TARGET_SIM` 相同。
- C、D 分别与 `ecbbd92` 逐拍差分：随机 600 条 GEMM，涵盖五种格式、不同分组、尾行、Decode、非零 Acc 基址及 64 次中止。164,645 拍内的 53,159 个阵列结果及 53,107 次写回均一致。VPU 另有 36,151 个有效结果逐位一致。
- C、D 分别通过 `q1-infer`、`q1_qwen3_q1v4.so`、`Qwen3-zh-base-sft.gguf` 运行两组推理，种子 42。`春天` 生成 8 tokens 为 9,115,384 拍，`春天来了，花儿开了。` 生成 2 tokens 为 3,821,310 拍；生成文本和硬件计数器均与上次 P0 相同，线性层 CPU 回退为零。

## 复测

从仓库根目录复测正式版：

```sh
make -C hw/sta HW=v4 BUILD=build/v4-p1-fixed RUN=v4-p1-fixed-125mhz-20261220 CLK_PERIOD=8.0
make -C sw test-remote-v4
make -C sw test-remote-v4-perf AXI_DATA_WIDTH=128
```

以下命令仅用于复现实验版。补丁相对 `ecbbd92`，仅应用到临时目录。省略 `patch` 行可在另一个新目录复测基线。

```sh
work=$(mktemp -d)
git archive ecbbd92 hw/v4/rtl | tar -x -C "$work"
patch -d "$work" -p1 < hw/v4/reports/2026-12-20-ecbbd92-timing/lean.patch
rtl="$work/hw/v4/rtl"
make -C hw/sta HW=v4 RTL_DIR="$rtl" BUILD="$work/build" \
    REPORT_DIR="$work/report" CLK_PERIOD=8.0 sta summarize
make -C hw/sim/remote_sim HW=v4 RTL_DIR="$rtl" BUILD="$work/sim" build
make -C sw build/tests/test_v4_smoke build/tests/test_v4_perf
sim="$work/sim/Vbnn_sim_top"
python3 sw/tests/run_remote_test.py "$sim" sw/build/tests/test_v4_smoke
python3 sw/tests/run_remote_test.py "$sim" sw/build/tests/test_v4_perf 128
Q1_SIM_ARGS=+ddr_profile=ddr4_zu3eg python3 sw/tests/run_remote_test.py \
    "$sim" sw/build/tests/test_v4_perf 128 --measure-only
```

本机原始数据位于 `hw/sta/reports/`：`v4-ecbbd92-20261220` 为复测基线，`v4-p1-{pipe,fast,balanced,lean}-20261220` 依次对应 A 至 D，`v4-p1-lean-125mhz-20261220` 为 D 的 8 ns 复核。`v4-p1-study-20261220` 保存四份独立补丁、分组 STA 脚本、差分测试台和软件日志。
