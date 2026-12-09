# Q1-NPU v3 硬件架构与性能演进记录 (`hw/v3/BENCHMARKS.md`)

> 架构拓扑图见 [q1_v3_arch.d2](q1_v3_arch.d2)

---

### v3.1-ppa-p1.3a

- **日期**：2026-12-09
- **改动**：Epilogue Scale、Bias、PWL 与 Fuse 算术改用 `uFP24 (1s + 8e + 15m)`；保持原流水延迟和 Aux 读取位置，最终 BF16 仍使用既有 RNE 转换。
- **功能与精度验证**：
  - `make -C hw/sim/simple_test HW=v3 test` 通过，覆盖 Scale+Bias+ReLU、PWL+FUSE_ADD、PWL+FUSE_MUL、BF16/Q8 输出；观测最大绝对误差分别为 `0.10808`、`0.02949`、`0.01522`、`0.09570`（各自测试容差内）。
  - `make -C sw test`、`make -C sw test-remote-v3`、`make -C hw/sim/remote_sim HW=v3 test` 均通过；甜点区 GEMM 保持 `100,407 cyc / 626.6 MACs/cyc`。
  - Qwen3-Nano v3 远程推理通过：21-token Prefill 用 `498,387` 周期；短提示词 Decode 生成 3 token，用 `407,243` 周期。

#### 55nm ASIC 综合后 STA（ICS55 H7CR，真实 SRAM，无布线/CTS）

| 指标 | P1.2 | P1.3a | 变化 |
| :--- | ---: | ---: | ---: |
| SS `1.08V/-40°C` 有效 Fmax | `194.2 MHz` | `194.2 MHz` | 持平 |
| TT `1.2V/25°C` Fmax | `393.8 MHz` | `419.1 MHz` | `+6.4%` |
| 逻辑面积 | `0.9495 mm²` | `0.9369 mm²` | `-0.0126 mm²` (`-1.3%`) |
| SRAM 面积 | `0.7848 mm²` | `0.7848 mm²` | 不变 |
| 总面积 | `1.7343 mm²` | `1.7217 mm²` | `-0.0126 mm²` (`-0.7%`) |
| 标准单元 / DFF | `359,579 / 55,641` | `353,270 / 54,237` | `-6,309 / -1,404` |

最差 SS 关键路径仍由 Aux SRAM 输出驱动 Epilogue 输入级。报告：[`hw/sta/reports/v3-20261209-180358/report.md`](../sta/reports/v3-20261209-180358/report.md)。

---

### v3.1-ppa-p1.2

- **日期**：2026-12-09
- **改动**：删除 `q1_core_array` 的高半激活、整组权重和重复缩放参数锁存；权重 FIFO 延迟到高半拍出队；将 `shadow_row_data_q` 改为逐行使能的顺序移位装填。
- **功能与吞吐验证**：`make -C sw test`、`make -C sw test-remote-v3`、`make -C hw/sim/remote_sim HW=v3 test` 均通过。甜点区 GEMM 为 `100,407 cyc / 626.6 MACs/cyc`，与 P1.1a 相同。

#### 55nm ASIC 综合后 STA（ICS55 H7CR，真实 SRAM，无布线/CTS）

| 指标 | P1.1a | P1.2 | 变化 |
| :--- | ---: | ---: | ---: |
| SS `1.08V/-40°C` 有效 Fmax | `194.2 MHz` | `194.2 MHz` | 持平 |
| 逻辑面积 | `0.9785 mm²` | `0.9495 mm²` | `-0.0290 mm²` (`-3.0%`) |
| SRAM 面积 | `0.7848 mm²` | `0.7848 mm²` | 不变 |
| 总面积 | `1.7633 mm²` | `1.7343 mm²` | `-0.0290 mm²` (`-1.6%`) |
| 标准单元 / DFF | `370,953 / 58,145` | `359,579 / 55,641` | `-11,374 / -2,504` |

报告：[`hw/sta/reports/v3-20261209-174554/report.md`](../sta/reports/v3-20261209-174554/report.md)。

---

### v3.1-ppa-p1.1a

- **日期**：2026-12-09
- **改动**：`q1_compute_engine` 的 Acc 累加器由 16 路改为 8 路 FP32 加法器，低/高半区分两拍复用；保留 `u_res_fifo` 和现有 RAW 冲突控制。
- **功能与吞吐验证**：`make -C sw test`、`make -C sw test-remote-v3`、`make -C hw/sim/remote_sim HW=v3 test` 均通过。甜点区 GEMM 为 `100,407 cyc / 626.6 MACs/cyc`，与基线一致。

#### 55nm ASIC 综合后 STA（ICS55 H7CR，真实 SRAM，无布线/CTS）

| 指标 | v3.0 基线 | P1.1a | 变化 |
| :--- | ---: | ---: | ---: |
| SS `1.08V/-40°C` 有效 Fmax | `194.2 MHz` | `194.2 MHz` | 持平（关键路径仍在 Aux SRAM → Epilogue） |
| TT `1.2V/25°C` Fmax | `393.8 MHz` | `393.8 MHz` | 持平 |
| 逻辑面积 | `1.0108 mm²` | `0.9785 mm²` | `-0.0323 mm²` (`-3.2%`) |
| SRAM 面积 | `0.7848 mm²` | `0.7848 mm²` | 不变 |
| 总面积 | `1.7956 mm²` | `1.7633 mm²` | `-0.0323 mm²` (`-1.8%`) |
| 标准单元 / DFF | `383,907 / 60,586` | `370,953 / 58,145` | `-12,954 / -2,441` |

报告：[`hw/sta/reports/v3-20261209-172942/report.md`](../sta/reports/v3-20261209-172942/report.md)。

---

### v3.0-baseline

- **日期**：2026-12-09
- **基线 Commit**：`81dd711`（含前期行乘法器复用优化，以此作为后续优化迭代基线）
- **核心配置**：`4×4` 十字广播微阵列（16 × `q1_core_dot`, `II=2`, 理论峰值 `1024 MACs/cyc`）、4 路流式 Epilogue（`II=1`）、`INSN_FIFO_DEPTH = 32`、全 `1RW` 双区 SRAM（18 颗宏）

#### 工艺与平台 PPA 分析

| 评估环境 / 工艺 | 评估对象与阶段 | 运行频率 (`Fmax`) | 面积 / 核心资源占用 | 关键细项与功耗 |
| :--- | :--- | :--- | :--- | :--- |
| **55nm ASIC**<br>(`ICS55 H7CR`) | `q1_core_top`<br>综合后 STA（真实 SRAM，无布线/CTS） | **194.2 MHz**（SS `1.08V/-40°C`）<br>393.8 MHz（TT `1.2V/25°C`） | **总面积 `1.7956 mm²`**（目标 `≤ 1.5 mm²`）<br>Logic `1.0108 mm²` (56.3%) + SRAM `0.7848 mm²` (43.7%) | 383,907 Cells · 60,586 DFFs<br>18 颗 `1RW` SRAM 宏 |
| **FPGA**<br>(`xczu3eg-sfvc784-1-i`) | `q1_soc_top`<br>布局布线后（Post-Route OOC） | **165.1 MHz**<br>（`166.7 MHz` 约束下 WNS `-0.056 ns`） | **LUT 47,813 (67.76%)**<br>FF 41,782 (29.61%) | BRAM 41 (18.98%) · DSP 72 (20.00%)<br>估算片上功耗 `1.364 W` |

#### 性能测试

| 测试环境 | 测试基准 | 负载规模 | 实测周期与等效算力 | 硬件计数器剖析 | 折算 / 实测吞吐 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Verilator 仿真**<br>(`remote_sim`, `hw/v3`) | 甜点区纯矩阵乘<br>(`test_sweetspot_gemm_perf`, `Q8_G128`) | `M=32, K=512, N=3840`<br>`62.91M MACs`（单段 30 N-tile） | `100,407 cyc`<br>**`626.6 MACs/cyc`**（61.2% 峰值） | `comp_active`: 61.2% (`61,440`)<br>`load_busy`: 38.8% (`38,994`)<br>`comp_stall`: 33.0% (`33,157`) | 55nm (`194.2 MHz`): **`243.4 GOPS`**<br>FPGA (`165.1 MHz`): **`206.9 GOPS`** |
| **Verilator 仿真**<br>(`remote_sim`, `hw/v3`) | Qwen3-Nano Prefill<br>(`q1_qwen3_q1v3`, 45 tokens) | `L=6 C=256 FF=768 V=6400`<br>`231.67M MACs`（`SW Epi = 0`） | `892,523 cyc`<br>**`259.6 MACs/cyc`**（25.3% 峰值） | `comp_active`: 27.6% (`246,016`)<br>`load_busy`: 56.8% (`506,912`)<br>`comp_stall`: 48.5% (`432,602`) | 55nm: **`9,791 tok/s`** (`100.8 GOPS`)<br>FPGA: **`8,324 tok/s`** (`85.7 GOPS`) |
| **FPGA 板级实测**<br>(`xczu3eg`) | *(待上板补充)* | — | — | — | — |
