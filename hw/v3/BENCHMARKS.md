# Q1-NPU v3 硬件架构与性能演进记录 (`hw/v3/BENCHMARKS.md`)

> 架构规格见 [SPEC.md](SPEC.md) · 架构拓扑图见 [q1_v3_arch.d2](q1_v3_arch.d2) · v3 未实施的后续想法已归档至 [v4/IDEAS.md](../v4/IDEAS.md)

---

## v3.1（架构冻结基线）

- **日期**：2026-12-09
- **代表 Commit**：`e6a93a7`（合并自 `cb93a03` PPA 瘦身与 `e6a93a7` FPGA XPM SRAM 显式实例化）
- **核心改动汇总**（相对 `v3.0-baseline`）：
  1. **累加器复用**：`q1_compute_engine` 的 Acc 累加器由 16 路改为 8 路 FP32 加法器，低/高半区分两拍复用；
  2. **阵列与缓存精简**：删除 `q1_core_array` 高半激活、整组权重与重复缩放锁存，权重 FIFO 延迟到高半拍出队，`shadow_row_data_q` 改为逐行使能顺序移位装填；
  3. **Epilogue 位宽收窄**：Scale、Bias、PWL 与 Fuse 算术改用 `uFP24 (1s + 8e + 15m)`，保留原有流水延迟与最终 BF16 RNE 转换；
  4. **FPGA SRAM 显式例化**：`q1_sram_1rw_wrapper` 在 FPGA 目标下显式实例化 XPM SPRAM 并强制目标宏互斥。

### PPA 汇总对比（`v3.0` 基线 → `v3.1`）

| 评估平台 / 阶段 | 指标 | `v3.0` 基线 (`81dd711`) | `v3.1` 冻结基线 (`e6a93a7`) | 变化 |
| :--- | :--- | ---: | ---: | ---: |
| **55nm ASIC** (`ICS55 H7CR`)<br>`q1_core_top` 综合后 STA（真实 SRAM，无布线/CTS） | SS `1.08V/-40°C` 有效 Fmax | `194.2 MHz` | **`194.2 MHz`** | 持平（关键路径在 Aux SRAM → Epilogue） |
| | TT `1.2V/25°C` Fmax | `393.8 MHz` | **`419.1 MHz`** | `+6.4%` |
| | 逻辑面积 | `1.0108 mm²` | **`0.9369 mm²`** | `-0.0739 mm²` (`-7.3%`) |
| | SRAM 面积（18 颗 `1RW` 宏） | `0.7848 mm²` | **`0.7848 mm²`** | 不变 |
| | 总面积 | `1.7956 mm²` | **`1.7217 mm²`** | `-0.0739 mm²` (`-4.1%`) |
| | 标准单元 / DFF | `383,907 / 60,586` | **`353,270 / 54,237`** | `-30,637 / -6,349` |
| **FPGA** (`xczu3eg-sfvc784-1-i`)<br>`q1_soc_top` Post-Route OOC | 有效 Fmax | `165.1 MHz` *(WNS `-0.056 ns` @ `166.7 MHz`)* | **`198.4 MHz`** *(WNS `-0.041 ns` @ `200 MHz`)* | **`+20.2%`** |
| | CLB LUTs | `47,813` (`67.76%`) | **`46,743`** (`66.25%`) | `-1,070` (`-2.2%`) |
| | CLB Registers (FF) | `41,782` (`29.61%`) | **`35,551`** (`25.19%`) | `-6,231` (`-14.9%`) |
| | BRAM / DSP | `41` (`18.98%`) / `72` (`20.00%`) | **`41`** (`40×36K + 2×18K`) / **`72`** | 持平 |
| | 估算片上功耗 | `1.364 W` | **`1.192 W`** *(Dynamic `0.967 W`)* | `-12.6%` |

> 详细报告：55nm STA [`hw/sta/reports/v3-20261209-180358/report.md`](../sta/reports/v3-20261209-180358/report.md) · FPGA 流程已升级为完整板级 SoC 构建 [`hw/fpga/fz3b/`](../fpga/fz3b/README.md)（上表保留 `v3.1` 历史 OOC 基线）

### 功能验证与性能测试

- **功能与精度回归**：`make -C hw/sim/simple_test HW=v3 test`、`make -C sw test`、`make -C sw test-remote-v3`、`make -C hw/sim/remote_sim HW=v3 test` 均通过；Epilogue `uFP24` 下 Scale+Bias+ReLU、PWL+FUSE_ADD、PWL+FUSE_MUL、BF16/Q8 输出最大绝对误差分别为 `0.10808`、`0.02949`、`0.01522`、`0.09570`（均在容差内）。

| 测试环境 | 测试基准 | 负载规模 | 实测周期与等效算力 | 硬件计数器剖析 | 折算 / 实测吞吐 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Verilator 仿真**<br>(`remote_sim`, `hw/v3`) | 甜点区纯矩阵乘<br>(`test_sweetspot_gemm_perf`, `Q8_G128`) | `M=32, K=512, N=3840`<br>`62.91M MACs`（单段 30 N-tile） | `100,407 cyc`<br>**`626.6 MACs/cyc`**（61.2% 峰值） | `comp_active`: 61.2% (`61,440`)<br>`load_busy`: 38.8% (`38,994`)<br>`comp_stall`: 33.0% (`33,157`) | 55nm (`194.2 MHz`): **`243.4 GOPS`**<br>FPGA (`198.4 MHz`): **`248.6 GOPS`** |
| **Verilator 仿真**<br>(`remote_sim`, `hw/v3`) | Qwen3-Nano Prefill<br>(`q1_qwen3_q1v3`, 45 tokens) | `L=6 C=256 FF=768 V=6400`<br>`231.67M MACs`（`SW Epi = 0`） | `892,523 cyc`<br>**`259.6 MACs/cyc`**（25.3% 峰值） | `comp_active`: 27.6% (`246,016`)<br>`load_busy`: 56.8% (`506,912`)<br>`comp_stall`: 48.5% (`432,602`) | 55nm (`194.2 MHz`): **`9,791 tok/s`** (`100.8 GOPS`)<br>FPGA (`198.4 MHz`): **`10,003 tok/s`** (`103.0 GOPS`) |
| **Verilator 仿真**<br>(`remote_sim`, `hw/v3`) | Qwen3-Nano 远程回归<br>(`test-remote-v3`) | 21-token Prefill + 3-token Decode | Prefill `498,387 cyc`<br>Decode `407,243 cyc` | — | 端到端文本生成校验通过 |
| **FPGA 板级实测** | *(待上板补充)* | — | — | — | — |

---

## v3.0-baseline（历史基线）

- **日期**：2026-12-09 · **Commit**：`81dd711`
- **核心配置**：`4×4` 十字广播微阵列（16 × `q1_core_dot`, `II=2`, 理论峰值 `1024 MACs/cyc`）、4 路流式 `uFP32` Epilogue（`II=1`）、`INSN_FIFO_DEPTH = 32`、全 `1RW` 双区 SRAM（18 颗宏）。
- **PPA 摘要**：55nm ASIC 总面积 `1.7956 mm²`（Logic `1.0108 mm²` + SRAM `0.7848 mm²`，`383,907` Cells / `60,586` DFFs，SS `194.2 MHz` / TT `393.8 MHz`）；FPGA `xczu3eg` Post-Route OOC `165.1 MHz`（`47,813` LUT / `41,782` FF / `41` BRAM / `72` DSP / `1.364 W`）。
