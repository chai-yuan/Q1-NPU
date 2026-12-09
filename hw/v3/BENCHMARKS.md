# Q1-NPU v3 硬件架构与性能演进记录 (`hw/v3/BENCHMARKS.md`)

> 架构拓扑图见 [q1_v3_arch.d2](q1_v3_arch.d2)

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

#### 备注
- **面积超标主因（55nm 逻辑 `1.0108 mm²`）**：`u_compute_engine`（30,236 DFFs / 49.9%，其中 `act_row+shadow_row` 8,464、`u_res_fifo` 4,211）、`u_store_engine`（14,839 DFFs / 24.5%，其中 `u_epilogue_pipe` 8,382、三组 2048b 缓存 6,144）、三条 `32×128b` 指令 FIFO（8,656 DFFs / 14.3% + 大量 `MUX2`）。
- **甜点区算力瓶颈**：`load_busy` 仅 `38.8%` 但 `comp_stall` 达 `33.0%`，主要受 `Store` 写回（32 拍子突发预缓存与写响应等待）及首尾段排空影响。
