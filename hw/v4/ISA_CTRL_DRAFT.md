# Q1-NPU v4 早期设计草稿：128-bit 指令集总览与前端/DMA 待讨论议题

> **文档性质**：v4 早期架构草稿本（子专题：128-bit 主指令集预计列表、4 引擎同步架构，以及下一阶段重点讨论的总线/DMA/前端与真实访存延迟应对）。  
> **关联参考**：[v3/SPEC.md](../v3/SPEC.md) · [v4/IDEAS.md](IDEAS.md) · [v4/MULTI_QUANT_DRAFT.md](MULTI_QUANT_DRAFT.md) · [v4/POSTPROC_DRAFT.md](POSTPROC_DRAFT.md) · [v4/DATAFLOW_MEM_DRAFT.md](DATAFLOW_MEM_DRAFT.md)

---

## 1. 统一指令头与 4 引擎全连接信号量

沿用 v3 固定 **128-bit（16 字节，小端存放，16-Byte 对齐）** 宏指令格式。随着 `VPU` 从 `Store` 独立为第 4 个执行引擎（`Load / Compute / VPU / Store`），统一指令头从 v3 的 `8-bit` 扩展为 **`10-bit`**：

```text
   9     8     7     6     5     4     3                 0
+-----+-----+-----+-----+-----+-----+---------------------+
|  push_mask [2:0] |  pop_mask [2:0] |    opcode [3:0]    |
+-----+-----+-----+-----+-----+-----+---------------------+
```

* **4 引擎全连接信号量**：硬件配置 **$4 \times 3 = 12$ 个 8-bit 无符号计数器**（仅 `96` DFFs）。
* **`pop_mask[2:0]` / `push_mask[2:0]`**：对每个引擎而言，3 个比特按固定拓扑顺序对应其余 3 个引擎（启动时原子消费所有置位 `pop`，退休时发布所有置位 `push`，沿用 v3 的无溢出与 Abort 抑制契约）：
  * **`Load` 队列**：`bit 0 = Compute`、`bit 1 = VPU`、`bit 2 = Store`
  * **`Compute` 队列**：`bit 0 = Load`、`bit 1 = VPU`、`bit 2 = Store`
  * **`VPU` 队列**：`bit 0 = Load`、`bit 1 = Compute`、`bit 2 = Store`
  * **`Store` 队列**：`bit 0 = Load`、`bit 1 = Compute`、`bit 2 = VPU`

---

## 2. v4 128-bit 主指令集预计列表（共 9 条，4-bit `opcode`）

| 预计 `opcode` | 助记符 | 目标队列 | 核心职责与相对 v3 的演进 | 主要负载内容（`[127:10]` 剩余 `118-bit`） |
| :---: | :--- | :---: | :--- | :--- |
| **`4'h1`** | **`OP_LOAD`** | `Load FIFO` | **纯外部搬运**（砍掉硬件 `BF16` 动态量化器）；支持 `Wgt` / `Act` / `VSP[0..3]` / `PWL_LUT` | 目标存储体/Bank、`src_fmt`（`Wgt` 含多格式/重排、`Act` 仅 `144B` 超块与 `INT8`、`VSP` 直通）、2D 尺寸、`16B` 对齐 `dram_addr` 与 `dram_stride` |
| **`4'h2`** | **`OP_GEMM`** | `Comp FIFO` | **多量化分块矩阵乘累加**（支持 `Q1_0 / TQ1_0 / W2 / Q4_0 / FP4 / W8` 及 `Q8_G128 / Q8_G32` 激活） | `act / wgt / acc` Bank、`wgt_fmt`、`act_g32_en`、`acc_mode`（Prefill 2D / Decode 1D）、**`acc_base_offset`**（支持 Decode 同区存 `Gate + Up`）、`M / N / K_groups`、Act 槽位步长 |
| **`4'h3`** | **`OP_SET_CODEBOOK`** | `Comp FIFO` | **配置三值基-3/基-2 码本**（免 DDR 访问，顺序入队零冒险） | `num_passes (1/2/3)`、`radix_mode (×2/×3)`、`w_scale_is_bf16`、`scale_exp_bias`、**`[127:32]` 96-bit 码本立即数** |
| **`4'h4`** | **`OP_VPU_PROG`** | `VPU FIFO` | **装填 VPU 微指令至片上 `IMEM` (`128×16b`)**（免 DDR 访问） | `imem_addr (7b)`、`uop_cnt (1..6)`、**`[127:32]` `6 × 16-bit` 微指令立即数** |
| **`4'h5`** | **`OP_VPU_CFG`** | `VPU FIFO` | **持久化配置 VPU 步长与标量常数**（同形状 tile 免重发） | 3 路 AGU 的 `outer_stride / inner_step / half_offset`、双 `BF16` 立即数 `imm0 / imm1`、`dual_row_mode`、`q_group (G128/G32)`、`act_bank` |
| **`4'h6`** | **`OP_VPU_EXEC`** | `VPU FIFO` | **触发 VPU 微核执行**（覆盖 `RMSNorm / LayerNorm / RoPE / Softmax / SwiGLU / GELU / Bias / BF16->Q8`） | `pc_start (7b)`、`outer_cnt (8b)`、`inner_cnt (9b)`、3 路 AGU 的 `{target/bank, fmt, base}`（`45b`）、可选覆盖 `imm0_bf16 (16b)` |
| **`4'h7`** | **`OP_STORE`** | `Store FIFO` | **纯流式 2D 写回**（剥离全部后处理算术与参数缓存，支持行连续合并与异步 `B` 计数） | 源 `VSP Bank`（可选直读 `Acc` 调试）、起始偏移、2D 尺寸（`rows_m`, `bytes_per_row`）、`16B` 对齐 `dram_addr` 与 `dram_stride` |
| **`4'h8`** | **`OP_SYNC`** | `target_q` 指定 | **空操作信号量同步屏障**（仅执行 `pop_mask` 等待与 `push_mask` 释放） | `target_q (2b: Load/Comp/VPU/Store)`，其余保留写 `0` |
| **`4'hF`** | **`OP_FINISH`** | 待定（`Store` 或顶层全空栅栏） | **提交结束栅栏**（支持纯片上/回环任务，需确保 4 引擎及全部在途外部写完成才置 `DONE`） | 同步等待标志与保留位 |

> **注**：`PWL_LUT` 装填方式待确认（沿用 `OP_LOAD(PWL_LUT)` 从 DDR 读，还是新增 `OP_VPU_PWL` 复用指令流 96-bit 负载装填）；`4'h0` 及 `4'h9..4'hE` 均为保留编码空间。

---

## 3. 下一阶段重点待讨论议题（面向真实访存延迟与系统闭环）

在 v4 中，无论是 **FPGA 实机（Zynq `xczu3eg` DDR4 控制器）** 还是 **Verilator 仿真环境**，都将引入**更真实的访存延迟与带宽抖动模型**（而非理想零/低延迟 BFM）。以下议题将在后续设计阶段重点推演并补齐草稿：

### 3.1 总线位宽、DMA 流水与高访存延迟应对（初版极简方案已落稿，待后续拟真验证）
> **初版设计详见**：[DATAFLOW_MEM_DRAFT.md §5](DATAFLOW_MEM_DRAFT.md#5-core-128-bitq1_soc_dma-边界与面向真实-ddr-延迟的访存改造)。
* **已收敛基线（硬件极简优先，面积考核聚焦 `q1_core_top`）**：
  * `Load` 引擎采用 `Cmd-Gen / Data-Recv` 解耦（`8 × ~44b` 轻量 Meta FIFO）+ 连续块/行合并 + 跨 `OP_LOAD` 预发；
  * `q1_soc_dma` 读通道采用**单 `ARID=0` 保序 8-Outstanding** + `Fetch` 高优仲裁 + `Load` 在途 `<= 2 KiB` 字节限流（免乱序 CAM 与多 ID 交织）；
  * `Store` + `q1_soc_dma` 写通道采用连续行合并 + **水位触发参数化环形写 FIFO**（默认 `512 B` / FPGA 可配 `1 KiB`）+ 多 Outstanding `AW/W` + 异步 `B` 计数，并维持**单条 `OP_STORE` 全部 `BVALID` 返回后统一退休**的极简写可见性契约；
  * `Fetch` 采用 `min_free` 信用制双缓冲预取（`<= 2` 笔在途，恒无 `R` 通道反压死锁）。
* **后续待验证项**：结合 [hw/sim/sim_top/bnn_sim_data_memory.sv](../sim/sim_top/bnn_sim_data_memory.sv) 的 `+ddr_profile=ddr4_zu3eg` 拟真模型逐轮验证上述极简方案在 Qwen3 / Q1-MAE 下的真实带宽与停顿分布，再决定是否需要任何进阶特性（如双 `ARID` 或 `Store -> VPU` 提前释放）。

### 3.2 前端指令子系统（`Fetch` + 4 条指令队列）
* **4 条指令 FIFO 的位宽按引擎裁剪与深度规划**（继承 [IDEAS.md](IDEAS.md) P1.5）：
  * 避免 4 条 `32×128b` 原始队列吞掉 `~11,500` DFFs；重点解决 `OP_SET_CODEBOOK` / `OP_VPU_PROG` 的 96-bit 宽立即数如何不撑宽普通 `Comp / VPU` 队列（例如：译码阶段直写配置或共享侧带/浅宽队列）。
* **队列余量感知防死锁取指**（继承 [IDEAS.md](IDEAS.md) P2.3）：
  * 实时汇总 4 条队列最小空位数 `min_free`，彻底取消单段指令数上限与段间 `OP_FINISH` 全排空，并核对多 Outstanding `Fetch` 与 `min_free` 信用（Credit）扣减的精确时机。

### 3.3 Attention 端到端闭环与其余系统细节
* **$P \times V$ 转置与 KV-Cache 排布**：细化 $V$ 矩阵在写 KV-Cache（或加载进 `Wgt`）时如何按 `G=32` 沿 `seq_len` 转置打包，打通 Qwen3 增量 Attention 与 MAE 双向 Attention 端到端数据流。
* **`Compute` 内部 `u_res_fifo` 瘦身**：评估在发射前端加 In-flight 地址检查 + 前端 Stall 替代出口宽 FIFO（[IDEAS.md](IDEAS.md) P1.1b）。
* **MMIO / 调试 / 异常保护**：补齐 4 引擎各自 `busy` 与细分 `stall`（等信号量 / 等 DMA / 等前端）性能计数器，以及 VPU 微码看门狗（防死循环）与 Abort 全核排空契约。

### 3.4 双平台物理实现抽象层（`hw/v4/rtl/plat/` 设想）
针对 `xczu3eg` FPGA（LUT 紧、FF 与 DSP48E2 极富裕，另有 LUTRAM / SRL32 硬核）与 55nm ASIC（DFF 与大 MUX 面积敏感、需严控 SRAM 宏与组合深度）的资源不对称，v4 计划引入轻量**平台抽象层**，在**不改变架构几何、ISA 与推理包行为**的前提下隔离底层物理映射（业务 RTL 禁止出现 `` `ifdef TARGET_FPGA ``）：
* **铁律（周期级等价）**：平台层只封装物理实现策略与工艺原语，不引入架构配置分叉；核心原语在 `SIM / FPGA / ASIC` 上保持比特级与周期级一致（仅在纯 `valid/ready` 握手边界才考虑可选寄存切片），避免仿真与上板/流片验证分叉。
* **极简两层形态**：
  1. **`q1_plat_pkg.sv` + `q1_plat_attrs.svh`**：集中收口 `TARGET_ASIC / TARGET_FPGA / TARGET_SIM` 互斥校验与只读标志，并提供少量纯综合属性宏（`Q1_USE_DSP`、`Q1_RAM_DIST`、`Q1_RAM_BLOCK`、`Q1_SRL_SHIFT`、`Q1_MAX_FANOUT(n)`），不写复杂代码宏；
  2. **高收益原语模块（按需抽取，先简后繁）**：
     * `q1_prim_sram_1rw`（继承 v3 wrapper，适配 v4 新宏几何）；
     * `q1_prim_fifo`（FPGA `DEPTH >= 16` 走 LUTRAM / XPM 砍掉巨型 LUT MUX，ASIC 走紧凑 DFF）；
     * `q1_prim_small_ram`（VPU `128×16b IMEM`、`PWL_LUT` 等：FPGA 走分布式 LUTRAM，ASIC 走紧凑寄存器组）；
     * `q1_prim_mul_u16` / `q1_prim_delay_line`（FPGA 严守无复位模板稳吃 DSP48E2 与 SRL32E，ASIC 走面积优先综合）。
* **统一复位约定**：数据通路寄存器默认不带复位（仅复位 `valid` / 控制状态机），同时利于 FPGA 打包进 DSP/SRL/BRAM 与 ASIC 压缩复位树面积。
* **落地节奏**：v4 首版 RTL 先落 `plat` 包/属性头与存储/FIFO 原语，其余算术与延迟原语结合首轮 `hw/fpga` 与 `hw/sta` 实测报告按热点精准替换。
