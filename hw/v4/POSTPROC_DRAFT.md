# Q1-NPU v4 早期设计草稿：通用微码后处理（VPU）与结果存储设想

> **文档性质**：v4 早期架构草稿本（子专题：后处理微码向量处理器、精度分层、结果 SRAM 排布与片上回环）。  
> **关联参考**：[v3/SPEC.md](../v3/SPEC.md) · [v4/IDEAS.md](IDEAS.md) · [v4/MULTI_QUANT_DRAFT.md](MULTI_QUANT_DRAFT.md) · [v4/DATAFLOW_MEM_DRAFT.md](DATAFLOW_MEM_DRAFT.md) · [v4/ISA_CTRL_DRAFT.md](ISA_CTRL_DRAFT.md)

---

## 1. 核心设计原则

针对 v3 硬连线 4 级 `Epilogue` 面积偏大（约 12 乘 + 12 加 + `6,144` DFF 缓存 + 20 级空转移位链）却仍无法覆盖 `RMSNorm / LayerNorm / RoPE / Softmax` 的痛点，v4 后处理遵循四条原则：

1. **以时间换空间，用极简微码 SIMD 取代硬连线多级流水**：将 `Epilogue` 抽离为独立的 **`uFP24` 微码向量处理器（VPU）**，仅保留 1 套 SIMD 算术单元；原 `Store` 彻底瘦身为**纯高速流式 DMA 写引擎**；
2. **全核内部统一 `uFP24`，对外严格按张量角色分层**：仅在累加与 VPU 内部保留 24-bit 浮点，后处理产物按需直出 `Q8_G128` 或 `BF16`，不在片上和 DDR 冗余存放 `FP32`；
3. **不开新 AXI 读口**：VPU 微指令直接复用现有 128-bit 主指令流装填至极小片上 `IMEM`；
4. **独立双模 `Acc` + 多体 `VSP` + 片上回环**：不强行合并成高扇出统一 Crossbar 池，以规避 55nm `SRAM -> MUX` 时序瓶颈；引入 `VPU -> Act Bank` 片上回环与 4 引擎信号量，消除 Decode 阶段层间激活 DDR 往返。

---

## 2. 数值精度分层与 `uFP24` 统一底座

### 2.1 全内部统一 `uFP24`（`1s + 8e + 15m`，偏置 127）
取消 v3 的内部 `uFP32`，`Compute` 缩放累加、`Acc SRAM` 与 `VPU` 数据通路全部统一为私有 `uFP24`（无 `NaN / Inf` 判别，RTZ + FTZ）：

* **动态范围零退化**：保留完整 8-bit 指数（与 `FP32 / BF16` 一致），不会引入额外溢出或下溢风险。
* **累加精度充裕**：16-bit 有效尾数（`ULP = 2^-15`）相对下游 `BF16`（8-bit 有效位）和 `INT8`（7-bit 幅值）保留 **8 个保护位**，足以覆盖 `K=6144, G=32` 的 192 轮累加及长向量规约（注：`LayerNorm` 方差采用标准两趟中心化 $\sum (x_i - \mu)^2$ 避免大数相消）。
* **显著硬件收益**：
  * `Acc SRAM` 宽度从 `128-bit` 降至 `96-bit`（容量与面积直省 **25%**）；
  * 乘法器从 `24×24` 降至 **`16×16`**（55nm 逻辑面积减半，且在 `xczu3eg` FPGA 上恰好映射至 **1 颗 DSP48E2** `27×18`，DSP 消耗腰斩）；
  * 仿真调试零负担：`{ufp24, 8'h00}` 即为标准 IEEE `FP32`。

### 2.2 后处理结果的存储格式分层
| 张量角色 | 典型算子与张量 | 存放格式 | 说明 |
| :--- | :--- | :---: | :--- |
| **GEMM 跨 K 累加期** | `Acc SRAM` 部分和 | **`uFP24`** | 增量 K 累加不可用 `INT8_g128` 或 `BF16` |
| **下一层 GEMM 输入** | `RMSNorm`、`SwiGLU`、`Attn O`、`Softmax` 概率 | **`Q8_G128`** | 直接量化输出至 `VSP -> Store` 或**片上回环直写 `Act Bank`**，不落地浮点中间张量 |
| **残差主干 / 参数 / KV** | Residual Stream、`gamma / bias / cos,sin`、KV-Cache、`Softmax` 临时值 | **`BF16`** | **底线约束**：残差主干存在跨层通道 Outlier，不可压为 `INT8_g128`，留 `BF16` 兼顾精度与 2× 省容 |

> **关键优化（`RMSNorm -> Q8_G128` 零浮点中间态）**：
> 因整行缩放系数 $\text{inv\_rms} > 0$ 在组内最大值比值中自动约去：
> $$q_i = \text{round}\!\left(\frac{x_i \gamma_i \cdot \text{inv\_rms}}{\max_g |x_j \gamma_j \cdot \text{inv\_rms}| / 127}\right) = \text{round}\!\left(\frac{x_i \gamma_i}{\max_g |x_j \gamma_j| / 127}\right)$$
> 第 1 趟扫描同时累加全行 $\sum x_i^2$ 与每 128 组的 $M_g = \max_g |x_i \gamma_i|$；第 2 趟直接将 $\text{inv\_rms}$ 乘入 16-bit 组缩放因子 $s_g = M_g \cdot \text{inv\_rms} / 127$ 并流式吐出 `Q8_G128`，完全免去浮点结果落盘。

---

## 3. 极简微码向量处理器（Microcode VPU v0.1）

### 3.1 目标负载对齐：Qwen3 + Q1-MAE（ViT）共同覆盖
为避免过度面向 Qwen3 特化，VPU 同步对齐了仓库中的 Pure-ViT Masked Autoencoder（[train/MAE/mae_torch.py](../../train/MAE/mae_torch.py)）：
* **相比 Qwen3 新增的 VPU 需求**：
  1. **全链路 `LayerNorm`（含 `head_dim=64` 的 `q_norm / k_norm`）**：需支持 3 趟行内回绕（均值 $\mu$ → 中心化方差 $\sigma^2$ → 仿射）、同时读取 `x / gamma / beta`、以及短子行（`inner_len = 64`）多头连续规约；
  2. **全线性层 `bias=True`**：要求 AGU 支持 `outer_stride = 0`，实现 1D 参数向量（`bias / gamma / beta / cos,sin`）跨 `M` 行零拷贝广播；
  3. **`GELU(tanh)` 与双向 `Softmax` 逐层交替**：将 `exp2` 从 `PWL_LUT` 独立出来，避免每层反复重载 LUT；
  4. **纯 Prefill 多行批处理（`M = 16 / 64 / 196`）**：需支持 Prefill 2D `Acc` 直接 8 路满载；
* **明确留在软件/CPU 侧的操作**：`patchify / unpatchify`、`random_masking` 与 `ids_restore` 整帧仅执行 1 次且依赖随机索引重排，**绝不引入 VPU 间接寻址**，保持纯规则 2D 步长 AGU。

### 3.2 微架构组成（推荐 8 路基准，支持 4/8 路参数化）
* **单套 8 路 `uFP24` 数据通路（`VPU_LANES = 8` 推荐基准）**：
  * **8 路 FMA / ALU**：覆盖 `VADD / VSUB / VMUL / VFMA / VMAX / VMIN / VABS / VRELU`（支持操作数取反、绝对值与标量广播）；
  * **免表高精度 `exp2`（彻底解放 `PWL_LUT`）**：将 $2^y = 2^{\lfloor y \rfloor} \cdot 2^{\text{frac}(y)}$ 拆为极小组合指令 **`VEXP2_PREP`**（拆分小数 $f \in [0,1)$ 并暂存 8×8b 整数指数偏移）+ 复用 2 条 `VFMA` 算二次多项式（最大误差 `< 2e-4`）+ **`VLDEXP`**（拼回浮点指数）。精确覆盖整个 `[-126, 0]` 动态范围，且 **`PWL_LUT` 全程常驻 `SiLU` 或 `GELU`，整网推理零重载**；
  * **双行并行规约（`dual_row_mode`）**：`VPU` 独占 `Acc` 乒乓另一区的 4 颗 `96b` 宏，同拍读 2 颗宏凑齐 8 路——Decode 1D 模式为同行连续 8 通道；Prefill 2D 模式为相邻 2 行 × 4 通道，在 8 路规约树倒数第二级引出低/高 4 路结果分别更新 `(s0, s2)` / `(s1, s3)`，使 `Acc` 上的 `QK-Norm` 与 `Softmax` 也可 100% 8 路满载；
  * **标量 SFU + 统一 `Q8` 量化**：仅 1 套标量 **`SRECIP` / `SRSQRT`**（128 B 初值 ROM + 1~2 步牛顿迭代复用 FMA）；`Q8` 量化直接复用 `VMUL(x, 127/max_abs)` + 8 路 **`VQUANT_ST`**（饱和舍入至 `[-127, +127]` 打包写 `VSP` 或回环写 `Act`，彻底省去专用 `recip127_lut` 与 `div127`）；
  * **为何优先选 8 路（详见 [DATAFLOW_MEM_DRAFT.md](DATAFLOW_MEM_DRAFT.md) §2）**：砍掉 `Load` 硬件动态量化器净省 `~0.0635 mm²`，覆盖 VPU 4→8 路增量（`~0.040–0.045 mm²`）仍有盈余，且与 `128-bit VSP`（`8 × BF16`）及 64-bit AXI 读入吞吐 1:1 匹配。
* **持久化寄存器堆**：
  * **4 个向量寄存器 `v0..v3`**（`4 × 8 × 24b = 768` DFFs）：刚好容纳 `LayerNorm`（`x, γ, β, tmp`）与半切型 `RoPE`（`x_lo, x_hi, cos, sin`）；
  * **4 个标量寄存器 `s0..s3`**（`4 × 24b = 96` DFFs）：**跨 `OP_VPU_EXEC` 默认持久化**（由微码显式初始化），原生支持超长序列分块 Online Softmax 与超大维度分块规约。
* **3 路 2D 步长 AGU（`AGU0/src0`, `AGU1/src1`, `AGU2/dst`）**：
  * 支持 `base`、`inner_step`、`outer_stride`（支持设为 `0` 广播 1D 参数），配备 2 级零开销硬件循环，内层全速 `II = 1`；
  * **`AGU_REWIND`**：一键回绕至当前行首，在单条 `OP_VPU_EXEC` 内完成 2~3 趟行扫描；
  * **`half_offset`（8-bit 偏移）**：`AGU0 / AGU2` 支持加半头宽偏移（`head_dim / 2`），零洗牌硬件原生跑通 Qwen3 半切型 `RoPE`；
  * **`LayerNorm` 双参数技巧**：在 `VSP` 中按 8 元素交错存放 `[γ0..7, β0..7, ...]`，`AGU1` 连续两拍依次读入 `v1, v2`，免增第 4 路 AGU。

### 3.3 微指令供给与主指令拆分（复用 128-bit 主指令流）
为避免单条 `OP_VPU_EXEC` 在 118-bit 窗口内同时塞入 3 路 2D 步长与多常数导致位域爆表，发往 `VPU FIFO` 的主指令拆为三条（完整编码见 [ISA_CTRL_DRAFT.md](ISA_CTRL_DRAFT.md)）：

1. **`OP_VPU_PROG`（微码装填）**：复用 `[127:32]` 的 **96-bit 负载窗口**，单条主指令携 **`6 条 × 16-bit` 微指令**写入片上 `IMEM`（推荐 **`128 × 16b` = `256 B`**，寄存器/LUTRAM 实现，不占 SRAM 宏）：
   ```text
   [3:0]    opcode = OP_VPU_PROG (4b)
   [9:4]    dep_flags (6b)
   [16:10]  imem_addr (7b, 0..127)
   [19:17]  uop_cnt   (3b, 1..6)
   [31:20]  rsvd      (12b)
   [127:32] uop[0..5] (6 × 16-bit = 96b)
   ```
2. **`OP_VPU_CFG`（步长与常数持久化配置，按需发送）**：配置 3 路 AGU 的 `outer_stride`、`inner_step`、`half_offset`，双 `BF16` 立即数 `imm0`（如 `1/D`、`1/sqrt(d)`）/ `imm1`（如 `eps`），以及模式标志（`dual_row_mode`、`q_group: G128/G32`、`act_bank`）。连续处理同形状 tile 时无需重发。
3. **`OP_VPU_EXEC`（启动执行，仅占 `~85 bit`）**：指定 `pc_start (7b)`、`outer_cnt (8b)`、`inner_cnt (9b)`、3 路 AGU 的 `{target/bank(3b), fmt(2b), base(10b)}`（`45b`）及可选覆盖 `imm0_bf16 (16b)`。

### 3.4 16-bit 微指令集草案（22 条）与核心微核核算
```text
Format R (向量算术/归约): [15:11] uop | [10:8] rd  | [7:5] ra   | [4:2] rb/s | [1:0] flags (bc/neg/abs)
Format M (访存与量化):    [15:11] uop | [10:8] reg | [7:6] agu  | [5:2] opt  | [1:0] flags (half_off/auto_inc)
Format S (标量与 SFU):    [15:11] uop | [10:8] sd  | [7:5] sa   | [4:2] sb   | [1:0] flags (imm_sel)
Format C (硬件循环/控制): [15:11] uop | [10:9] lvl | [8:2] target_pc (7b)    | [1:0] flags
```
* **向量算术 (8)**：`VADD / VSUB / VMUL / VFMA / VMAX / VMIN / VABS / VRELU`
* **非线性与量化 (4)**：`VPWL`、`VEXP2_PREP`、`VLDEXP`、`VQUANT_ST`
* **归约与标量 SFU (5)**：`VRED_SUM`、`VRED_MAX`、`SALU`（标量加/乘/载入立即数）、`SRSQRT`、`SRECIP`
* **访存与控制 (5)**：`VLD`、`VST`、`AGU_CTRL`（`REWIND / NEXT_ROW`）、`LOOP`（`INNER / OUTER`）、`HALT`

> **关键优化（`Softmax -> Q8_G128` 2 趟零中间态）**：
> 因 $p_i = e^{x_i - m}/\sum_j e^{x_j - m}$ 的行最大值严格为 $1/\sum_j e^{x_j - m}$，量化整数满足：
> $$q_i = \text{round}\!\left(\frac{p_i}{\max_j p_j / 127}\right) = \text{round}\!\left(127 \cdot e^{x_i - m}\right)$$
> Pass 1 求行最大值 $m$；Pass 2 边算 $e^{x_i - m}$ 边累加 $\text{sum}$，**同拍乘 `127.0` 流式吐出 `INT8`**，行末写一次 `scale = 1 / (127 * sum)` 即可结束，省去写回 `VSP` 与第 3 趟扫描！

* **`IMEM` 容量实算**：`RMSNorm->Q8` (~16) + `LayerNorm` (~22) + `Softmax->Q8` (~16) + `Half-RoPE` (~14) + `Bias+GELU/SiLU` (~10) + `SwiGLU` (~10) + `ResAdd/PosAdd` (~6) + `BF16->Q8` (~12) ≈ **`106` 条** → **`IMEM = 128 × 16b`（`256 B`）即可一次性常驻 Qwen3 + MAE 全部微核，推理全程零覆写。**

### 3.5 `Store` 引擎瘦身
后处理剥离后，`Store` 不再包含任何算术流水线与参数/量化寄存器缓存，仅负责从指定 `128-bit VSP Bank`（可选旁路直读 `Acc` 调试）1:1 零齿轮箱流式推往 Core `128-bit` 写口（外部 64b/128b AXI 位宽适配与环形写缓冲由 `q1_soc_dma` 承担，见 [DATAFLOW_MEM_DRAFT.md](DATAFLOW_MEM_DRAFT.md) §5），直接根治 v3 甜点区 `33% comp_stall`。

---

## 4. 结果存储排布、片上回环与 4 引擎同步

### 4.1 独立双模 `Acc` + 独立 4-Bank `128-bit VSP`（全 `1RW`）
不强行将 `Acc` 与 `VSP` 合并为统一 8-Bank Crossbar 池，以保持极简 MUX 拓扑、避免 `96b` 与 `128b` 位宽错配并保护 55nm STA 时序：

| 存储体 | 物理规格（全 `1RW`） | 容量与估算面积 | 数据格式与并发机制 |
| :--- | :--- | :---: | :--- |
| **`Acc SRAM`**<br>(Ping / Pong) | `2 区 × 4 宏 × (256 × 96b)` | `24 KiB`<br>(`~0.20 mm²`) | 仅存 **`4 × uFP24`**；`Compute` 独占写口，`Compute` 与 `VPU` 乒乓互斥读（8 路 VPU 同拍读 2 颗宏），读出口严格加 1 级采样寄存器（规避 v3 Top-10 时序路径）。 |
| **`VSP SRAM`**<br>(4 独立 Bank) | `4 宏 × (512 × 128b)`<br>*(紧凑现成宏 `256 × 128b`)* | `32 KiB` (`~0.20 mm²`)<br>*(`16 KiB` 实测 `0.1329 mm²`)* | 仅存 **`BF16` (`8×16b`) / `Q8` (`16×8b`)**，与 **8 路 VPU、`128-bit Act` 及 `128-bit Core DMA` 全部 1:1 零齿轮箱对齐**；4 颗独立宏支持 **`Load` 写 + `VPU` 读 `src1` + `VPU` 写 `dst` + `Store` 读** 四路并发，零 `1RW` 冲突，读出口严格加 1 级 Capture Flop。 |

* **总 SRAM 开销对比**：`Acc (24 KiB) + VSP (16~32 KiB) = 40~56 KiB (~0.33~0.40 mm²)`，**小于 v3 的 `Acc + Aux`（`64 KiB, ~0.44 mm²`）**；单颗 `512×128b` Bank (`8 KiB`) 完整容纳 `32×128 BF16` Prefill 分块或整行 Decode 残差/参数，紧凑版 `256×128b` (`4 KiB`) 则直接复用 PDK 现成宏。
* **`Acc` 双模寻址视图**（仅需极小地址线 MUX）：
  * **Prefill 2D 视图 (`M > 1`)**：`macro = m[1:0]`，`Compute` 偶读奇写 4 行并行（`32 行 × 128 列`）；
  * **Decode 1D 长行视图 (`M = 1`)**：`macro = group_idx[1:0]`，跨 4 宏线性条带化，单区可完整存放 **`N = 4,096`**（如完整 `D = 2048`，或同时存下 `Gate(2048) + Up(2048)` 供片上 `SwiGLU`）。

### 4.2 片上回环（`VPU -> Act Bank`）与 4 引擎信号量升级
* **片上回环硬件代价**：在 `Act SRAM` 的写口前增加 **2:1 MUX（`Load` / `VPU` 二选一）**，并在 `VPU` 出口配 1 个 64-bit 拼宽寄存器（8 路 `Q8` 每 2 拍拼齐 `128-bit` 写入 `Act Data`，同步写 `Act Scale 128×65b`）。Decode 阶段 `VPU` 算完 `RMSNorm / SwiGLU`（以及首层 `BF16 -> Q8` 输入量化）后，可直接将 `Q8_G128 / Q8_G32` 写入空闲 `Act Bank`（Ping/Pong 交替），实现层间激活**零 DDR 往返**；Prefill 超出片上容量时自动改写 `VSP -> Store -> DDR`。
* **4 引擎全连接信号量**：引擎从 v3 的 3 个扩展为 4 个（`Load / Compute / VPU / Store`）：
  * 硬件仅需 **$4 \times 3 = 12$ 个 8-bit 计数器（共 96 FFs）**；
  * 主指令头同步字段从 4-bit 扩展为 **`6-bit dep_flags`**（`pop_mask[2:0] + push_mask[2:0]`，分别对应其余 3 个引擎）。
* **无死锁保证**：物理通路上虽引入 `Compute -> Acc -> VPU -> Act -> Compute` 回环，但数据面通过 **Ping/Pong 双区交替**（如读 `Act0` → 写 `Acc0` → 回环写 `Act1`）保证按时间展开为严格 DAG；指令前端配合队列余量感知取指（[IDEAS.md](IDEAS.md) P2.3）及离线依赖检查器，完全沿用 v3 的无状态验证体系。

---

## 5. 后续待通过多版本综合/仿真验证的取舍项

以下变体均不改变整体架构骨架，后续通过参数化 RTL 综合与软件模型实测做最终取舍：

- [ ] **P1：`VPU` 并行度（`VPU_LANES = 8` 主推 vs `4` 紧凑对照）**
  - 在砍掉 `Load` 硬件量化器后，**`8` 路**与 `128-bit VSP` 为推荐基准（面积仍低于原方案，吞吐翻倍且 1:1 匹配输入量化）；保留 `4` 路（配 `64-bit VSP`）作为超小面积对照。
- [ ] **P2：`VSP` 单体深度（`512 × 128b` 32 KiB vs `256 × 128b` 16 KiB 现成宏）**
  - 对比 `32 KiB`（单 Bank 装满 `32×128 BF16`）与 `16 KiB`（现成宏实测 `0.1329 mm²`，省 `~0.07 mm²`，Prefill `BF16` 需两 Bank 拼块或缩小 M-tile）的实测带宽与面积收益。
- [ ] **P3：`VPU IMEM` 容量（`128 × 16b` 主推 vs `256 × 16b` 预留）**
  - 按 §3.4 实算 Qwen3 + MAE 全套微核约 `106` 条，`128 × 16b (256 B)` 已足够全常驻；待实际写出完整汇编微核后确认是否需留到 `256 × 16b`。
- [ ] **P4：`PWL_LUT` 规格与装填方式**
  - `exp2` 已通过 `VEXP2_PREP + 2×VFMA + VLDEXP` 脱离 `PWL_LUT`，表仅需服务 `SiLU / GELU / Sigmoid / Tanh`；评估能否压缩至 32~34 项（如对称区间）及通过 `OP_LOAD` 还是主指令流装填更简洁。
- [ ] **P5：`uFP24` 全链路精度消融**
  - 在 Qwen3（多量化权重 + 完整 `RMSNorm / RoPE / SwiGLU / Softmax`）与 Q1-MAE（`LayerNorm / QK-Norm / GELU / Bidirectional Softmax`）上对比全 `uFP24` 与 `FP32` 参考实现的 PPL / PSNR 误差，并量化 FPGA DSP48E2 与 55nm 面积收益。
