# Q1-NPU v4 早期设计草稿：通用微码后处理（VPU）与结果存储设想

> **文档性质**：v4 早期架构草稿本（子专题：后处理微码向量处理器、精度分层、结果 SRAM 排布与片上回环）。  
> **关联参考**：[v3/SPEC.md](../v3/SPEC.md) · [v4/IDEAS.md](IDEAS.md) · [v4/MULTI_QUANT_DRAFT.md](MULTI_QUANT_DRAFT.md)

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

## 3. 极简微码向量处理器（Microcode VPU）

### 3.1 微架构组成（默认 4 路基准，支持参数化）
* **数据通路（`VPU_LANES = 4` 默认）**：仅配置 **1 套** 4 路 `uFP24` 融合乘加（FMA）+ 4 路 `MAX/ABS` + 可编程 `PWL_LUT`（沿用 v3 机制通吃 `SiLU / GELU / exp2 / Sigmoid / Tanh`）+ **1 个标量 SFU**（`rsqrt / recip`，用于 `RMSNorm / LayerNorm / Softmax`）+ 流式 `BF16 / Q8_G128` 打包解包器（带组内 `absmax` 影子跟踪寄存器）。
* **寄存器与地址发生器**：极小统一寄存器堆（4 个向量寄存器 `v0..v3` + 4 个标量寄存器 `s0..s3`）、2 级零开销硬件循环计数器、3 路步长自增 AGU（`src0 / src1 / dst`），保证内层向量循环全速 `II = 1`。
* **控制极简**：无分支预测、无 Cache、无通用编译器；软件侧用轻量 Python 汇编器生成 10~20 个定型微核即可覆盖全部 LLM / ViT 后处理。

### 3.2 微指令供给：复用 128-bit 主指令流（零新增访存通道）
与 [MULTI_QUANT_DRAFT.md](MULTI_QUANT_DRAFT.md) 中的 `OP_SET_CODEBOOK` 对称，新增两条发往 `VPU FIFO` 的 128-bit 主指令：

1. **`OP_VPU_PROG`（微码装填）**：复用 `[127:32]` 的 **96-bit 负载窗口**，单条主指令携 **`6 条 × 16-bit` 微指令**写入极小片上 `IMEM`（`64~128 × 16b` = 128~256 B，寄存器/LUTRAM 实现，不占 SRAM 宏）：
   ```text
   [3:0]    opcode = OP_VPU_PROG (4b)
   [9:4]    dep_flags (6b)
   [16:10]  imem_addr (7b, 0..127)
   [19:17]  uop_cnt   (3b, 1..6)
   [31:20]  rsvd      (12b)
   [127:32] uop[0..5] (6 × 16-bit = 96b)
   ```
   * 推理包启动时发 10~15 条 `OP_VPU_PROG` 即可一次性常驻全部常用微核；因走 `VPU FIFO` 顺序执行，中途覆写 `IMEM` 天然无冒险。
2. **`OP_VPU_EXEC`（微核执行）**：利用剩余 `118-bit` 指定 `pc_start`、1D/2D 循环长度、`src0 / src1 / dst` 的 Bank/基址/步长/数据格式（`uFP24 / BF16 / Q8`），以及 1 个 16-bit `BF16` 标量立即数（如 `1/D`、`eps`、`1/sqrt(head_dim)`）。

### 3.3 16-bit 微指令编码草图与算子覆盖
```text
[15:11] uop   (5b -> ≤32 种微操作)
[10:8]  rd    (3b -> v0..v3 / s0..s3)
[7:5]   ra    (3b -> v0..v3 / s0..s3)
[4:2]   rb    (3b -> v0..v3 / s0..s3，或在访存指令中编码 AGU 与解包格式)
[1:0]   flags (2b -> 取反 / 绝对值 / 累加 / 循环尾标)
```
核心微操作集合（约 16~20 条）：
* 向量算术：`VADD / VSUB / VMUL / VFMA / VMAX / VABS`（支持向量-标量广播变体）
* 访存与格式：`VLD0 / VLD1 / VST`（硬件自动完成 `BF16 <-> uFP24` 与 `Q8` 打包）
* 归约与配对：`VRED_SUM / VRED_MAX`（横归约至标量寄存器）、`VPAIR_ROT`（相邻偶奇对交换变号，通吃交错型与半切型 `RoPE`）
* 非线性与控制：`VPWL`（向量分段线性）、`SRSQRT / SRECIP`（标量开方倒数/倒数）、`LOOP / HALT`。

### 3.4 `Store` 引擎瘦身
后处理剥离后，`Store` 不再包含任何算术流水线与参数/量化寄存器缓存，仅负责从指定 `VSP Bank`（可选旁路直读 `Acc` 调试）按行连续流式发突发写回 DDR 并异步计数 `B` 响应，直接根治 v3 甜点区 `33% comp_stall`。

---

## 4. 结果存储排布、片上回环与 4 引擎同步

### 4.1 独立双模 `Acc` + 独立 4-Bank `VSP`（全 `1RW`）
不强行将 `Acc` 与 `VSP` 合并为统一 8-Bank Crossbar 池，以保持极简 MUX 拓扑、避免 `96b` 与 `64b` 位宽错配并保护 55nm STA 时序：

| 存储体 | 物理规格（全 `1RW`） | 容量与估算面积 | 数据格式与并发机制 |
| :--- | :--- | :---: | :--- |
| **`Acc SRAM`**<br>(Ping / Pong) | `2 区 × 4 宏 × (256 × 96b)` | `24 KiB`<br>(`~0.18 mm²`) | 仅存 **`4 × uFP24`**；`Compute` 独占写口，`Compute` 与 `VPU` 乒乓互斥读，读出口严格加 1 级采样寄存器（规避 v3 Top-10 时序路径）。 |
| **`VSP SRAM`**<br>(4 独立 Bank) | `4 宏 × (1024 × 64b)`<br>*(紧凑版 `512 × 64b`)* | `32 KiB` (`~0.18 mm²`)<br>*(`16 KiB` 约 `~0.12 mm²`)* | 仅存 **`BF16` (`4×16b`) / `Q8` (`8×8b`)**，与 64-bit AXI 总线 **1:1 零齿轮箱**；4 颗独立宏支持 **`Load` 写 + `VPU` 读 `src1` + `VPU` 写 `dst` + `Store` 读** 四路并发，零 `1RW` 冲突。 |

* **总 SRAM 开销对比**：`Acc (24 KiB) + VSP (32 KiB) = 56 KiB (~0.36 mm²)`，**小于 v3 的 `Acc + Aux`（`64 KiB, ~0.42 mm²`）**，且单颗 `VSP Bank (8 KiB)` 即可完整容纳 1 块 `32×128 BF16` Prefill 分块或整行 `D=2048` Decode 残差/参数。
* **`Acc` 双模寻址视图**（仅需极小地址线 MUX）：
  * **Prefill 2D 视图 (`M > 1`)**：`macro = m[1:0]`，`Compute` 偶读奇写 4 行并行（`32 行 × 128 列`）；
  * **Decode 1D 长行视图 (`M = 1`)**：`macro = group_idx[1:0]`，跨 4 宏线性条带化，单区可完整存放 **`N = 4,096`**（如完整 `D = 2048`，或同时存下 `Gate(2048) + Up(2048)` 供片上 `SwiGLU`）。

### 4.2 片上回环（`VPU -> Act Bank`）与 4 引擎信号量升级
* **片上回环硬件代价**：在 `Act SRAM` 的写口前增加 **2:1 MUX（`Load` / `VPU` 二选一）**。Decode 阶段 `VPU` 算完 `RMSNorm` 或 `SwiGLU` 后，可将 `Q8_G128`（`2~6 KiB`）直接写入空闲的 `Act Bank`（Ping/Pong 交替），实现层间激活**零 DDR 往返**；Prefill 超出片上容量时自动改写 `VSP -> Store -> DDR`。
* **4 引擎全连接信号量**：引擎从 v3 的 3 个扩展为 4 个（`Load / Compute / VPU / Store`）：
  * 硬件仅需 **$4 \times 3 = 12$ 个 8-bit 计数器（共 96 FFs）**；
  * 主指令头同步字段从 4-bit 扩展为 **`6-bit dep_flags`**（`pop_mask[2:0] + push_mask[2:0]`，分别对应其余 3 个引擎）。
* **无死锁保证**：物理通路上虽引入 `Compute -> Acc -> VPU -> Act -> Compute` 回环，但数据面通过 **Ping/Pong 双区交替**（如读 `Act0` → 写 `Acc0` → 回环写 `Act1`）保证按时间展开为严格 DAG；指令前端配合队列余量感知取指（[IDEAS.md](IDEAS.md) P2.3）及离线依赖检查器，完全沿用 v3 的无状态验证体系。

---

## 5. 后续待通过多版本综合/仿真验证的取舍项

以下变体均不改变整体架构骨架，后续通过参数化 RTL 综合与软件模型实测做最终取舍：

- [ ] **P1：`VPU` 并行度（`VPU_LANES = 4` vs `8`）**
  - 默认基准为 **`4` 路**（与 `Acc` 单字 `4×uFP24` 及 `VSP` `64-bit` 1:1 对齐，面积最小）；同步保留参数化评估 `8` 路在极小 K 值 Prefill 下的吞吐/面积权衡。
- [ ] **P2：`VSP` 单体深度（`1024 × 64b` vs `512 × 64b`）**
  - 对比 `32 KiB`（单 Bank 装满 `32×128 BF16`）与 `16 KiB`（面积省 `~0.06 mm²`，Prefill 需两 Bank 拼块或缩小 M-tile）的实测带宽与面积收益。
- [ ] **P3：`VPU IMEM` 容量（`64 × 16b` vs `128 × 16b`）**
  - 统计完整覆盖 Qwen3 + ViT 全部微核的实际微指令条数，决定是否将 IMEM 锁死在 128 B 或 256 B。
- [ ] **P4：`PWL_LUT` 规格与装填方式**
  - 评估 66 项表能否进一步压缩（如 32 项）而不损 `SiLU / GELU / exp2` 精度，以及通过 `OP_LOAD` 装填还是复用 128-bit 指令流装填更简洁。
- [ ] **P5：`uFP24` 全链路精度消融**
  - 在 Qwen3（多量化权重 + 完整 `RMSNorm / RoPE / SwiGLU / Softmax`）与 ViT（`LayerNorm / GELU`）上对比全 `uFP24` 与 `FP32` 参考实现的 PPL / Top-1 误差，并量化 FPGA DSP48E2 与 55nm 面积收益。
