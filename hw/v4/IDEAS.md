# Q1-NPU v4 架构构想与 v3 遗留想法归档 (`hw/v4/IDEAS.md`)

> [!NOTE]
> **说明**：本文档整理并迁移自原 `hw/v3/TODO.md`，记录的是 **Q1-NPU v3 架构冻结收尾时未支持或未完成的功能优化与扩展设想**。
>
> 由于 v3 在后处理（`Store + Epilogue`）面积占比较高，继续在现有微架构上叠加新存储器、专用状态机与片上归约逻辑会导致复杂度迅速上升且难以达成更通用的目标，因此 **v3 已于 `v3.1` 冻结收尾以专注 FPGA 板级实机验证**；原计划中的微架构瘦身、传输去气泡、混合精度位平面与片上流式算子融合等思路统一归档于此，作为下一代 `v4` 架构设计时的需求输入与参考资料。

> **v3.1 冻结基线参考**：[v3/BENCHMARKS.md](../v3/BENCHMARKS.md) · [v3/SPEC.md](../v3/SPEC.md)
> - **55nm ASIC (`ICS55 H7CR`)**：总面积 **`1.7217 mm²`**（18 颗 `1RW` SRAM 固定占 `0.7848 mm²`，逻辑面积 `0.9369 mm²`，`54,237` DFFs）；`ss_cworst` 频率 `194.2 MHz`（逻辑关键路径集中于 `Aux SRAM -> Epilogue`），`tt` 频率 `419.1 MHz`。
> - **FPGA (`xczu3eg`, `v3.1` OOC)**：**`198.4 MHz`**（`200 MHz` 约束下 WNS `-0.041 ns`，3 条违例），LUT `46,743` (`66.25%`)，FF `35,551` (`25.19%`)，BRAM `41`，DSP `72`。
> - **甜点区 GEMM (`M=32, K=512, N=3840`)**：实测 `626.6 MACs/cyc`（**`61.2%` 峰值**）；`load_busy` 仅 `38.8%`，但 `comp_stall` 高达 **`33.0%` (`33,157 cyc`)**，根因在于 `Store` 逐行排空等待 `B` 响应与 `DMA` 写通道串行存储转发（单 tile 写回 `~3,400 cyc` > 计算 `2,048 cyc`）。
> - **Qwen3-Nano Prefill (`45 tokens`)**：实测 `259.6 MACs/cyc`（**`25.3%` 峰值**），`load_busy = 56.8%`、`comp_stall = 48.5%`，受制于 Store 反压、DMA 读通道无 Outstanding 流水、32 深队列迫使分段 `OP_FINISH` 排空及全局固定 `M=20` 分块碎片。

---

## 第一章：v3 未完成的微架构 PPA 瘦身与吞吐优化设想

本章保留原 `v3.1-ppa` 剩余项与 `v3.2-perf` 传输去气泡方案，供 v4 在重新规划微架构与数据通路时借鉴或直接规避同类瓶颈。

### 1.1 微架构瘦身与时序拔刺（v3 未实施项）

- [ ] **P1.1b `Compute` 结果 FIFO (`u_res_fifo`) 深度瘦身评估**
  - **原涉及文件**：`hw/v3/rtl/q1_compute_engine.sv`
  - **问题根因**：为缓冲窄矩阵同地址 `Acc` RAW 冲突，v3 保留了 `8×525b` 的 `u_res_fifo`（`4,211` DFFs + `8:1 × 525b` 读 MUX）。
  - **约束与思路**：阵列结果口无反压，`u_res_fifo` 不可仅凭 4 项发射地址表直接删除；需严格证明所有合法 RAW 冲突与停顿下的最大在途结果数，或在 v4 中从调度/累加器组织层面直接消除大位宽结果缓冲。

- [ ] **P1.3b 推迟 `Aux` 融合读取（消除 `Epilogue` 20 级空转元数据移位链）**
  - **原涉及文件**：`hw/v3/rtl/q1_epilogue_pipe.sv`、`hw/v3/rtl/q1_store_engine.sv`
  - **问题根因**：`in_aux_bf16`（64-bit）在流入口第 0 级就与 `Acc` 同拍读入，用移位寄存器空转跨过前 **20 级** 才在 `FUSE` 段使用，仅 `affine_meta_q + act_meta_q` 就消耗 `~1,380` DFFs。
  - **改进思路**：核对 `Aux SRAM` 读时序、反压与行边界后，将 `Aux` 融合矩阵的读取时机后移至 `FUSE` 段前对齐接入，砍掉前 20 级 `aux_bf16` 透传寄存器。

- [ ] **P1.4 `Store` 引擎缓存借用空闲 `Aux SRAM` 高地址区与奇拍时隙**
  - **原涉及文件**：`hw/v3/rtl/q1_store_engine.sv`、`hw/v3/rtl/q1_core_top.sv`
  - **问题根因**：`q1_store_engine` 用纯 DFF 维护 `scale_cache`、`bias_cache`、`q8_bf16_buf` 三组 `128×16b` 随机访问寄存器组（共 `6,144` DFFs + 巨型 `128:1` 读 MUX），而 `Aux SRAM`（`1024×128b`）地址 `544..1023`（`7.5 KiB`）闲置，且流式阶段最多每 2 拍读 1 次 `aux_mat`。
  - **改进思路**：
    1. 将 `Q8_G128` 缓冲迁入片上 SRAM（避免在后处理中堆砌数千 DFF 与巨型 MUX）；
    2. 在 v4 中重新规划后处理与参数缓存的片上存储共享机制，避免重复建表。

- [ ] **P1.5 三条指令 FIFO 有效位宽裁剪与深度优化（`32 → 16`）**
  - **原涉及文件**：`hw/v3/rtl/q1_fetch_unit.sv`、`hw/v3/rtl/q1_core_top.sv`、`hw/v3/rtl/q1_sync_fifo.sv`
  - **问题根因**：三条 `32×128b` 指令 FIFO 占 `8,656` DFFs（14.3%）及三棵 `32:1 × 128b` 组合读 MUX，其中大量保留位 0 因来自外部 AXI 端口无法被综合器常量折叠。
  - **改进思路**：在取指译码后按目标引擎压缩为紧凑有效载荷入队（例如 `Comp` 仅需 `~50b`、`Store ~88b`、`Load ~106b`），并配合防死锁取指将深度缩减至 `16` 或更紧凑结构。

- [ ] **P1.6 `Aux / Acc SRAM` 读数据出口打拍隔离（消除 55nm Top-10 关键路径）**
  - **原涉及文件**：`hw/v3/rtl/q1_core_top.sv`、`hw/v3/rtl/q1_store_engine.sv`
  - **问题根因**：v3 55nm `ss_cworst` STA 报告中 Top-10 关键路径全部为 `Aux SRAM Q[*] -> Bank MUX -> 高低半字 MUX -> u_epilogue_pipe`（`4.886 ns` / `198.2 MHz`）。
  - **改进思路**：在 SRAM 读出口与下游 MUX/算术解包之间严格插入 1 级纯采样寄存器（Capture Flop），避免 SRAM `Tck2q` 直驱组合选择树。

---

### 1.2 传输与流水线去气泡优化（v3 未实施项）

- [ ] **P2.1 `Store` 引擎跨行连续流式化 + 行连续写合并 + 在途 `B` 响应计数**
  - **原涉及文件**：`hw/v3/rtl/q1_store_engine.sv`
  - **问题根因**：v3 `OP_STORE` 逐行执行 `S_ROW_CMD -> S_ROW_STREAM -> S_ROW_WAIT_B`，每行重填/排空 `epilogue_pipe` 并干等 AXI `BVALID`，导致 `M=32, N=128` 写回耗时 `~3,400` 拍，成为甜点区 `33.0% comp_stall` 的头号元凶。
  - **改进思路**：
    1. 跨行不断流喂数，整条写回仅经历 1 次管线填充与排空；
    2. 目的地址行连续时自动合并为 1 条长 DMA 写命令；
    3. 非连续步长采用 `outstanding_wr_cnt` 异步收 `B` 响应，仅在末尾统一等待写完成再退休发信号量。

- [ ] **P2.2 `q1_soc_dma` 写通道流式环形缓冲 + 读通道 4-Outstanding `AR` 流水**
  - **原涉及文件**：`hw/v3/rtl/q1_soc_dma.sv`、`hw/v3/rtl/q1_load_engine.sv`
  - **问题根因**：
    1. 写通道串行存储转发（攒够 32 拍再发 `AW/W` 再干等 `BVALID`），有效写带宽利用率不足 40%；
    2. 读通道零 Outstanding（等当前突发 `RLAST` 才发下一笔 `ARVALID`），在 2D 按行加载、4KiB 切分及真实 DDR4 延迟（25~40 拍）下产生密集空泡。
  - **改进思路**：写通道升级为双子突发容量环形流式 FIFO 解耦 `Core->FIFO / AW / W / B`；读通道解耦 `AR` 与 `R`，维护 4 项保序在途队列。

- [ ] **P2.3 `Fetch` 队列余量感知取指防死锁（解除单段 ≤32 条指令与段间 `OP_FINISH` 全排空）**
  - **原涉及文件**：`hw/v3/rtl/q1_fetch_unit.sv`、`hw/v3/rtl/q1_core_top.sv`
  - **问题根因**：取指突发若因某条指令队列满而反压共享 AXI `R` 通道会引发死锁，迫使软件将指令分段并在段末插入 `OP_FINISH` 全排空。
  - **改进思路**：将各指令 FIFO 剩余空位数反馈给 `Fetch`，限制每次突发指令数不超过 `min_free`，从硬件机制保证已发出的取指突发 100% 可无阻塞入队，支持任意长度无环指令流单次 `LAUNCH`。

- [ ] **P2.4 推理包调度优化与细粒度性能计数器补充**
  - **改进思路**：
    1. 按算子 `K` 维自适应 `M-tile`（避免全局固定 `M=20` 造成权重重读与尾块碎片）；
    2. 融合 `Gate + Up` 等多分支算子共享常驻激活；
    3. 补齐 `PERF_STORE_BUSY` 与细分 `comp_stall` 原因计数器（区分等 `Load` 还是等 `Store`）。

---

## 第二章：架构扩展构想一 —— 基于 `q1_g128` (`{-1, +1}`) 底座的 `W1~W8` 位平面扩展算法规范

> **定位**：在不改动底层二值点积加法树核心结构的前提下，赋予硬件**静态混合精度（`W2/W4/W8`，如高精度 `lm_head` / 视觉首尾层）**与**动态量化 KV-Cache Attention 内积（$QK^T, PV$）**能力。

### 2.1 硬件基准前提

* **核心计算单元**：二值点积加法树（v3 为 `4×4` 微阵列，16 个 `II=2` 的 64 路点积树，峰值 `1024 MAC/cycle`）。
* **`q1_g128` 权重编码**：单比特双极性对称编码，每 `128` 个比特共享 1 个浮点缩放因子 $S$：
  * 比特 `1` $\mapsto +1$（激活值取正 $+q_i$）
  * 比特 `0` $\mapsto -1$（激活值取负 $-q_i$）
  * 单组硬件原始计算式（$\tilde{w}_i \in \{-1, +1\}$）：
    $$Y_{\text{group}} = S \cdot \sum_{i=0}^{127} \tilde{w}_i \cdot q_i$$
* **激活输入格式**：`BF16`、`Q8_G128` 或对称范围 `INT8`（$q_i \in [-127, +127]$，跳过 `-128`）。

---

### 2.2 核心数学推导：高比特向量的 `{-1, +1}` 位平面展开

目标：在不修改底层加法树的前提下，计算 128 维激活向量 $\mathbf{q}$ 与任意 $B$-bit（$B \in \{2, 4, 8\}$）向量 $\mathbf{x}$（静态高比特权重或动态 Attention $K/V$ 向量）的内积 $\sum_{i=0}^{127} q_i x_i$。

#### 方案 A：原生对称半整数量化（Mid-Rise，零偏置项，推荐）

由于 $B$ 个二进制位共有 $2^B$（偶数）个状态，双极性 `{-1, +1}` 的幂次线性组合天然张成**严格关于 0 对称、无偏置项的半整数格点** $[-2^{B-1}+0.5,\ +2^{B-1}-0.5]$（例如 `8-bit` 为 $[-127.5, +127.5]$，`4-bit` 为 $[-7.5, +7.5]$）：

1. **量化映射**（利用 $\lfloor y \rfloor + 0.5$ 天然是 $y$ 的最近邻半整数）：
   $$s = \frac{\max(|\mathbf{x}|)}{2^{B-1} - 0.5}, \qquad u_i = \text{clamp}\!\left(\left\lfloor \frac{x_i}{s} + 2^{B-1} \right\rfloor,\ 0,\ 2^B - 1\right)$$
2. **位平面拆解恒等式**：
   令 $u_{i,m} \in \{0, 1\}$ 为无符号整数 $u_i$ 的第 $m$ 个比特位（$m \in [0, B-1]$），硬件将其解释为 $\tilde{u}_{i,m} = 2 u_{i,m} - 1 \in \{-1, +1\}$，则：
   $$\sum_{m=0}^{B-1} 2^{m-1} \tilde{u}_{i,m} = \sum_{m=0}^{B-1} 2^{m-1} (2 u_{i,m} - 1) = \sum_{m=0}^{B-1} 2^m u_{i,m} - (2^{B-1} - 0.5) = u_i - (2^{B-1} - 0.5)$$
3. **交换求和顺序（映射至 $B$ 组 `q1_g128`）**：
   $$\sum_{i=0}^{127} q_i \cdot \hat{x}_i = \sum_{m=0}^{B-1} \underbrace{\left(2^{m-1} s\right)}_{S_m} \left( \sum_{i=0}^{127} \tilde{u}_{i,m} \cdot q_i \right)$$

> [!TIP]
> **零额外硬件补偿**：该方案完全不需要零点偏置（Zero-Point）或激活求和修正项。生成 $B$ 个位平面的缩放系数 $S_m = 2^{m-1} s$ 在 `BF16/FP16/FP32` 中仅需对指数位做整数加减（$m-1$），无需浮点乘法器。

---

#### 方案 B：直接兼容现有 `[-127, +127]` 补码 `INT8`（精确整数对齐）

若输入向量已由前级硬件量化为标准二进制补码有符号整数 $k_i \in [-127, +127]$（带缩放因子 $s_k$），只需将**最高位符号位（MSB, bit 7）取反**即可得到 $u_i = k_i + 128 \in [1, 255]$（即 `u_i = k_i ^ 0x80`）。代入上式：

$$\sum_{m=0}^{7} 2^{m-1} \tilde{u}_{i,m} = (k_i + 128) - 127.5 = k_i + 0.5$$

此时有：
$$\sum_{i=0}^{127} q_i (s_k k_i) = \sum_{m=0}^{7} (2^{m-1} s_k) \left(\sum_{i=0}^{127} \tilde{u}_{i,m} q_i\right) - 0.5 s_k \sum_{i=0}^{127} q_i$$

* **物理含义**：直接将补码 `INT8` 最高位取反并按位平面拆解，存在固定的 $+0.5\text{ LSB}$ 直流偏移。
* **消除方法**：
  1. **推荐**：若该动态 `INT8` 由加速器写出时顺手量化，直接在量化舍入时采用方案 A 的阈值（减 `0.5 LSB`），即可彻底省去修正项；
  2. **严格整数匹配**：在加法树入口对当前激活块顺路读取一次元素和 $\sum_{i=0}^{127} q_i$（正好是权重全 `1` 时的树顶输出），在后处理减去 $0.5 s_k \sum q_i$ 即可实现 100% 比特级精确的 `INT8` 整数内积。

---

### 2.3 位转置（Bit-Transpose）内存排布与参考代码

#### 内存视角转换（以 `W8 / INT8` 为例，128 字节 $\rightarrow$ $8 \times 16$ 字节）

```text
输入 (按元素连续存放, 128 Bytes):
  u[0]   = [ b0_7,   b0_6,   ..., b0_1,   b0_0   ]
  u[1]   = [ b1_7,   b1_6,   ..., b1_1,   b1_0   ]
   ...
  u[127] = [ b127_7, b127_6, ..., b127_1, b127_0 ]

位转置后 (8 组标准 q1_g128 块, 每组 16 Bytes + 1 个 Scale):
  Plane[7] (MSB) = { b0_7, b1_7, ..., b127_7 }   Scale_7 = 64.0 * s
  Plane[6]       = { b0_6, b1_6, ..., b127_6 }   Scale_6 = 32.0 * s
   ...
  Plane[1]       = { b0_1, b1_1, ..., b127_1 }   Scale_1 =  1.0 * s
  Plane[0] (LSB) = { b0_0, b1_0, ..., b127_0 }   Scale_0 =  0.5 * s
```

#### Python 离线权重打包与验算脚本

```python
import numpy as np

def pack_q1_g128_bitplanes(x_fp: np.ndarray, bits: int = 8):
    """将 128 维浮点向量无偏拆解为 B 组 {-1, +1} 编码的 q1_g128 位平面"""
    assert x_fp.shape == (128,) and bits in (1, 2, 4, 8)
    if bits == 1:
        s = np.mean(np.abs(x_fp)) if np.any(x_fp != 0) else 1.0
        bit_vec = (x_fp >= 0).astype(np.uint8)
        return np.packbits(bit_vec, bitorder="little")[None, :], np.array([s], dtype=np.float32)

    max_val = (1 << (bits - 1)) - 0.5  # W2: 1.5, W4: 7.5, W8: 127.5
    amax = np.max(np.abs(x_fp))
    s = amax / max_val if amax > 0 else 1.0

    # 对称 Mid-Rise 量化至无符号整数 u in [0, 2^bits - 1]
    u = np.clip(np.floor(x_fp / s + (1 << (bits - 1))), 0, (1 << bits) - 1).astype(np.uint8)

    packed_planes = np.zeros((bits, 16), dtype=np.uint8)
    scales = np.zeros(bits, dtype=np.float32)
    for m in range(bits):
        bit_vec = (u >> m) & 1
        packed_planes[m] = np.packbits(bit_vec, bitorder="little")
        scales[m] = s * (2.0 ** (m - 1))  # [0.5s, 1s, 2s, ..., 2^(B-2)*s]

    return packed_planes, scales

def sim_hw_dot(q_act: np.ndarray, packed_planes: np.ndarray, scales: np.ndarray) -> float:
    """模拟 {-1, +1} q1_g128 硬件加法树阵列计算内积"""
    acc = 0.0
    for m in range(len(scales)):
        bits = np.unpackbits(packed_planes[m], bitorder="little")
        signs = np.where(bits == 1, 1.0, -1.0)  # 1 -> +1, 0 -> -1
        tree_sum = np.sum(signs * q_act)        # 128 输入加法树
        acc += scales[m] * tree_sum             # Group Scale 缩放累加
    return acc
```

---

### 2.4 弹性精度档位与后续落地方案清单

#### 精度-吞吐率映射表（以 `1024 MAC/cycle` 基准阵列为例）

| 模式 | 位平面组数 $B$ | 各平面 Scale 倍率 | 等效吞吐率 | 典型应用场景 |
| :--- | :---: | :--- | :---: | :--- |
| **`W1_g128`** | 1 | $[1.0s]$ | **`1024 MAC/cycle`** | LLM / ViT 线性层与大卷积主干 |
| **`W2_g128`** | 2 | $[1.0s,\ 0.5s]$ | **`512 MAC/cycle`** | 对 1-bit 较敏感的过渡投影层 |
| **`W4_g128`** | 4 | $[4s,\ 2s,\ 1s,\ 0.5s]$ | **`256 MAC/cycle`** | `lm_head`、ViT/CNN 分类头、轻量 KV-Cache ($QK^T, PV$) |
| **`W8_g128`** | 8 | $[64s,\ 32s, \dots, 1s,\ 0.5s]$ | **`128 MAC/cycle`** | 首层 Embedding / RGB Patch Embed、高精度 KV-Cache |

#### 候选实施项

- [ ] **E1.1 静态混合精度验证（利用 `act_k_stride = 0`）**
  - **机制**：将静态 `W2`（`k_groups=2`）或 `W4`（`k_groups=4`）同一 K 组的 $B$ 个位平面连续打包进权重缓存，复用同一组激活与 $B$ 个位平面相乘并归约至同一累加地址（注：该特性在 v3 上本身即可通过软件侧打包直接验证）。
  - **任务**：在 `sw/` 与 GGUF 工具链中打通 `W2_G128 / W4_G128` 离线打包，对比 Qwen3 `lm_head` 等层的困惑度（PPL）与吞吐收益。

- [ ] **E1.2 原生位平面硬件循环模式**
  - **机制**：锁住活跃激活行免重复从 `Act SRAM` 预取，降低动态翻转功耗并消除窄 `N` 下的切轮等待。

- [ ] **E1.3 动态 Attention 在线 KV-Cache 位转置写出（`8×8` 流式转置器）**
  - **机制**：在量化写出通路上增加方案 A（Mid-Rise 半整数阈值）与 `8×8 bit` 流式位转置器，支持 `Q4_BP_G128 / Q8_BP_G128` 格式直接落盘至 KV-Cache，复用主阵列加速长序列 $QK^T$ 与 $PV$。

---

## 第三章：架构扩展构想二 —— 片上流式归约与通用后处理解耦

- [ ] **E2.1 流式 `RMSNorm -> Q8_G128` 融合（消除层间 CPU 回退）**
  - **痛点**：目前 Qwen3 每层两次 `RMSNorm` 需将残差和写回 DDR、由 CPU 计算均方根并量化为 `Q8_G128` 后再供下一层读取。
  - **构想**：在 v4 中结合解耦后的向量/后处理子系统与统一片上草稿区，支持行扫描期间顺路累加 $\sum x_i^2$、计算 $\text{rms}^{-1}$（查表 + 迭代）并乘以 $\gamma_i$、同步求 `max_abs` 直接输出 `Q8_G128`（甚至可选片上回环直写激活缓存），彻底消除 Transformer 层间主干的 CPU 介入。
