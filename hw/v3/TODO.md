# 基于 `q1_g128` (`{-1, +1}`) 底座的 `W1~W8` 位平面扩展算法规范

## 1. 硬件基准前提

* **核心计算单元**：8 棵并行 `128` 输入加法树（峰值 `1024 MAC/cycle`）。
* **`q1_g128` 权重编码（情况 B）**：单比特双极性对称编码，每 `128` 个比特共享 1 个浮点缩放因子 $S$：
  * 比特 `1` $\mapsto +1$（激活值取正 $+q_i$）
  * 比特 `0` $\mapsto -1$（激活值取负 $-q_i$）
  * 单组硬件原始计算式（$\tilde{w}_i \in \{-1, +1\}$）：
    $$Y_{\text{group}} = S \cdot \sum_{i=0}^{127} \tilde{w}_i \cdot q_i$$
* **激活输入格式**：`BF16` 或对称范围 `INT8`（$q_i \in [-127, +127]$，跳过 `-128`）。

---

## 2. 核心数学推导：高比特向量的 `{-1, +1}` 位平面展开

目标：在不修改底层加法树的前提下，计算 128 维激活向量 $\mathbf{q}$ 与任意 $B$-bit（$B \in \{2, 4, 8\}$）向量 $\mathbf{x}$（静态高比特权重或动态 Attention $K/V$ 向量）的内积 $\sum_{i=0}^{127} q_i x_i$。

### 方案 A：原生对称半整数量化（Mid-Rise，零偏置项，强烈推荐）

由于 $B$ 个二进制位共有 $2^B$（偶数）个状态，双极性 `{-1, +1}` 的幂次线性组合天然张成**严格关于 0 对称、无偏置项的半整数格点** $[-2^{B-1}+0.5,\ +2^{B-1}-0.5]$（例如 `8-bit` 为 $[-127.5, +127.5]$，`4-bit` 为 $[-7.5, +7.5]$）：

1. **量化映射**（利用 $\lfloor y \rfloor + 0.5$ 天然是 $y$ 的最近邻半整数）：
   $$s = \frac{\max(|\mathbf{x}|)}{2^{B-1} - 0.5}, \qquad u_i = \text{clamp}\!\left(\left\lfloor \frac{x_i}{s} + 2^{B-1} \right\rfloor,\ 0,\ 2^B - 1\right)$$
2. **位平面拆解恒等式**：
   令 $u_{i,m} \in \{0, 1\}$ 为无符号整数 $u_i$ 的第 $m$ 个比特位（$m \in [0, B-1]$），硬件将其解释为 $\tilde{u}_{i,m} = 2 u_{i,m} - 1 \in \{-1, +1\}$，则：
   $$\sum_{m=0}^{B-1} 2^{m-1} \tilde{u}_{i,m} = \sum_{m=0}^{B-1} 2^{m-1} (2 u_{i,m} - 1) = \sum_{m=0}^{B-1} 2^m u_{i,m} - (2^{B-1} - 0.5) = u_i - (2^{B-1} - 0.5)$$
3. **交换求和顺序（映射至 $B$ 组 `q1_g128`）**：
   $$\sum_{i=0}^{127} q_i \cdot \hat{x}_i = \sum_{m=0}^{B-1} \underbrace{\left(2^{m-1} s\right)}_{S_m} \left( \sum_{i=0}^{127} \tilde{u}_{i,m} \cdot q_i \right)$$

> [!TIP]
> **零额外硬件补偿**：该方案完全不需要零点偏置（Zero-Point）或激活求和修正项。生成 $B$ 个位平面的缩放系数 $S_m = 2^{m-1} s$ 在 `BF16/FP32` 中仅需对指数位做整数加减（$m-1$），无需浮点乘法器。

---

### 方案 B：直接兼容现有 `[-127, +127]` 补码 `INT8`（精确整数对齐）

若输入向量已由前级硬件量化为标准二进制补码有符号整数 $k_i \in [-127, +127]$（带缩放因子 $s_k$），只需将**最高位符号位（MSB, bit 7）取反**即可得到 $u_i = k_i + 128 \in [1, 255]$（即 `u_i = k_i ^ 0x80`）。代入上式：

$$\sum_{m=0}^{7} 2^{m-1} \tilde{u}_{i,m} = (k_i + 128) - 127.5 = k_i + 0.5$$

此时有：
$$\sum_{i=0}^{127} q_i (s_k k_i) = \sum_{m=0}^{7} (2^{m-1} s_k) \left(\sum_{i=0}^{127} \tilde{u}_{i,m} q_i\right) - 0.5 s_k \sum_{i=0}^{127} q_i$$

* **物理含义**：直接将补码 `INT8` 最高位取反并按位平面拆解，存在固定的 $+0.5\text{ LSB}$ 直流偏移。
* **消除方法**：
  1. **推荐**：若该动态 `INT8` 由本加速器写出时顺手量化，直接在量化舍入时采用方案 A 的阈值（减 `0.5 LSB`），即可彻底省去修正项；
  2. **严格整数匹配**：在加法树入口对当前激活块顺路读取一次元素和 $\sum_{i=0}^{127} q_i$（正好是权重全 `1` 时的树顶输出），在后处理减去 $0.5 s_k \sum q_i$ 即可实现 100% 比特级精确的 `INT8` 整数内积。

---

## 3. 位转置（Bit-Transpose）内存排布与参考代码

### 内存视角转换（以 `W8 / INT8` 为例，128 字节 $\rightarrow$ $8 \times 16$ 字节）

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

### Python 离线权重打包与验算脚本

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

## 4. 弹性精度档位与微架构最小改动清单

### 精度-吞吐率映射表（基于 8 棵 `g128` 树总底座）

| 模式 | 位平面组数 $B$ | 各平面 Scale 倍率 | 等效吞吐率 | 典型应用场景 |
| :--- | :---: | :--- | :---: | :--- |
| **`W1_g128`** | 1 | $[1.0s]$ | **`1024 MAC/cycle`** | LLM / ViT 线性层与大卷积主干 |
| **`W2_g128`** | 2 | $[1.0s,\ 0.5s]$ | **`512 MAC/cycle`** | 对 1-bit 较敏感的过渡投影层 |
| **`W4_g128`** | 4 | $[4s,\ 2s,\ 1s,\ 0.5s]$ | **`256 MAC/cycle`** | ViT/CNN 分类头、轻量 KV-Cache ($QK^T, PV$) |
| **`W8_g128`** | 8 | $[64s,\ 32s, \dots, 1s,\ 0.5s]$ | **`128 MAC/cycle`** | RGB 首层卷积 / Patch Embed、高精度 KV-Cache |

### 硬件 RTL 最小改动点（55nm 预计增量 `< 0.005 mm²`）

1. **静态混合精度（`W2/W4/W8` 权重层）**：
   * 权重由软件离线完成位转置与 Scale 预乘；
   * **控制器 / 累加器**：支持激活向量广播至同输出通道的 $B$ 个位平面组（或分 $B$ 拍驻留激活），将 $B$ 组乘完 Scale 后的部分和归约到同一输出累加器。
2. **动态 Attention 内积（在线 KV-Cache 位转置，可选进阶）**：
   * 在激活写出至 KV-Cache 通路上挂一个 `8×8 bit`（64 个 DFF 交叉连线）的流式位转置移位寄存器组，在线将生成的 `128` 维 $K$（或转置后的 $V$）切分为 4 组（INT4）或 8 组（INT8）`q1_g128` 块落盘，即可直接复用主阵列计算 $QK^T$。
