# Qwen3 / Q1 v4 推理包

`q1_qwen3_q1v4.so` 根据 GGUF 和运行时形状选择执行路径。专用流用于全硬件
`Q1_0`、`head_dim=128`、`hidden_size<=4096` 的模型。其他已支持模型继续用逐投影
执行器和 BF16 KV。接口仍是 `Q1_LlmOps`。

## 运行选项

在 [`v4_open`](q1-qwen3-q1v4.c) 时读取以下环境变量。`auto` 按模型维度做固定选择，
不探测 CPU 性能或运行中调速。`C` 为 GGUF 的 `qwen3.embedding_length`。

| 变量 | 取值 | 行为 |
|---|---|---|
| `Q1_V4_FUSED` | `auto`（默认） | 满足专用流条件时，C < 2048 选 `hybrid`，否则选 `1` |
| | `hybrid` | QKV 合并提交；CPU 做 Norm、RoPE；FFN 能常驻时 VPU 直接把 Q8 写入 Act1，否则 CPU 重新打包 |
| | `1` | VPU 执行 Block 内加权 RMSNorm、QK-Norm、RoPE 和动态量化；FFN 放不下时经 VSP 写打包 DDR |
| | `0` | 逐投影提交、CPU Attention，用于对拍 |
| `Q1_V4_ATTN_MIN` | `65`（默认） | 有效历史长度（含当前 token）达到该值后使用 KV8。`1` 从首 token 启用，`0` 始终使用 CPU Attention |

`Q1_V4_FUSED=1` 只指定专用流内的算子分工；Attention 独立按 `Q1_V4_ATTN_MIN` 切换。
`hybrid` 和 `1` 都可使用 KV8。未进入专用流，或阈值为 0、超过 `--ctx` 时，不申请 KV8。

`--batch` 仍可覆盖自动分块。默认按 C 维的 Act 容量选 4 行的倍数，限制在 4–16
之间，再按上下文容量裁剪。中文小模型默认 16，Bonsai 1.7B 默认 8。Decode 与满
Prefill 块预编译，尾块动态发射。选项与阈值是调度策略，建议按目标 CPU 和 DDR
实测调整。比较不同路径时固定 `--batch`、输入 token 和 `--ctx`。

在仓库根目录构建并运行 RTL 回归：

```sh
make -C sw TRANSPORT=remote all test
make -C sw test-remote-qwen3-v4 AXI_DATA_WIDTH=128 SIM_ARGS=+ddr_profile=ddr4_zu3eg
```

用真实模型强制短序列走硬件 GQA（需要本地 GGUF）：

```sh
Q1_V4_FUSED=1 Q1_V4_ATTN_MIN=1 Q1_SIM_ARGS=+ddr_profile=ddr4_zu3eg \
  python3 sw/tests/run_remote_test.py hw/sim/remote_sim/build/Vbnn_sim_top \
  sw/q1-infer sw/build/models/q1_qwen3_q1v4.so Qwen3-zh-base-sft.gguf \
  --prompt 春天 --steps 2 --stats
```

## 数据流与边界

- 每个组合流只有末尾一个 `FINISH`。同一投影内保留四队列乒乓；段间以末次
  STORE（或写 Act 的 VPU）到下一段 LOAD 的信号量交接。输入放得下时 Q/K/V
  复用 Act0，gate/up 同样复用。`up × gate` 以 128 列为单位量化到 Act1 供 down 使用。
- GQA 按共享 KV 的 Q 头分组，使用二维 GEMM。一次提交处理一层的一个 chunk，
  每个查询按自己的时间边界做 mask。VPU 在片上计算减最大值的 Softmax，使用
  `VEXP2_PREP`、二次多项式、`VLDEXP` 和 `SRECIP`，不替换 SiLU 表。
- Q/K/V 的新行由 CPU 打包。K 按时间列存储，V 按输出通道存储，按 token
  量化；将 V 的 scale 乘到概率上再量化为 Act1，避免追加一个 token 时重新量化历史。
  切换到 KV8 时一次性打包短前缀，随后只更新新增 K 列和受影响的 V 字。
- 每页最多 1024 个位置。单页直接输出 WO 需要的 Q8；跨页由 CPU 根据每页的
  最大值和分母合并部分结果，再打包到 WO。`truncate` 和 `reset` 只改变有效长度；
  新行覆盖相应位置，掩码屏蔽未写入和旧尾部。
- 启用 KV8 时，模型打开阶段一次性申请全部层的设备缓存，大小为
  `n_layers × align_up(max_seq_len,128) × n_kv_heads × 260` 字节。
  例如 Bonsai 1.7B、上下文 1024 需要 56.875 MiB KV8，另需权重、指令和工作区。
  设备内存不足时 `open` 返回错误，`last_error()` 提供失败信息，`q1-infer` 非零退出。
- `--stats` 中组合流内的归约和量化计入 Linear；硬件 Attention 计入 GQA，
  并将有效位置的两次矩阵乘计入逻辑 MAC。CPU Attention 不计入该 MAC 数。
  `Device Time Share` 是驱动阻塞时间比例。评估时分别看 `cycles`、`comp_active`、
  `comp_wait_sem` 和板上端到端时间。量化、VPU 截断与近似 Softmax 可能改变 logits；
  RTL 测试覆盖数值误差、跨页、重置与截断重放，不代表模型困惑度评测。
