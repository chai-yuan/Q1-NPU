# Q1-NPU 软件栈 (`sw/`)

## 构建与运行

```bash
# 1. 构建默认纯软件后端 (ACCE=soft)
make -C sw

# 2. 构建对接 bnn-hw-v2/remote_sim 的硬件协同仿真后端 (ACCE=remote)
make -C sw ACCE=remote

# 3. 运行 Qwen3 推理与性能剖析（支持 --dtype f32|bf16|f16、--temp、--chat、--stats）
./sw/q1-infer Qwen3-Bonsai-1.7B-Q1_0.gguf --prompt "The capital of France is" --steps 16 --stats
./sw/q1-infer Qwen3-Bonsai-1.7B-Q1_0.gguf --chat --prompt "你好" --dtype bf16 --steps 40 --stats

# 4. 运行自检回归（soft 单元测试 / 自动拉起 Verilator 的 remote 端到端测试）
make -C sw test
make -C sw test-remote
```

远程协同仿真支持环境变量 `Q1_REMOTE_ADDR`（兼容 `BNN_REMOTE_ADDR`，默认 `127.0.0.1:12345`）与 `Q1_REMOTE_MEM_BYTES`（兼容 `BNN_REMOTE_MEM_BYTES`，默认 `512 MiB`）。
