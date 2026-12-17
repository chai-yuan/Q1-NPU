# Q1-NPU 软件栈 (`sw/`)

## 分层结构

- `driver/`：极薄硬件驱动抽象（`q1-driver.h` + `Q1_DrvOps` 依赖倒置注入；内部拆分 `q1-driver-core.c` 协议层与 `q1-transport-*.c` 传输层，依据 `CORE_ID` 自动识别硬件代际）。
- `isa/`：纯头文件指令集编码与辅助工具（按版本分目录 `v2/`、`v3/`、`v4/`）。
- `accel/`：轻量通用硬件加速库，根据注入的 `driver` 自动路由至 `soft` / `v2`（及后续 `v3`），无需构建期切换版本。
- `util/`：跨模型家族基础设施（`q1-fp`、`q1-gguf`、`q1-bpe`）。
- `model/`：插件化推理包目录：
  - `model.h`：极薄通用推理包描述符（`Q1_ModelPkg`，同时兼容 `.so` 动态加载与静态链接）；
  - `llm.h`：自回归 LLM 任务统一接口（`Q1_LlmOps`）；
  - `qwen3/common/`：Qwen3 家族公共逻辑；
  - `qwen3/generic/`：基于 `accel/` 的通用参考推理包（`build/models/q1_qwen3_generic.so`）。

## 构建与运行

```bash
# 1. 一键构建宿主程序 q1-infer 与所有推理包 (.so)（无需构建期区分 soft / remote / 硬件版本）
make -C sw

# 2. 纯软件后端推理（默认 --backend soft）
./sw/q1-infer sw/build/models/q1_qwen3_generic.so qwen3-zh-nano-sft.gguf --prompt "春天" --steps 16 --stats

# 3. 对接 hw/sim/remote_sim 的硬件协同仿真推理（--backend remote）
./sw/q1-infer --backend remote sw/build/models/q1_qwen3_generic.so qwen3-zh-nano-sft.gguf --prompt "春天" --steps 8 --stats

# 4. 运行自检回归（soft / hw/v2 / hw/v3 端到端测试）
make -C sw test
make -C sw test-remote
make -C sw test-remote-v3

# 5. v4 驱动与 ISA 冒烟测试、GEMM 性能回归
make -C sw test-remote-v4
make -C sw test-remote-v4-perf
```

v4 的测试结果与 DDR 配置见 [GEMM 性能报告](../hw/v4/reports/2026-12-17-51e37a1-gemm.md)。

远程协同仿真支持环境变量 `Q1_REMOTE_ADDR`（兼容 `BNN_REMOTE_ADDR`，默认 `127.0.0.1:12345`）、`Q1_REMOTE_MEM_BYTES`（默认 `512 MiB`）与 `Q1_BACKEND`（`soft` / `remote`）。
