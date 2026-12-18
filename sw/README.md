# Q1-NPU 软件栈 (`sw/`)

## 分层结构

- `driver/`：极薄硬件驱动抽象（`q1-driver.h` + `Q1_DrvOps` 依赖倒置注入；内部拆分 `q1-driver-core.c` 协议层与 `q1-transport-*.c` 传输层，依据 `CORE_ID` 自动识别硬件代际）。
- `isa/`：纯头文件指令集编码与辅助工具（按版本分目录 `v2/`、`v3/`、`v4/`）。
- `util/`：跨模型与跨平台共享基础设施：
  - `q1-fp`：FP16 / BF16 与 FP32 精确位转换；
  - `q1-quant`：量化格式 Trait 表、通用行反量化与纯 C11 软件线性层内核（单一事实来源，天然支持多量化与混合精度）；
  - `q1-gguf`：流式只读 GGUF v3 读取器；
  - `q1-bpe` / `q1-imgio`：BPE 分词器与图像读写工具。
- `model/`：按 `(模型家族, 目标平台)` 二元组组织的插件化推理包目录：
  - `model.h`：极薄通用推理包描述符（`Q1_ModelPkg`、`Q1_DType`、`Q1_Perf`，兼容 `.so` 动态加载与静态链接）；
  - `llm.h` / `img2img.h`：领域任务统一接口（`Q1_LlmOps` / `Q1_Img2ImgOps`）；
  - `qwen3/soft/`：纯 C11 软件平台 Qwen3 推理包（`build/models/q1_qwen3_soft.so`，不绑定特定 CPU，兼作精度基线）；
  - `qwen3/q1v3/`：面向 `hw/v3` 的专用硬件 Qwen3 推理包（`build/models/q1_qwen3_q1v3.so`）；
  - `mae/soft/`：纯 C11 软件平台 ViT MAE 推理包（`build/models/q1_mae_soft.so`）。

## 设计规范与约束

1. **插件粒度**：推理包按 `(模型家族, 目标平台)` 二元组划分（如 `qwen3/q1v4/`、`mae/q1v4/`），不按 `(模型 × 平台 × 量化)` 拆分，也不引入重型通用计算图框架；单推理包通过逐张量自描述权重结构自然兼容单一量化与混合精度模型。
2. **协议薄共享，调度按模型专写**：GGUF 格式 Trait 与软件参考内核统一沉淀在 `util/q1-quant`，硬件位打包、码本定义与 Tile 几何等协议细节按需沉淀在对应 `isa/v*/`；模型拓扑、融合策略与 Prefill/Decode 编排在各推理包内扁平专写。
3. **严格格式白名单与装载期拒载（Fail-Fast）**：每个硬件推理包只接受自身已实现且经验证的主权重量化格式；遇到未覆盖格式（即使底层硬件支持）一律在装载期明确报错并拒绝装载，不做静默 `soft` 回退（模型架构固有 `F32` 小控制权重如 Norm、Bias、SSM 门控权重除外）。
4. **按需覆盖与独立真值验证**：不为尚无真实使用场景的量化格式或模型架构预先编写冗余代码；硬件微架构边界由 `sw/tests/` 算子单测覆盖，推理包内新增主量化格式须基于独立外部真值（如上游推理引擎或训练框架前向输出）验证通过后再纳入白名单。

## 构建与运行

```bash
# 1. 一键构建宿主程序 q1-infer 与全部推理包 (.so)
make -C sw

# 2. 纯 C 软件平台推理（宿主依据 required_hw_id == Q1_HW_ID_SOFT 自动免驱动运行）
./sw/q1-infer sw/build/models/q1_qwen3_soft.so Qwen3-zh-base-sft.gguf --prompt "春天" --steps 16 --stats

# 3. 硬件平台推理（宿主依据 required_hw_id 自动打开驱动并校验 CORE_ID 匹配）
./sw/q1-infer sw/build/models/q1_qwen3_q1v3.so Qwen3-zh-base-sft.gguf --prompt "春天" --steps 8 --stats

# 4. 运行软件栈框架单元测试（纯软件，不依赖硬件仿真）
make -C sw test

# 5. v4 硬件闭环测试与 GEMM 性能回归（独立运行，不纳入默认 test）
make -C sw test-remote-v4
make -C sw test-remote-v4-perf
```

v4 的测试结果与 DDR 配置见 [GEMM 性能报告](../hw/v4/reports/2026-12-17-51e37a1-gemm.md)。

远程协同仿真支持环境变量 `Q1_REMOTE_ADDR`（兼容 `BNN_REMOTE_ADDR`，默认 `127.0.0.1:12345`）与 `Q1_REMOTE_MEM_BYTES`（默认 `512 MiB`）。
