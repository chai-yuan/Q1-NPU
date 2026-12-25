# Q1-NPU 软件栈 (`sw/`)

## 分层结构

- `driver/`：极薄硬件驱动抽象（`q1-driver.h` + `Q1_DrvOps` 依赖倒置注入；内部拆分 `q1-driver-core.c` 协议层与 `q1-transport-*.c` 传输层，依据 `CORE_ID` 自动识别硬件代际）。
- `isa/`：硬件代际指令集编码与共用件（按版本分目录 `v2/`、`v3/`、`v4/`，其中 `v4/` 包含纯位域编码 `q1-isa-v4.h`、格式与打包协议 `q1-v4-fmt.{h,c}`、类型感知指令流构建器 `q1-v4-cmd.{h,c}` 及跨模型共用线性层执行器 `q1-v4-linear.{h,c}`）。
- `util/`：跨模型共享基础设施：
  - `q1-fp`：FP16 / BF16 与 FP32 精确位转换；
  - `q1-format`：全栈共享的 GGUF 张量格式 Trait 表与行反量化（单一事实来源，硬件包可直接链接）；
  - `q1-soft-linear`：纯 C11 软件线性层参考内核（供 `*_soft.so`、单测及 `q1-v4-linear` CPU 回退路径复用，权重与激活量化粒度解耦）；
  - `q1-gguf`：流式只读 GGUF v3 读取器；
  - `q1-os`：极薄跨平台 OS 内联封装（POSIX / Windows 对齐内存与单调计时）；
  - `q1-bpe` / `q1-imgio`：BPE 分词器与图像读写工具。
- `tools/`：
  - `gen-random-gguf.py`：零第三方依赖（纯 Python 标准库）工具，读取各模型目录下的 `gguf_spec.py` 结构声明，打印面向训练侧的格式说明（`--describe`）或生成数值安全的随机合法 GGUF v3 文件。
- `model/`：按 `(模型家族, 目标平台)` 二元组组织的插件化推理包目录：
  - `model.h`：极薄通用推理包描述符（`Q1_ModelPkg`、`Q1_DType`、`Q1_ActQuant`、`Q1_Perf`，支持 `.so` 动态加载及 `Q1_MODEL_STATIC_ONLY` 多包静态合编）；
  - `llm.h` / `img2img.h`：领域任务统一接口（`Q1_LlmOps` / `Q1_Img2ImgOps`）；
  - `qwen3/gguf_spec.py` / `mae/gguf_spec.py`：各模型家族的合法 GGUF 结构声明（活文档 + 随机测试模型构造输入，不含重复校验逻辑）；
  - `qwen3/soft/`：纯 C11 软件平台 Qwen3 推理包（`build/models/q1_qwen3_soft.so`，不绑定特定 CPU，兼作精度基线）；
  - `qwen3/q1v3/`：面向 `hw/v3` 的专用硬件 Qwen3 推理包（`build/models/q1_qwen3_q1v3.so`）；
  - `qwen3/q1v4/`：面向 `hw/v4` 的专用硬件 Qwen3 推理包（`build/models/q1_qwen3_q1v4.so`）；
  - `mae/soft/`：纯 C11 软件平台 ViT MAE 推理包（`build/models/q1_mae_soft.so`）。

## 设计规范与约束

1. **插件粒度**：推理包按 `(模型家族, 目标平台)` 二元组划分（如 `qwen3/q1v4/`、`mae/q1v4/`），不按 `(模型 × 平台 × 量化)` 拆分，也不引入重型通用计算图框架；单推理包通过逐张量自描述权重结构自然兼容单一量化与混合精度模型。
2. **协议与线性层共用，模型拓扑专写**：GGUF 格式 Trait 沉淀在 `util/q1-format`，软件参考核沉淀在 `util/q1-soft-linear`，硬件打包、指令构建与二态线性层执行器（含回退与统计）沉淀在对应 `isa/v*/`；模型拓扑、工作区规划、融合策略与 Prefill/Decode 编排在各推理包内扁平专写。
3. **硬件白名单与可观测 CPU 回退**：`hw/v4` 硬件推理包仅对已通过独立真值验证的主权重量化格式放行硬件执行（首版为 `Q1_0`）；遇到硬件暂未支持但 `util/q1-soft-linear` 已实现的格式（或带偏置/非对齐维度的层）时，按张量粒度自动回退到 CPU 软核（不占 DMA 权重池），并在推理结束通过 `Q1_Perf` 精确输出 NPU 卸载率、CPU 回退占比与分段耗时；遇到连软件都未实现解包的格式时，仍在 `open()` 阶段明确报 `Q1_ENOTSUP`。
4. **按需覆盖与独立真值验证**：不为尚无真实使用场景的量化格式或模型架构预先编写冗余代码；硬件微架构边界由 `sw/tests/` 算子单测覆盖，推理包内新增主量化格式须基于独立外部真值（如上游推理引擎或训练框架前向输出）验证通过后再纳入白名单。

## 构建与运行

```bash
# 1. 一键构建宿主程序 q1-infer 与全部推理包 (.so)
make -C sw

# 2. 构建纯 CPU 单文件静态推理/校验工具（零硬件驱动、零 dlopen，适合分发给训练侧）
make -C sw q1-infer-soft
./sw/q1-infer-soft --list
./sw/q1-infer-soft Qwen3-zh-base-sft.gguf --check

# 3. 使用 zig cc 交叉编译多平台单文件分发包（Linux x86_64/aarch64 静态 + Windows x86_64 .exe）
make -C sw dist-soft

#    亦可使用 zig cc 交叉编译 FPGA 板卡（如 FZ3B ARM64 Ubuntu 18.04 / glibc 2.27）
make -C sw CC="zig cc -target aarch64-linux-gnu.2.27" TRANSPORT=devmem

# 4. 查看模型合法 GGUF 结构声明 / 生成随机合法 GGUF
python3 sw/tools/gen-random-gguf.py sw/model/qwen3/gguf_spec.py --describe
python3 sw/tools/gen-random-gguf.py sw/model/qwen3/gguf_spec.py -o /tmp/qwen3_rand.gguf
./sw/q1-infer-soft /tmp/qwen3_rand.gguf --check

# 5. 纯 C 软件平台推理（宿主依据 required_hw_id == Q1_HW_ID_SOFT 自动免驱动运行）
./sw/q1-infer sw/build/models/q1_qwen3_soft.so Qwen3-zh-base-sft.gguf --prompt "春天" --steps 16 --stats

# 6. 硬件平台推理（宿主依据 required_hw_id 自动打开驱动并校验 CORE_ID 匹配）
./sw/q1-infer sw/build/models/q1_qwen3_q1v3.so Qwen3-zh-base-sft.gguf --prompt "春天" --steps 8 --stats

# 7. 运行软件栈框架单测 + GGUF 结构契约闭环测试（纯软件，不依赖硬件仿真）
make -C sw test

# 8. v4 硬件闭环测试与 GEMM 性能回归（独立运行，不纳入默认 test）
make -C sw test-remote-v4
make -C sw test-remote-v4-perf
```

v4 的测试结果与 DDR 配置见 [GEMM 性能报告](../hw/v4/reports/2026-12-17-51e37a1-gemm.md)。

远程协同仿真支持环境变量 `Q1_REMOTE_ADDR`（兼容 `BNN_REMOTE_ADDR`，默认 `127.0.0.1:12345`）与 `Q1_REMOTE_MEM_BYTES`（默认 `512 MiB`）。
