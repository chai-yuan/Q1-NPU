# Q1-NPU v3 演进路线图与架构改进计划 (`hw/v3/TODO.md`)

> **基线参考**：[BENCHMARKS.md](BENCHMARKS.md) (`v3.0-baseline`, Commit `81dd711`) · 架构规格见 [SPEC.md](SPEC.md)
>
> **基线核心指标与缺口诊断**：
> - **55nm ASIC (`ICS55 H7CR`)**：总面积 **`1.7956 mm²`**（目标 `≤ 1.50 mm²`，超标 `+0.2956 mm²`），其中 18 颗 `1RW` SRAM 固定占 `0.7848 mm²`，**逻辑面积高达 `1.0108 mm²`**（`60,586` DFFs + `39,049` `MUX2`）；`ss_cworst` 频率 `194.2 MHz`（逻辑关键路径 `198.1 MHz` 全集中于 `Aux SRAM -> Epilogue`）。
> - **FPGA (`xczu3eg`)**：`165.1 MHz`（`166.7 MHz` 约束下 WNS `-0.056 ns`，8 条违例），LUT `47,813` (`67.76%`)，FF `41,782` (`29.61%`)。
> - **甜点区 GEMM (`M=32, K=512, N=3840`)**：实测 `626.6 MACs/cyc`（**`61.2%` 峰值**）；`load_busy` 仅 `38.8%`，但 `comp_stall` 高达 **`33.0%` (`33,157 cyc`)**，根因在于 `Store` 逐行排空等待 `B` 响应与 `DMA` 写通道串行存储转发（单 tile 写回 `~3,400 cyc` > 计算 `2,048 cyc`）。
> - **Qwen3-Nano Prefill (`45 tokens`)**：实测 `259.6 MACs/cyc`（**`25.3%` 峰值**），`load_busy = 56.8%`、`comp_stall = 48.5%`，受制于 Store 反压、DMA 读通道无 Outstanding 流水、32 深队列迫使分段 `OP_FINISH` 排空及全局固定 `M=20` 分块碎片。

---

## 第一章：v3 微架构 PPA 瘦身与吞吐性能优化计划（优先实施）

本章所有优化**保持现有编程模型与算术契约不变**，分为 **1.1 面积与时序收敛（`v3.1-ppa`）** 与 **1.2 传输与流水线去气泡（`v3.2-perf`）** 两个子阶段逐项审阅实施。

### 1.1 零吞吐损失的微架构瘦身与时序拔刺（目标：55nm 总面积 `1.80 → ~1.40 mm²`，FPGA `185~200 MHz`）

- [ ] **P1.1 `Compute` 尾端累加通路瘦身：8 路 `II=2` 时分复用（保留结果 FIFO）**
  - **涉及文件**：`rtl/q1_compute_engine.sv`、`rtl/q1_ufp32_add_pipe.sv`
  - **问题根因**：
    1. `q1_core_array` 严格以 **`II=2`**（每 2 拍最多输出 1 笔 16 路结果）锁步运行，`Acc SRAM` 也按偶拍读、奇拍写（每 2 拍写 1 次）交替工作，但 `u_acc_add` 却例化了 **16 路并行** 5 级 `uFP32` 加法器（FPGA 占 `5,571 LUT / 3,424 FF`），每拍有一半加法器闲置；
    2. 为缓冲极窄矩阵下的同地址 `Acc` 读写冲突，例化了 `8×525b` 的 `u_res_fifo`（`4,211` DFFs + `8:1 × 525b` 读 MUX）及 `u_meta_fifo`、`acc_head_q`。
  - **改进方案**：
    1. 将 `u_acc_add` 缩减为 **8 路 `uFP32` 加法流水线（`II=2`）**：偶拍送入低 8 路结果与 `acc_rdata[255:0]`，奇拍送入高 8 路结果与 `acc_rdata[511:256]`，出口锁存前半拍拼回 `512b` 在写时隙落盘；
    2. 保留 `u_res_fifo` 作为阵列无反压结果口与 Acc RAW 冲突之间的弹性缓冲；其深度不能仅凭 4 项发射地址表安全删除，需另行证明所有合法停顿下的最大在途结果数。
  - **已验证子项（P1.1a）**：8 路加法器按低/高 8 路分两拍处理，保留 `u_res_fifo` 和原 RAW 冲突控制；远程 v3 软件测试（包括 `M=4,K=256,N=128` 多 K 累加及甜点区 GEMM）通过，甜点区仍为 `100,407 cyc / 626.6 MACs/cyc`。55nm 逻辑面积从 `1.0108` 降至 `0.9785 mm²`（`-0.0323 mm²`），DFF 减少 `2,441`；SS Fmax 仍为 `194.2 MHz`，瓶颈依然是 Aux SRAM → Epilogue。详见 [BENCHMARKS.md](BENCHMARKS.md)。
  - **后续约束**：不采用仅 4 项发射地址表就删除结果 FIFO 的方案；阵列结果口没有 `ready`，FIFO 是阵列与带 RAW 冲突累加端之间的弹性缓冲。若后续要减小 FIFO，先证明所有合法冲突和停顿下的最大在途结果数。

- [x] **P1.2 `q1_core_array` 输入级重复锁存去重与 `shadow_row` 串行移位装填**
  - **涉及文件**：`rtl/q1_core_array.sv`、`rtl/q1_compute_engine.sv`
  - **问题根因**：
    1. 外层 `q1_compute_engine` 已有 `act_row_data_q`（`4,096` DFFs）和 `u_wgt_fifo`（`2×576b`），但 `q1_core_array` 在 `issue_lo` 时又额外锁存了 `act_hi_q`（`2,048` DFFs）和 `wgt_group_q`（`576` DFFs）；
    2. `shadow_row_data_q`（`4,096` DFFs）采用随机切片下标 `(row*1024 + slice*128) +: 128` 写入，综合出 32 路 128-bit 地址译码写使能与多路器。
  - **改进方案**：
    1. 将 `u_wgt_fifo` 出队时机与行尾 `do_shadow_swap` 切换时机从 `issue_lo` 推迟 1 拍至 **`issue_hi`**，使外层 `act_row_data_q` 与 `wgt_fifo_out_data` 在低/高半拍期间天然保持稳定，**直接删除 `act_hi_q` 与 `wgt_group_q`（2,624 DFFs）**；
    2. 利用 `Act` 预取按 `slice = 0..7` 严格顺序读取的特性，将 `shadow_row_data_q` 改为 **4 行 × 8 级 × 128-bit 串行移位寄存器**，仅保留 4 根行移位使能线。
  - **实施结果**：权重 FIFO 在高半拍完成后出队，并在预取容量计算中提前计入该出队；行组交换延迟到高半拍采样完成后。`shadow_row_data_q` 按行使能、按 slice 顺序移位装填。
  - **验证与实测收益**：软后端、v3 远程软件与错误/软复位回归均通过；甜点区维持 `100,407 cyc / 626.6 MACs/cyc`。相对 P1.1a，55nm 减少 `2,504 DFFs`、`11,374` 个标准单元，逻辑面积减少 `0.0290 mm²`；SS Fmax 仍为 `194.2 MHz`。详见 [BENCHMARKS.md](BENCHMARKS.md)。

- [ ] **P1.3 `Epilogue` 窄浮点化（`uFP24`）+ 推迟 `Aux` 融合读取**
  - **涉及文件**：`rtl/q1_epilogue_pipe.sv`、`rtl/q1_store_engine.sv`、`rtl/q1_fp_math.sv`
  - **问题根因**：
    1. `Epilogue` 出口仅为 `BF16`（7-bit 尾数），但当前实现了全套 32-bit `uFP32`（每路 3 个 5 级加法器 + 3 个 3 级乘法器，且同时例化了 `u_fuse_add` 和 `u_fuse_mul`），总流水深达 **28 级**，独占 **`8,382` DFFs**；
    2. `in_aux_bf16`（64-bit）在第 0 级就与 `Acc` 同拍读入，用移位寄存器空转跨过前 **20 级** 才在 `FUSE` 段使用，仅 `affine_meta_q + act_meta_q` 就消耗 `~1,380` DFFs。
  - **实施状态**：
    1. **已完成 P1.3a 窄浮点算术**：Epilogue 的 Scale、Bias、PWL 和 Fuse 运算改用 `uFP24 (1s + 8e + 15m)`；加法/乘法保持原流水级数和 FTZ/RTZ/饱和行为。BF16 输出仍按既有 RNE 转换。不能据格式位宽单独保证多级运算最终误差 `<0.5 ULP`，以端到端误差测试为准。
    2. **待做 Aux 延迟读取**：仍由 `Store` 在流入口读取并将 Aux 元数据贯穿流水；待单独核对 SRAM 读时序、反压与行边界后再实施。
  - **P1.3a 验证与实测收益**：v3 simple smoke（含新增 PWL + FUSE_MUL 场景）、软后端、v3 远程软件测试和错误/复位回归均通过；Qwen3-v3 21-token Prefill 与 3-token Decode 均通过。相对 P1.2，55nm 减少 `1,404 DFFs`，逻辑面积减少 `0.0126 mm²`；SS 有效 Fmax 仍为 `194.2 MHz`。详见 [BENCHMARKS.md](BENCHMARKS.md)。

- [ ] **P1.4 `Store` 引擎缓存借用空闲 `Aux SRAM` 高地址区与奇拍时隙**
  - **涉及文件**：`rtl/q1_store_engine.sv`、`rtl/q1_core_top.sv`
  - **问题根因**：`q1_store_engine` 用纯 DFF 维护 `scale_cache`、`bias_cache`、`q8_bf16_buf` 三组 `128×16b` 随机访问寄存器组（共 `6,144` DFFs + 巨型 `128:1` 读 MUX），而 `Aux SRAM`（`1024×128b`）仅使用了地址 `0..543`，地址 `544..1023`（`7.5 KiB`）完全闲置，且流式阶段 `Aux SRAM` 最多每 2 拍（偶拍）才读 1 次 `aux_mat`。
  - **改进方案**：
    1. **`Q8_G128` 缓冲迁入 `Aux SRAM[544..559]`**：在 `S_ROW_STREAM` 期间每 2 拍拼齐 `8×BF16 (128b)`，利用 `Aux SRAM` 空闲的**奇拍**写入 `544 + grp[4:1]`（与偶拍读 `aux_mat` 天然无冲突）；在 `S_Q8_EMIT` 阶段每拍顺序读出 `128b` 直接量化打包为 8 字节，**彻底删除 `q8_bf16_buf`（`2,048` DFFs + 8 路 `128:1` MUX）**；
    2. 将保留的通道参数缓存改为 `16×128b` 字级顺序循环读取（消除逐元素译码），并评估将 `scale` 或 `bias` 之一直接由 `Aux SRAM` 奇拍流式供给以再省 `2,048` DFFs。
  - **预期收益**：节省 **`2,048 ~ 4,096 DFFs` + 大量多路选择逻辑（55nm 约 `-0.05 ~ -0.07 mm²`）**。

- [ ] **P1.5 三条指令 FIFO 有效位宽裁剪与深度优化（`32 → 16`）**
  - **涉及文件**：`rtl/q1_fetch_unit.sv`、`rtl/q1_core_top.sv`、`rtl/q1_sync_fifo.sv`（若改深度同步更新 `sw/isa/v3/`）
  - **问题根因**：三条 `32×128b` 指令 FIFO 占 `8,656` DFFs（14.3%）及三棵 `32:1 × 128b` 组合读 MUX。其中 `OP_GEMM[127:50]` 共 **78 bit 全是保留位 0**，但因指令字来自外部 AXI 输入端口，综合器无法做常量优化，全部综合为真实寄存器。
  - **改进方案**：
    1. 在 `q1_fetch_unit` 完成 `check_insn_legal` 合法性检查后，按目标队列打包**紧凑有效载荷**入队（引擎出队侧还原）：`Comp FIFO` 仅存 **`50-bit`**（砍掉 61% 位宽），`Store FIFO` 存 **`~88-bit`**（去掉 `rsvd` 及对齐低零位），`Load FIFO` 存 **`~106-bit`**；
    2. 在完成 **P2.3**（前端防死锁取指）解除单段 32 条硬约束后，将 `INSN_FIFO_DEPTH` 从 `32` 缩减至 **`16`**（同步更新 `Q1_V3_FIFO_DEPTH`）。
  - **预期收益**：仅裁剪位宽即可省 `~2,500` DFFs；配合深度减半共节省 **`~6,400 DFFs` + 大量 `MUX2`（55nm 约 `-0.10 mm²`）**。

- [ ] **P1.6 `Aux / Acc SRAM` 读数据出口打拍隔离（消除 55nm Top-10 关键路径）**
  - **涉及文件**：`rtl/q1_core_top.sv`、`rtl/q1_store_engine.sv`
  - **问题根因**：55nm `ss_cworst` STA 报告中 **Top-10 关键路径全部为** `Aux SRAM Q[*] -> Bank MUX -> 高低半字 MUX -> u_epilogue_pipe`（`4.887 ns` / `198.1 MHz`）。
  - **改进方案**：参照 `Compute` 中 `act_capture_data_q` 的成功做法，在 `Store` 侧接收 `aux_rd_data` 与 `acc_rd_data` 入口处各插入 1 级**纯采样寄存器（Capture Flop）**，将 SRAM `Tck2q` 与下游多路选择及算术解包彻底切开。
  - **预期收益**：55nm 逻辑路径 Fmax 提升至 **`>230 MHz`**（为后端 CTS 与绕线留足余量）；FPGA (`xczu3eg`) 消除 `-0.056 ns` 违例并可提频至 **`185 ~ 200 MHz`（直接贡献 `+12% ~ +21%` 实测算力）**。

---

### 1.2 传输与流水线去气泡优化（目标：甜点区 `61.2% → 94%+`，Qwen3 Prefill 提速 `1.7× ~ 2.2×`）

- [ ] **P2.1 `Store` 引擎跨行连续流式化 + 行连续写合并 + 在途 `B` 响应计数**
  - **涉及文件**：`rtl/q1_store_engine.sv`
  - **问题根因**：当前 `OP_STORE` 按 `m = 0..M-1` 逐行串行执行 `S_ROW_CMD -> S_ROW_STREAM -> S_ROW_WAIT_B`。每行都要重新填满并排空 `epilogue_pipe`（浪费 `31 × 管线深度` 拍），且每行必须等外部 AXI `BVALID` 返回后才启动下一行 `Acc SRAM` 读取，导致 `M=32, N=128` 写回耗时 **`~3,400` 拍**（远超 `Compute` 的 `2,048` 拍），成为甜点区 `33.0% comp_stall` 的头号元凶。
  - **改进方案**：
    1. **跨行不断流喂数**：`Acc SRAM` 读指针跨行连续以 `II=1` 推进（`row_idx = 0..M-1` 无缝衔接进 `epilogue_pipe`），整条 `OP_STORE` 仅经历 **1 次**管线填充与排空；
    2. **连续步长自动合并（Coalescing）**：当目的地址行连续（如 `BF16` 且 `cols_n % 4 == 0` 且 `eff_row_stride == 2*cols_n`，或 `Q8_G128` 且 `eff_row_stride == 136`）时，直接合并发起 **1 条长度为 `M × row_beats` 的长 DMA 写命令**；
    3. **非连续步长异步收 `B`**：2D 跨步写时，行命令独立连续下发，用 `outstanding_wr_cnt` 计数 `wr_cmd_fire` 与 `wr_done`，仅在最后一行发完后统一等待 `outstanding_wr_cnt == 0` 再退休发信号量（严格保持 `SPEC.md §4.4` 写完成可见性契约）。
  - **预期收益**：消除每 N-tile 上千拍管线重排空与逐行握手等待。

- [ ] **P2.2 `q1_soc_dma` 写通道流式环形缓冲 + 读通道 4-Outstanding `AR` 流水**
  - **涉及文件**：`rtl/q1_soc_dma.sv`、`rtl/q1_load_engine.sv`
  - **问题根因**：
    1. **写通道串行存储转发**：`WR_FILL` 必须攒够 32 拍后才进 `WR_SEND` 发 `AW/W`，发完又进 `WR_B` 干等 `BVALID`，期间 `store_wr_data_ready = 0` 反压 `Store` 停摆，有效写带宽利用率不足 40%；
    2. **读通道零 Outstanding**：`MAX_RD_OUTSTANDING = 4` 参数未实际生效，`rd_state` 必须等当前突发 `RLAST` 结束才发下一笔 `ARVALID`。在 2D 按行加载激活/残差、4KiB 切分及真实 FPGA DDR4（`AR->R` 延迟 25~40 拍）下产生密集总线空泡。
  - **改进方案**：
    1. **写通道流式化**：将 `wr_buf` 升级为 `64×72b`（双子突发容量）环形流式 FIFO，解耦 `Core->FIFO` 写入、`AW` 发送、`W` 发送与 `B` 响应收集（支持最多 4 笔在途子突发 `B` 计数）；`BF16` 连续流在凑齐子突发（或满足无断流条件时提前发 `AW`）同时后台继续接收下一子突发；
    2. **读通道 4-Outstanding `AR`**：解耦 `AR` 地址切分发送与 `R` 数据接收，通过 4 项 `{is_fetch, is_cmd_last}` 保序小队列跟踪在途读突发；同步优化 `q1_load_engine` 在 2D 循环内提前压入下一行读命令。
  - **预期收益**：单 tile (`32×128 BF16`) 写回降至 **`~1,060` 拍**（完全被 `Compute` 的 `2,048` 拍双缓冲隐藏），**`test_sweetspot_gemm_perf` 利用率预计从 `61.2%` 跃升至 `94%+`**；大幅降低 Qwen3 Prefill 与 FPGA 板级实测的 DDR 延迟气泡。

- [ ] **P2.3 `Fetch` 队列余量感知取指防死锁（解除单段 ≤32 条指令与段间 `OP_FINISH` 全排空）**
  - **涉及文件**：`rtl/q1_fetch_unit.sv`、`rtl/q1_core_top.sv`、`sw/isa/v3/q1-v3-verify.c`、`sw/model/qwen3/q1v3/q1-qwen3-q1v3.c`
  - **问题根因**：`q1_fetch_unit` 每次固定请求最多 16 条指令（32 拍），若中途某条指令在 `F_DISPATCH` 因目标 FIFO 满而阻塞，`fetch_rd_data_ready` 拉低会**直接堵死与 `Load` 共享的 AXI `R` 通道**导致死锁；为此软件被迫限制每次 `LAUNCH` 每队列不超过 32 条指令，段末插入 `OP_FINISH` 将全流水线排空再由 CPU 重新提交。
  - **改进方案**：
    1. 将三条指令 FIFO 的剩余空位数 `lf_free / cf_free / sf_free` 反馈给 `q1_fetch_unit`，令每次发起的 Fetch DMA 突发指令条数 `chunk_insns <= min(CHUNK_MAX, lf_free, cf_free, sf_free)`（仅当 `min_free > 0` 时发取指请求），**从硬件机制上保证任何已发出的 Fetch AXI 读突发 100% 可无阻塞入队，绝不卡死共享 AXI `R` 通道**；
    2. 升级 `q1-v3-verify.c` 前进性检查器支持任意长度无环指令流验证，并在 `q1-qwen3-q1v3.c` 中将同层连续算子（如完整 `Q+K+V`、完整 `Gate+Up+Down`、完整 `lm_head` 50 个 N-tile）合并为**单次 `LAUNCH`** 执行。
  - **预期收益**：彻底消除大算子内部的多段管线排空气泡与 CPU MMIO 往返开销。

- [ ] **P2.4 推理包调度优化与细粒度性能计数器补充**
  - **涉及文件**：`sw/model/qwen3/q1v3/q1-qwen3-q1v3.c`、`rtl/q1_soc_ctrl.sv`
  - **改进方案**：
    1. **按算子 `K` 维自适应 `M-tile`**：解除全模型统一绑定 `M=20` 的限制——对 `K=256 (2 tiles)` 的 `QKV / O / Gate / Up` 采用 **`M=32`** 常驻 `Act Bank 0`（如 45 tokens 切成 `32+13` 两段而非 `20+20+5` 三段），仅在 `K=768 (6 tiles)` 的 `down_proj` 切为 `M=20`，减少 1/3 权重重读与尾块行浪费；
    2. **融合 `Gate + Up` 共享常驻激活**：扩展 `emit_fused_shared_act` 支持每个子投影独立配置 `act_mode` 与 `out_fmt`，令 `w_gate (PWL SiLU -> BF16)` 与 `w_up (NONE -> Q8_G128)` 共享单次 `ffn_norm` 激活加载；
    3. **新增 Store 剖析计数器（可选）**：在 `q1_soc_ctrl` 增加 `PERF_STORE_BUSY`（`0x30`）与 `PERF_COMP_STALL_S2C`（区分等 `Load` 还是等 `Store`），使瓶颈定位完全透明。

---

## 第二章：架构扩展一 —— 基于 `q1_g128` (`{-1, +1}`) 底座的 `W1~W8` 位平面扩展算法规范

> **定位**：在不改动底层二值点积加法树核心结构的前提下，以 `< 0.005 mm²` 硬件增量赋予 `hw/v3` **静态混合精度（`W2/W4/W8`，如高精度 `lm_head` / 视觉首尾层）** 与 **动态量化 KV-Cache Attention 内积（$QK^T, PV$）** 能力。

### 2.1 硬件基准前提

* **核心计算单元**：`4×4` 微阵列（16 个 `II=2` 的 64 路点积树，等效 8 棵并行 `128` 输入加法树，峰值 `1024 MAC/cycle`）。
* **`q1_g128` 权重编码（情况 B）**：单比特双极性对称编码，每 `128` 个比特共享 1 个浮点缩放因子 $S$：
  * 比特 `1` $\mapsto +1$（激活值取正 $+q_i$）
  * 比特 `0` $\mapsto -1$（激活值取负 $-q_i$）
  * 单组硬件原始计算式（$\tilde{w}_i \in \{-1, +1\}$）：
    $$Y_{\text{group}} = S \cdot \sum_{i=0}^{127} \tilde{w}_i \cdot q_i$$
* **激活输入格式**：`BF16`、`Q8_G128` 或对称范围 `INT8`（$q_i \in [-127, +127]$，跳过 `-128`）。

---

### 2.2 核心数学推导：高比特向量的 `{-1, +1}` 位平面展开

目标：在不修改底层加法树的前提下，计算 128 维激活向量 $\mathbf{q}$ 与任意 $B$-bit（$B \in \{2, 4, 8\}$）向量 $\mathbf{x}$（静态高比特权重或动态 Attention $K/V$ 向量）的内积 $\sum_{i=0}^{127} q_i x_i$。

#### 方案 A：原生对称半整数量化（Mid-Rise，零偏置项，强烈推荐）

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
  1. **推荐**：若该动态 `INT8` 由本加速器写出时顺手量化，直接在量化舍入时采用方案 A 的阈值（减 `0.5 LSB`），即可彻底省去修正项；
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

### 2.4 弹性精度档位与 `hw/v3` 落地方案清单

#### 精度-吞吐率映射表

| 模式 | 位平面组数 $B$ | 各平面 Scale 倍率 | 等效吞吐率 | 典型应用场景 |
| :--- | :---: | :--- | :---: | :--- |
| **`W1_g128`** | 1 | $[1.0s]$ | **`1024 MAC/cycle`** | LLM / ViT 线性层与大卷积主干 |
| **`W2_g128`** | 2 | $[1.0s,\ 0.5s]$ | **`512 MAC/cycle`** | 对 1-bit 较敏感的过渡投影层 |
| **`W4_g128`** | 4 | $[4s,\ 2s,\ 1s,\ 0.5s]$ | **`256 MAC/cycle`** | `lm_head`、ViT/CNN 分类头、轻量 KV-Cache ($QK^T, PV$) |
| **`W8_g128`** | 8 | $[64s,\ 32s, \dots, 1s,\ 0.5s]$ | **`128 MAC/cycle`** | 首层 Embedding / RGB Patch Embed、高精度 KV-Cache |

#### `hw/v3` 分步实施清单（预计硬件增量 `< 0.005 mm²`）

- [ ] **E1.1 零 RTL 改动的静态混合精度验证（利用现有 `act_k_stride = 0`）**
  - **机制**：现有 `q1_fetch_unit` 与 `q1_compute_engine` 已原生允许 `OP_GEMM` 配置 `act_k_stride = 0`！只需将静态 `W2`（`k_groups=2`）或 `W4`（`k_groups=4`）同一 K 组的 $B$ 个位平面打包进 `Wgt Bank` 连续 `slot 0..B-1`，发射 `OP_GEMM(k_groups=B, act_slot_base=kt*M, act_k_stride=0)`，硬件会自动复用同一组激活与 $B$ 个位平面相乘并归约至同一 `Acc` 地址（`W8` 分两次 `k_groups=4` 累加即可）。
  - **任务**：在 `sw/` 与 GGUF 工具链中打通 `W2_G128 / W4_G128` 离线打包，优先在 Qwen3 `lm_head` 上对比困惑度（PPL）与吞吐收益。

- [ ] **E1.2 原生位平面硬件循环模式（省去 `act_k_stride=0` 下的重复激活影子预取）**
  - **机制**：当 `act_k_stride == 0` 时，现有 `q1_compute_engine` 在 `kt` 切换时仍会重新从 `Act SRAM` 预取相同的激活。在 `OP_GEMM` 保留位定义 `bitplane_mode`（或在检测到 `act_k_stride == 0 && num_row_grps == 1` 时锁住活跃行免重取），进一步降低 `Act SRAM` 动态翻转功耗并消除窄 `N` 下的切轮等待。

- [ ] **E1.3 动态 Attention 在线 KV-Cache 位转置写出（`Store` 出口 `8×8` 流式转置器）**
  - **机制**：在 `q1_store_engine` 量化写出通路上增加方案 A（Mid-Rise 半整数阈值）与 `8×8 bit`（64 个 DFF 交叉连线）流式位转置器，扩展 `out_fmt` 支持 `Q4_BP_G128 / Q8_BP_G128`，将投影生成的 $K$（以及按块转置后的 $V$）直接以 `q1_g128` 位平面格式落盘至 KV-Cache，从而直接复用 `4×4` 主阵列加速长序列 $QK^T$ 与 $PV$。

---

## 第三章：架构扩展二 —— 片上流式归约算子融合（消除层间 CPU 回退）

- [ ] **E2.1 `Store` 出口流式 `RMSNorm -> Q8_G128` 融合（适配 `C ≤ 128/256` 轻量模型与分块归约）**
  - **痛点**：目前 Qwen3 每层两次 `RMSNorm` 需将残差和写回 DDR、由 CPU 计算均方根并量化为 `Q8_G128` 后再供下一层 `OP_LOAD(ACT)` 读取。
  - **设计构想**：
    1. 复用 `Store` 在 `FUSE_ADD`（残差相加）后的流式结果，顺路在行扫描期间用单组简化浮点乘加器累加行平方和 $\sum_{i=0}^{C-1} x_i^2$，同时将行数据暂存于空闲的 `Aux SRAM` 高地址草稿区（`C ≤ 2048` 均放得下）；
    2. 行尾乘以常数 `1/C`（经指令参数或 `Aux` 传入）并加上 $\epsilon$，复用片上常驻 **66 项 `PWL LUT`（或小型专用指数折半 + 16 项 `rsqrt` 查表 + 1 步牛顿迭代）** 求得 $\text{rms}^{-1}$；
    3. 从草稿区顺序读回该行，乘以 $\text{rms}^{-1} \cdot \gamma_i$（$\gamma_i$ 直接存放在 `Aux SRAM` 现有的 `scale` 区），同步求 `max_abs` 并直接按 **`Q8_G128`** 格式写回 DDR（甚至在 `M ≤ 32` 时可选回环直写片上空闲 `Act Bank`），彻底消除 Transformer 层间主干的 CPU 介入。
