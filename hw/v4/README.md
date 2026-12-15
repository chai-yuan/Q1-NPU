# Q1-NPU v4 设计框架

建议先看 [架构审阅](REVIEW.md)，再对照 [Core 顶层](rtl/q1_core_top.sv) 和 [公共类型](rtl/q1_pkg.sv) 看接口。24 个模块均只有功能注释、参数和端口声明，无内部连线、实例或行为逻辑。

## 总体数据流

```text
控制    Ctrl → Fetch → Dispatch ┬→ Load
                               ├→ Compute
                               ├→ VPU
                               └→ Store

数据    DMA → Load ┬→ Wgt ─┐
                   ├→ Act ─┴→ Compute ⇄ Acc → VPU ┬→ Act
                   ├→ VSP ──────────────────→ VPU └→ VSP → Store → DMA
                   └→ PWL ──────────────────→ VPU
```

图中各处 VPU 指同一个引擎。主数据流和控制流通过三类接口交接。

- `insn_t` 和 `engine_status_t` 负责指令和退休。Dispatch 统一检查依赖并在发射时消费令牌，引擎完成后带回对应的发布掩码
- `rd_req_t`、`rd_rsp_t`、`wr_req_t`、`wr_rsp_t` 负责外部搬运
- `*_wr_t`、`*_rd_t` 和 `acc_port_t` 负责固定延迟的片上访问

例如 Decode 可先让 Compute 读 Act0 和 Wgt0，写 Acc0。Compute 退休后，VPU 读 Acc0，量化写 Act1。数据和 scale 全部落定后，VPU 退休，下一条 Compute 才能读 Act1。若结果要写回 DDR，则由 VPU 写 VSP，Store 接手该 Bank 直至全部写响应成功。

## 接口暂定值

| 议题 | 本版约定 |
| --- | --- |
| 主指令 | 沿用 [ISA 草稿](ISA_CTRL_DRAFT.md) 的 10 位头。`SYNC` 用 `[11:10]` 选队列，`FINISH` 是全局尾栅栏。其余载荷保留原始位串，片内结构不规定外部位序 |
| 前端 | 四队列各 16 项，配置指令同队列保序。`min_free` 包括宽立即数所需的空间 |
| Compute | 4×4 阵列，64 路三值点积，W8 采用六轮。发射前预约 Acc，按序返回 |
| VPU | 单发射、8 路、128×16b IMEM。PWL 由 Load 装填。Q8 数据与头部可分时写 |
| VSP | 4 Bank，每 Bank 暂用 512 字，深度集中在 `q1_pkg.sv`。Store 只读取 VSP |
| DMA | Core 每拍 16 B，地址与行起点按 16 B 对齐。命令长度按实际拍数编码。外部默认 64b，可切换 128b |

## 目录

| 路径 | 内容 |
| --- | --- |
| `rtl/q1_pkg.sv` | 公共数据类型、指令、DMA、存储和 VPU 接口 |
| `rtl/q1_core_top.sv` | 协议无关核心边界 |
| `rtl/q1_fetch_unit.sv`、`q1_dispatch.sv` | 取指、分发、队列和信号量边界 |
| `rtl/q1_load_engine.sv`、`q1_compute_engine.sv`、`q1_vpu_engine.sv`、`q1_store_engine.sv` | 四个执行引擎 |
| `rtl/q1_*_mem.sv` | Wgt、Act、Acc、VSP 物理存储边界 |
| `rtl/q1_core_array.sv`、`q1_weight_decode.sv`、`q1_core_dot.sv`、`q1_accumulate.sv` | 列译码、三值阵列和 Acc 写回边界 |
| `rtl/q1_vpu_*.sv` | VPU 控制、算术和访存边界 |
| `rtl/q1_soc_*.sv` | AXI 壳层、控制和 DMA 边界 |
| `rtl/plat/` | SRAM、FIFO 和小型 RAM 的平台原语边界 |

## 统一时序约定

- 核内统一使用上升沿和同步高有效复位。除复位和中止外，带 `ready` 的通道在 `valid && ready` 时传输，受阻时保持载荷。无 `ready` 的事件由接收端当拍采样。
- Core 地址都是相对于 `data_base_addr` 的字节偏移。DMA 负责加基址、总线位宽转换、
  4 KiB 切分和 AXI 事务。
- Core 数据拍固定为 128 bit，外部 AXI 可以是 64 bit 或 128 bit。
- SRAM 数据不复位。Wgt、Act 在请求后第 1 拍返回，Acc、VSP 加出口采样后第 2 拍返回。读者自行对齐有效位。Bank 冲突由调度规避，存储口不提供反压。
- 数据通路只清有效位。复位、中止和错误清理控制状态、未退休请求和信号量。
- `retire` 只表示本地结果已完成。Store 还必须等 DMA 对该指令的全部 `B` 响应成功。
- `abort` 后不再产生新的退休、信号量发布或写使能。已经呈递给 AXI 的事务必须排空，
  DMA 空闲后才允许 Core 复位。

## 接口检查

从 `hw/v4/` 运行，先读包文件。该检查覆盖声明和类型。功能、时序及面积需待实现后验证。

```sh
verilator --lint-only -Wno-MULTITOP rtl/q1_pkg.sv $(find rtl -name '*.sv' ! -name q1_pkg.sv)
```

