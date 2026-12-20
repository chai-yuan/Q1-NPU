# Q1-NPU v4 RTL

从 [Core 顶层](rtl/q1_core_top.sv) 和 [公共类型](rtl/q1_pkg.sv) 查看接口。24 个模块已接入 [SoC 顶层](rtl/q1_soc_top.sv)。[编码说明](ENCODING.md) 记录宏指令、微码、张量布局和 MMIO，[量化格式规范](QUANT_FORMATS.md) 汇总全部权重/激活量化格式、合法分组矩阵、存储排布与码本配置。

[GEMM 性能报告](reports/2026-12-17-51e37a1-gemm.md) 汇总 Prefill 和 Decode 的仿真结果、分块建议与复测命令。
[P1 提频报告](reports/2026-12-20-ecbbd92-timing.md) 对比 P0 基线与 P1 的 55 nm 综合结果、流水时序和软件兼容性。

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
| 主指令 | [宏指令](ENCODING.md#宏指令)使用 10 位公共头。`SYNC` 用 `[11:10]` 选队列，`FINISH` 是全局尾栅栏。载荷按 `q1_pkg` 的打包类型解释 |
| 前端 | 四队列各 16 项，配置指令同队列保序。`min_free` 包括宽立即数所需的空间 |
| Compute | 4×4 阵列，64 路单路三值点积（无 `split32`），原生支持 `G128/G64` 与 `W_4B G32` 半路掩码兼容，W8 采用六轮。发射前预约 Acc，单拍返回 |
| Wgt SRAM | 2 区乒乓，每区 8 KiB Data (`4×128×128b`) + 1 KiB Scale (`64×128b`)，全 2 的幂位宽、零齿轮箱 |
| VPU | 单发射、8 路。IMEM 容纳 128 条 16b 微指令，装填时硬件附加 17b 预译码。PWL 由 Load 广播装填。Q8 数据与头部可分时写 |
| VSP | 4 Bank，每 Bank 暂用 512 字，深度集中在 `q1_pkg.sv`。Store 只读取 VSP |
| DMA | Core 每拍 16 B，地址与行起点按 16 B 对齐。命令长度按实际拍数编码。外部 AXI4 数据位宽默认 128 位，设置 `C_M_AXI_GMEM_DATA_WIDTH=64` 可切换到 64 位 |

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
| `rtl/plat/` | SRAM、FIFO 和小型 RAM 原语，以及统一的编译目标检查 |

## 统一时序约定

- 核内统一使用上升沿和同步高有效复位。除复位和中止外，带 `ready` 的通道在 `valid && ready` 时传输，受阻时保持载荷。无 `ready` 的事件由接收端当拍采样。
- Core 地址都是相对于 `data_base_addr` 的字节偏移。DMA 负责加基址、总线位宽转换、
  4 KiB 切分和 AXI 事务。
- Core 数据拍固定为 128 bit，外部 AXI 可以是 64 bit 或 128 bit。
- SRAM 数据不复位。Wgt、Act 在请求后第 1 拍返回，Acc、VSP 加出口采样后第 2 拍返回。读者自行对齐有效位。Bank 冲突由调度规避，存储口不提供反压。
- Compute 从归约末拍发射到 `product_valid` 固定为 `DOT_LATENCY=5` 拍：阵列按行、列共享入口寄存级（1 拍），内部 `q1_core_dot` 固定运算 4 拍。
- VPU 顺序发射，普通向量算术固定 4 拍返回，独立指令可逐拍发射。VLD 固定 2 拍返回。硬件预约唯一的向量写回口，自动处理读写相关和写回冲突；仅前递已完成规格化的 ALU 写回结果。归约、标量算术及 SFU 等待在途向量写回完成后独占执行。
- 数据通路只清有效位。复位、中止和错误清理控制状态、未退休请求和信号量。
- `retire` 只表示本地结果已完成。Store 还必须等 DMA 对该指令的全部 `B` 响应成功。
- `abort` 后不再产生新的退休、信号量发布或写使能。已经呈递给 AXI 的事务必须排空，
  DMA 空闲后才允许 Core 复位。

## 平台目标与位宽检查

编译时将 `rtl/plat/q1_plat_check.sv` 与原语一起读入。以下目标必须且只能指定一个，漏选或多选都会在展开时直接报错。

- `TARGET_SIM` 使用完整行为模型，1RW SRAM 同步读延迟为 1 拍。
- `TARGET_ASIC_STUB` 用单寄存器替代每个 1RW SRAM，仅用于评估纯逻辑面积与时序。FIFO 和小型 RAM 保留完整功能。
- `TARGET_ASIC` 直接例化 ICS55 同步 1RW 整字写宏（`*_m4_ww`）。默认配置为 Act `2×1024×128` + `2×128×33`、Wgt `8×128×128` + `2×64×128`、Acc `8×256×96`、VSP `4×512×128`、IMEM `1×128×33` 和 PWL `8×256×32`，共 35 颗。`VSP_DEPTH=256` 时改用 `4×256×128`。
- `TARGET_FPGA` 显式例化 Xilinx `xpm_memory_spram`（`DEPTH<=128` 映射 distributed LUTRAM，其余映射 block RAM），`READ_LATENCY_A=1`。

在仓库根目录运行 `make -C hw/sta HW=v4`，默认按 [sta.mk](sta.mk) 从 `hw/icsprout55-pdk/IP/SRAM/` 读取宏接口及对应工艺角的 Liberty。仅评估逻辑时追加 `SRAM_MODE=stub`。

在 `hw/v4/` 下用 Verilator 检查默认的 128 位配置和显式指定的 64 位配置。

```sh
for target in TARGET_SIM TARGET_ASIC_STUB; do
    for width in 128 64; do
        verilator --lint-only -D"$target" -Wno-SYMRSVDWORD --top-module q1_soc_top \
            -GC_M_AXI_GMEM_DATA_WIDTH="$width" rtl/q1_pkg.sv $(find rtl -name '*.sv' ! -name q1_pkg.sv)
    done
done
```

