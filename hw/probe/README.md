# Q1-Probe：平台接入、AXI4 带宽/延迟剖析与板级自检探针核 (`hw/probe/`)

`hw/probe/` 是一个**独立于具体 NPU 代际（`v2/v3/v4`）**的轻量级验证与测绘核（~1K LUT，无片上 SRAM 宏），专门用于：

1. **新平台快速 Bring-up**（Zynq MPSoC、大型 FPGA 板卡、ASIC 后端流程验证）：综合与生成比特流耗时极短，用来快速打通时钟/复位、AXI4-Lite MMIO、AXI4 Full DMA、Linux UIO/CMA 驱动与中断链路；
2. **真实内存子系统测绘**：实测目标板卡 DDR4 的有效读写带宽、`AR -> 首拍 R` 首字延迟、`WLAST -> B` 写响应延迟、不同突发长度 / Outstanding 深度与 `ARCACHE/AWCACHE`（HP vs HPC）下的实际表现，并将实测延迟参数反哺至 Verilator 仿真内存模型；
3. **一键无缝替换**：对外端口签名与 [`hw/v3/rtl/q1_soc_top.sv`](../v3/rtl/q1_soc_top.sv) **100% 一致**，在 Vivado Block Design 中验证通过后，直接将内部例化文件切换为 `hw/v3/rtl/` 即可点亮 Q1-NPU v3。

---

## 目录结构

- [`rtl/q1_soc_top.sv`](rtl/q1_soc_top.sv)：探针核心 RTL（与 `v2`/`v3` 同顶层模块名与端口签名，默认 64-bit 数据位宽、参数化支持 `64/128-bit` 数据与 `32/40/64-bit` 地址）
- [`rtl/q1_probe_v_wrap.v`](rtl/q1_probe_v_wrap.v)：纯 Verilog-2001 Vivado Block Design 包装层（带 `X_INTERFACE_INFO` 属性，默认 40-bit 地址以覆盖 Zynq UltraScale+ 4GB DDR4，供无头 Vivado Tcl `create_bd_cell -type module` 直接引用）
- [`sta.mk`](sta.mk)：兼容 `hw/sta` 与 `hw/fpga` 流程的配置文件

---

## 运行模式（`CFG_MODE[1:0]`）

| 模式值 | 名称 | 功能说明 |
| :---: | :--- | :--- |
| `0` | `MODE_NOP` | 不发起 AXI 访存，立即置 `DONE` 并按 `IRQ_EN` 触发 `irq`（验证 MMIO / `CORE_ID` / 中断） |
| `1` | `MODE_READ` | 从 `DATA_BASE + SRC_OFFSET` 顺序读 `CFG_BEATS` 拍（支持 `1..8` Outstanding 与 4KiB 自动切分），计算 64-bit 校验和并统计 `AR -> 首拍 R` 延迟 |
| `2` | `MODE_WRITE` | 向 `DATA_BASE + DST_OFFSET` 顺序写确定性测试样式（种子取自 `SCRATCH`），计算 64-bit 校验和并统计 `WLAST -> B` 延迟（验证写带宽与 CPU Cache 一致性） |
| `3` | `MODE_COPY` | 从 `SRC_OFFSET` 经片上 64 深 FIFO 搬运至 `DST_OFFSET`（子突发自动限幅 `≤ 32` 拍以防 `AW` 饿死），同步输出 64-bit 校验和与读写双端延迟 |

> **确定性写样式（64-bit beat `idx = 0..CFG_BEATS-1`）**：
> - 低 32 位：`SCRATCH ^ idx`
> - 高 32 位：`~(SCRATCH + idx)`
>
> **64-bit 校验和递推**：`checksum = rotl64(checksum, 1) ^ word64`（初始值为 `0`）。

---

## 寄存器映射（`s_axi_control`，32-bit AXI4-Lite）

| 偏移 | 名称 | 属性 | 说明 |
| :---: | :--- | :---: | :--- |
| `0x00` | `CTRL_STATUS` | RW | `[0] LAUNCH` (W1P)、`[1] DONE` (RW1C)、`[2] BUSY` (RO)、`[3] ERROR` (RW1C)、`[4] SOFT_RESET` (W1P 安全排空)、`[8] IRQ_EN` |
| `0x04` | `CYCLE_CNT` | RW | `S_RUN` 期间总活跃周期数（`LAUNCH` 时自动清零） |
| `0x08` | `CFG_MODE` | RW | `[1:0] MODE`、`[15:8] BURST_LEN`（`0` 表示 `256` 拍）、`[19:16] MAX_OUTSTANDING`（`1..8`，`0` 视为 `1`） |
| `0x0C` | `CFG_BEATS` | RW | 总传输拍数（`MODE_READ/WRITE/COPY` 须 `> 0`） |
| `0x10` | `DATA_BASE_LO` | RW | 物理基址低 32 位 |
| `0x14` | `DATA_BASE_HI` | RW | 物理基址高 32 位 |
| `0x18` | `SCRATCH` | RW | 通用读写测试寄存器（同时作为 `MODE_WRITE` 样式种子） |
| `0x1C` | `ERR_CODE` | RO | `[0] CFG_ERR`（拍数为 0 或未按 beat 对齐）、`[2] AXI_RD_ERR`、`[3] AXI_WR_ERR`、`[4] BUSY_LAUNCH_ERR` |
| `0x20` | `CORE_ID` | RO | 固定魔数 `32'h5131_5052`（ASCII `"Q1PR"`） |
| `0x24` | `SRC_OFFSET` | RW | 源字节偏移（须按 beat 字节数对齐） |
| `0x28` | `DST_OFFSET` | RW | 目的字节偏移（须按 beat 字节数对齐） |
| `0x2C` | `AXI_ATTR` | RW | `[3:0] ARCACHE`（默认 `0x3`）、`[7:4] AWCACHE`（默认 `0x3`）、`[10:8] ARPROT`、`[14:12] AWPROT`、`[19:16] ARQOS`、`[23:20] AWQOS` |
| `0x30` | `CHECKSUM_LO` | RO | 64-bit 校验和低 32 位 |
| `0x34` | `CHECKSUM_HI` | RO | 64-bit 校验和高 32 位 |
| `0x38` | `AR_CNT` | RO | 已握手的 `AR` 突发笔数 |
| `0x3C` | `AW_CNT` | RO | 已握手的 `AW` 突发笔数 |
| `0x40` | `RD_FIRST_LAT_MIN` | RO | `AR` 握手到首拍 `R` 最小延迟（拍；无读时为 `0xFFFF_FFFF`） |
| `0x44` | `RD_FIRST_LAT_MAX` | RO | `AR` 握手到首拍 `R` 最大延迟（拍） |
| `0x48` | `RD_FIRST_LAT_SUM_LO` | RO | `AR -> 首拍 R` 延迟累加低 32 位（除以 `AR_CNT` 得平均延迟） |
| `0x4C` | `RD_FIRST_LAT_SUM_HI` | RO | `AR -> 首拍 R` 延迟累加高 32 位 |
| `0x50` | `WR_B_LAT_MIN` | RO | `WLAST` 握手到 `B` 响应最小延迟（拍；无写时为 `0xFFFF_FFFF`） |
| `0x54` | `WR_B_LAT_MAX` | RO | `WLAST` 握手到 `B` 响应最大延迟（拍） |
| `0x58` | `WR_B_LAT_SUM_LO` | RO | `WLAST -> B` 延迟累加低 32 位（除以 `AW_CNT` 得平均延迟） |
| `0x5C` | `WR_B_LAT_SUM_HI` | RO | `WLAST -> B` 延迟累加高 32 位 |
| `0x60` | `RD_STALL_CNT` | RO | `ARVALID && !ARREADY` 周期数 |
| `0x64` | `WR_STALL_CNT` | RO | `(AWVALID && !AWREADY) || (WVALID && !WREADY)` 周期数 |

---

## 快速验证命令

```sh
# 1. Verilator TCP 协同仿真全模式回归（NOP / READ / WRITE / COPY / 错误处理）
make -C hw/sim/remote_sim HW=probe test

# 2. 55nm ASIC 综合与 STA 评估（可用于快速验证 ASIC 工具链）
make -C hw/sta HW=probe SRAM_MODE=stub

# 3. Vivado FPGA OOC 综合与布局布线（需在装有 Vivado 的机器上执行）
make -C hw/fpga HW=probe PART=xczu3eg-sfvc784-1-i CLK_PERIOD=6.000
```
