# EdgeBoard Lite FZ3B (`xczu3eg-sfvc784-1-i`) 完整 SoC 构建与热加载指南

本目录面向 **FZ3B 原厂系统（Ubuntu 18.04 + `fpga_manager`）直接热加载**，一份流程同时产出：
- `fz3b_<HW>.bit`：标准 Vivado 比特流
- `fz3b_<HW>.bit.bin`：经 `common/bit2bin.py` 剥离头部并完成 32-bit 字节序翻转后的 `fpga_manager` 固件镜像（无需额外安装 `bootgen`）
- `report.md`：同时汇总**整板 SoC**与 **`q1_soc_top` 关键模块**的时序、资源占用（含 SoC 胶水逻辑净开销拆解）、功耗与分层统计
- `fz3b_<HW>.xsa`（可选，执行 `make xsa` 时导出，供后续自建 `BOOT.BIN` / Linux）

---

## 1. 硬件拓扑与原厂系统对齐表

设计严格对齐 FZ3B 原厂 `BOOT.BIN` 的实测 PS-PL 寄存器配置，**不占用任何外部 PL 管脚**（无引脚冲突风险）：

| 接口 / 项 | 配置 | 与 FZ3B 原厂系统对齐依据 |
| :--- | :--- | :--- |
| 器件型号 | `xczu3eg-sfvc784-1-i` | 与板载 ZU3EG 工业级器件一致 |
| PL 工作时钟 | `pl_clk0` 直连 `ap_clk`（默认 `PL_FREQ_MHZ=100`） | 原厂 FSBL 实测 `pl0_ref = 101.376 MHz`，不插入 MMCM 确保热加载即稳 |
| 复位 | `pl_resetn0` → `proc_sys_reset` → `ap_rst_n` | `fpga_manager` 加载完成后自动释放复位 |
| 控制口（MMIO） | `M_AXI_HPM0_FPD` (32-bit) → 1×1 SmartConnect → `s_axi_control` | 实机 `AFI_FS = 0x800`（32-bit）；地址 **`0xA000_0000`**（64 KiB） |
| 数据口（DMA） | `m_axi_gmem` → 1×1 SmartConnect → `S_AXI_HP{0..3}_FPD`（按 `HW` 自动选择） | `v2`/`v3`/`probe` 自动选 **64-bit → `S_AXI_HP0_FPD`**（对齐原厂 `AFIFM2=0x3b1`）；**`v4+` 自动选 128-bit → `S_AXI_HP1_FPD`**（对齐原厂 `AFIFM3~5=0x3b0`，`HP1`/`HP2`/`HP3` 均为原生 128-bit）；也可显式传 `HP_PORT=hp3` |
| 中断 | `q1_soc_top/irq` (电平高有效) → `pl_ps_irq0[0]` | 对应 GIC SPI 121 / 设备树中断号 `0x59`（与原厂 `reg_irq_path` 一致） |

> 现有原厂系统在 `reserved-memory` 中预留了 1 GiB 低端物理内存 `0x4000_0000 .. 0x7FFF_FFFF` 与 1 GiB 高端物理内存 `0x8_0000_0000 .. 0x8_3FFF_FFFF`，`v3` 与 `probe` 的 40-bit DMA 地址均可直接寻址。

---

## 2. 服务器端编译命令

流程采用**单 Vivado 进程顺序执行**（关闭 per-IP OOC 并行子进程），默认 `JOBS=4`，对小内存服务器友好。频率、HP 口、位宽和 SV 文件收集由 `hw/<HW>/fpga.mk` 提供，可用 `make -C hw/fpga/fz3b HW=<HW> print-config` 查看解析结果：

```bash
# 1. 推荐首次上板先编轻量探针核（~1K LUT，编译快，用于验证热加载/MMIO/DMA）
make -C hw/fpga/fz3b HW=probe

# 2. 编译 Q1-NPU v3.1 完整比特流 + .bit.bin + 双视图报告
make -C hw/fpga/fz3b HW=v3

# 3. 仅综合 / 仅布局布线（不做 write_bitstream）
make -C hw/fpga/fz3b synth
make -C hw/fpga/fz3b impl

# 4. 压测更高目标频率（例如 150 MHz 时序签核）或压低线程数
make -C hw/fpga/fz3b PL_FREQ_MHZ=150 JOBS=2 impl

# 5. 同时导出 .xsa（为后续自建 BOOT.BIN / Linux 准备）
make -C hw/fpga/fz3b xsa

# 6. 查看解析后的全部配置（无需安装 Vivado 即可本地检查）
make -C hw/fpga/fz3b print-config
```

产物保存在 `hw/fpga/fz3b/reports/<RUN>/`（并更新 `reports/latest` 软链）：
- 比特流：`fz3b_<HW>.bit`、`fz3b_<HW>.bit.bin`
- 摘要报告：`report.md`
- 原始报告：`utilization.rpt`、`utilization_npu.rpt`、`utilization_npu_hier.rpt`、`timing_summary.rpt`、`timing_npu_paths.rpt`、`power.rpt`、`drc.rpt`、`vivado.log`

---

## 3. FZ3B 原厂系统热加载步骤

将生成的 `fz3b_<HW>.bit.bin` 拷贝到 FZ3B（通过 TF 卡或网络），在 FZ3B 串口/SSH 终端中以 `root` 执行：

```bash
# 1. 卸载原厂百度 PL 驱动（避免与 0xA000_0000 地址/中断冲突；如需永久禁用请注释 /etc/rc.local 中的 insmod）
rmmod fpgadrv 2>/dev/null || true

# 2. 放入内核 firmware 搜索路径
mkdir -p /lib/firmware
cp fz3b_probe.bit.bin /lib/firmware/

# 3. 设为全芯片配置模式并触发 fpga_manager 加载
echo 0 > /sys/class/fpga_manager/fpga0/flags
echo fz3b_probe.bit.bin > /sys/class/fpga_manager/fpga0/firmware

# 4. 检查加载状态（预期输出 operating，dmesg 无报错）
cat /sys/class/fpga_manager/fpga0/state
dmesg | tail -n 10
```

若加载的是 `HW=probe`，可用 `devmem`（或简短 C/Python mmap 程序）读取 `0xA000_0020`（`CORE_ID`），应读到魔数 `0x51315052`（ASCII `"Q1PR"`）；验证通畅后再热加载 `fz3b_v3.bit.bin`。

实机 DDR4 访存带宽/延迟测绘数据及 Verilator 仿真模型（`bnn_sim_data_memory.sv`）对齐参数见 [`DDR_PROFILE.md`](DDR_PROFILE.md)。
