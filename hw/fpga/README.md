# Q1-NPU FPGA 综合与布局布线评估流程 (`hw/fpga/`)

面向无头 Vivado 服务器的非工程模式（Non-Project Mode）一键综合、布局布线与报告汇总流程（**不生成比特流**），用于快速评估不同器件（如 ZU3EG、Zynq-7020、KV260）上的 LUT / FF / BRAM / DSP 资源占用与布线后时序（WNS / Fmax）。

## 快速使用

```bash
# 默认：v3 + q1_soc_top + xczu3eg-sfvc784-1-i + 200 MHz (5.0 ns) + OOC 全流程 (synth -> opt -> place -> route)
make -C hw/fpga

# 仅综合（快速摸底 LUT / FF / BRAM / DSP，跳过布局布线）
make -C hw/fpga synth

# 切换器件 / 目标频率 / 版本 / 顶层
make -C hw/fpga PART=xc7z020clg400-1 CLK_PERIOD=6.667      # Zynq-7020 @ 150 MHz
make -C hw/fpga HW=v2                                      # 评估 v2 q1_soc_top
make -C hw/fpga HW=v3 TOP=q1_core_top                      # 仅评估核心 (自动切换 CLK_PORT=clock)
make -C hw/fpga RUN=v3-zu3eg-200m                          # 指定报告目录名
```

产物输出至 `hw/fpga/reports/<RUN>/`，核心摘要为 `report.md`（并更新 `reports/latest` 软链），原始报告包括：
- `utilization.rpt` / `utilization_hier.rpt`（总资源与按子模块分层资源表）
- `timing_summary.rpt` / `timing_paths.rpt`（布线后 WNS/TNS/WHS 与前 10 条关键路径）
- `clock_utilization.rpt`、`route_status.rpt`、`drc.rpt`、`power.rpt`、`vivado.log`

## 容器环境说明（`libudev.so.1` Shim）

无头容器环境中 Vivado 在 implementation 阶段可能因 WebTalk / `libudev` 枚举设备崩溃。本流程默认开启 `USE_FAKE_UDEV=1`，会自动编译 `fake_udev.c` 生成 `build/fakelib/libudev.so.1` 并在启动 Vivado 前注入 `LD_LIBRARY_PATH` 及本地空代理。

如需在常规主机关闭该兼容层或指定 Vivado 路径：

```bash
make -C hw/fpga USE_FAKE_UDEV=0 VIVADO_SETTINGS=/opt/Xilinx/Vivado/2025.1/settings64.sh
```

## 关于 OOC 模式（`OOC=1`）

默认启用 `-mode out_of_context`：不插入外部芯片管脚 `IOBUF`，使独立 IP 顶层（`q1_soc_top` / `q1_core_top`）在未接 Zynq PS Block Design 时也能完整跑通 `opt_design -> place_design -> route_design`，拿到真实的布线后资源与时序评估。
