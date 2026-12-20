# Q1-NPU FPGA 板级 SoC 实现与报告流程 (`hw/fpga/`)

面向无头 Vivado 服务器的完整板级 SoC 综合、布局布线、比特流生成与双视图（整板 SoC + `q1_soc_top` 关键模块拆解）报告汇总流程。

## 目录结构

```text
hw/fpga/
├── Makefile                   # 顶层快捷分发入口（默认 BOARD=fz3b）
├── README.md                  # 本说明文档
├── common/                    # 跨板卡公共基础设施
│   ├── common.mk              # RTL 收集、Vivado 环境、fakelib 等公共规则
│   ├── q1_soc_v_wrap.v        # 纯 Verilog-2001 Vivado BD 包装层（兼容 v3 / probe / v2）
│   ├── bit2bin.py             # .bit -> ZynqMP Linux fpga_manager 字节翻转 .bit.bin 转换器
│   ├── summarize.py           # 整板 SoC + q1_soc_top 关键模块报告汇总脚本
│   └── fake_udev.c            # 无头容器 libudev.so.1 兼容 shim
└── fz3b/                      # 百度 EdgeBoard Lite FZ3B (xczu3eg-sfvc784-1-i)
    ├── README.md              # FZ3B 硬件地址映射、编译选项与实机热加载步骤
    ├── Makefile               # 板级构建入口（bit / impl / synth / xsa / clean）
    ├── constraints/fz3b.xdc   # 板级约束
    └── scripts/
        ├── create_bd.tcl      # Zynq UltraScale+ PS + SmartConnect + Q1-NPU BD 生成
        └── build.tcl          # 单进程顺序综合、实现、导出 .bit 与双视图报告
```

各硬件版本的 FPGA 配置放在 `hw/<HW>/fpga.mk`，与 `hw/<HW>/sta.mk` 平行。该文件由 `common.mk` 自动加载，集中定义构建文件选择（`PKG_SV`、`RTL_SUBDIRS`）、频率（`PL_FREQ_MHZ`）和 AXI 数据口几何（`GMEM_*`、`HP_*`）。命令行变量优先级最高，例如 `make -C hw/fpga HW=v4 PL_FREQ_MHZ=150 HP_PORT=hp3`。

## 快速开始

```bash
# 默认：FZ3B + HW=v3 + 100 MHz，单 Vivado 进程跑完整流程，输出 .bit / .bit.bin / report.md
make -C hw/fpga

# 先编轻量探针核 (~1K LUT) 做 FZ3B 快速点亮与 DDR 带宽/延迟测绘
make -C hw/fpga HW=probe

# 仅综合或仅布局布线（不出 bitstream，快速看资源与时序）
make -C hw/fpga synth
make -C hw/fpga impl

# 调整目标频率或导出 .xsa（供后续自建 BOOT.BIN / Linux）
make -C hw/fpga PL_FREQ_MHZ=150 impl
make -C hw/fpga xsa
```

## 低内存 / 容器环境说明

- **单进程顺序执行**：板级流程关闭 per-IP OOC 并行子进程（`synth_checkpoint_mode None` + 单进程依次调用 `synth_design -> opt_design -> place_design -> route_design -> write_bitstream`），避免同时拉起多个 `vivado` 进程撑爆内存；默认 `JOBS=4` 限制线程数，可通过 `JOBS=2` 进一步压低内存占用。
- **容器 `libudev.so.1` Shim**：默认开启 `USE_FAKE_UDEV=1`，自动编译 `common/fake_udev.c` 规避无头容器中 Vivado WebTalk / `libudev` 崩溃；常规主机可传 `USE_FAKE_UDEV=0 VIVADO_SETTINGS=/opt/Xilinx/Vivado/2025.1/settings64.sh`。

更多板级细节与上板热加载步骤见 [`fz3b/README.md`](fz3b/README.md)。
