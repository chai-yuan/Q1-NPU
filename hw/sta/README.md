# `hw/sta` — 时序与面积分析

开源加速器对照见[面积、时序与模型成绩总表](compare/README.md)。新增参考设计时按[一次性综合指南](compare/ANALYSIS.md)在 `/tmp` 中分析。

本目录用 **Yosys（内置 `read_slang`）+ ICS55 PDK + OpenSTA** 对目标硬件 RTL（默认 `HW=v4`，即 `../v4/rtl/`）做 post-synthesis 的 Fmax 与面积分析，并自动生成 Markdown 报告。目标是快速回答：

- 当前 RTL 在 55nm H7C 标准单元下的大致 Fmax 是多少；
- 最差 corner 是哪一条路径（startpoint / endpoint / slack）；
- 综合后的标准单元数、DFF 数、组合逻辑和面积；
- 改 RTL 或换库后，Fmax / 面积如何变化。

## 依赖

本机已安装到 `~/.local/bin`：

```sh
yosys   0.70（需 >= 0.67，内置 read_slang SystemVerilog 前端，不再依赖 sv2v）
sta     OpenSTA 3.1.0
python3 报告汇总脚本
```

PDK 默认路径为 `../icsprout55-pdk`（本仓库子模块 `hw/icsprout55-pdk`），可用 `PDK=...` 覆盖。

若换机器，OpenSTA 构建方式：

```sh
# OpenSTA：从 https://github.com/parallaxsw/OpenSTA 构建
#   cmake -S OpenSTA -B OpenSTA/build -DCMAKE_BUILD_TYPE=Release \
#         -DCMAKE_INSTALL_PREFIX=$HOME/.local -DUSE_TCL_READLINE=OFF
#   cmake --build OpenSTA/build -j
#   cmake --install OpenSTA/build
# 构建依赖：tcl-dev、swig、bison、flex、eigen3、cudd、cmake、g++
```

## 快速开始

```sh
cd hw/sta

make                    # 综合 + 所有默认 corner + 报告（默认 HW=v4，stub 逻辑模式）
make HW=v3              # 分析 v3（默认 real 真实 ICS55 SRAM 宏）
make HW=v3 SRAM_MODE=stub # 仅评估纯标准单元逻辑（寄存器占位 SRAM）
make synth              # 只做 read_slang + Yosys 映射，生成网表和 synth.log
make sta                # 只跑 OpenSTA（复用已有网表）
make summarize          # 只重新生成报告（用 RUN=latest 读取最近一次运行）
make clean              # 删除 build/
make distclean          # 删除 build/ 和 reports/
```

常用覆盖：

```sh
# 换成 LVT（更快、漏电更高）
make FAMILY=H7CL

# 只跑最差 slow corner，缩短 STA 时间
make CORNERS="ss_rcworst_1p08_125"

# 换 probe 时钟周期 / 不确定度 / 报告路径数
make CLK_PERIOD=80 CLK_UNC=0.2 TOP_N=10

# 指定报告目录，便于对比
make RUN=before-rtl-change
```

每次运行输出到 `reports/<RUN>/`：

```text
reports/<RUN>/
├── report.md            # 汇总报告（Fmax、面积、热点路径）
├── summary.csv          # 机器可读的 corner 汇总
├── sta_<corner>.json    # OpenSTA JSON（完整路径数据）
├── sta_<corner>.rpt     # 人读的 full_clock_expanded 路径
└── sta_<corner>.log     # OpenSTA 诊断日志
```

综合中间产物在 `build/<HW>/`：`<TOP>_sta.v`（网表）、`map.log`（`read_slang` + `synth` + ABC 日志）、`synth.log`（`flatten` + `stat -liberty` 面积）。

## 流程说明

1. **Yosys 进程 1（前端 + 映射）**：使用 Yosys 内置 `read_slang --best-effort-hierarchy` 直接解析 SystemVerilog（含 `package` 与 `rtl/plat/` 原语），执行 `synth -noshare -noabc`、`dfflibmap` 和带驱动/负载约束的 `abc` 映射，并将中间结果落盘为 `.rtlil` 后退出以释放 ABC 峰值内存。
   - ABC 加 `-constr`（`set_driving_cell`/`set_load`）启用 buffer/upsize，否则高扇出控制网会被映射成单格驱动上千负载，产生假的 100ns+ 路径。
2. **Yosys 进程 2（拍平 + 导出）**：读入已映射 `.rtlil`，执行 `flatten`、`opt_clean`、`stat -liberty` 面积统计并导出门级网表 `<TOP>_sta.v`，随后清理临时 `.rtlil` 与 `_raw.v`。
3. **OpenSTA**：每个 corner 一个 `sta` 进程，约束 `clock` 端口、周期和 clock uncertainty；输出 JSON + full 报告。
4. **summarize.py**：解析 `synth.log` 和 JSON，生成 `report.md` / `summary.csv`。

## 关键变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `PDK` | `$(abspath ../icsprout55-pdk)` | PDK 根目录 |
| `HW` | `v4` | 目标硬件代际目录名（读取 `../$(HW)/rtl/*.sv` 及一层子目录） |
| `RTL_DIR` | `../$(HW)/rtl` | RTL 源码目录覆盖 |
| `TOP` | 由 `../$(HW)/sta.mk` 定义 | 综合顶层（v3/v4 为 `q1_core_top`，v2 为 `bnn_core_top`） |
| `FAMILY` | `H7CR` | `H7CR` RVT / `H7CL` LVT / `H7CH` HVT |
| `SRAM_MODE` | `v4` 为 `stub`，其余默认 `real` | `real` 使用 `IP/SRAM/` 真实宏；`stub` 使用寄存器占位模型 |
| `MAP_CORNER` | `ss_rcworst_1p08_125` | ABC 映射使用的 Liberty corner |
| `CORNERS` | `typ_tt_1p2_25 ss_cworst_1p08_m40 ss_rcworst_1p08_125` | STA 扫描的 corner 后缀 |
| `CLK_PORT` | `clock` | 时钟端口名 |
| `CLK_PERIOD` | `100.0` | probe 周期（ns），用于从 slack 外推 Fmax |
| `CLK_UNC` | `0.1` | clock uncertainty（ns） |
| `TOP_N` | `10` | 报告中列出的关键路径数 |
| `IO_DELAY` | 空 | 可选输入/输出 delay（ns） |
| `OUT_LOAD` | 空 | 可选输出负载（pF） |
| `MEM_LIMIT_GB` | `8` | 单个 Yosys / OpenSTA 进程的虚拟内存上限（`0` 表示不限制） |
| `SLANG_FLAGS` | `--best-effort-hierarchy` | 传给 `read_slang` 的额外参数 |
| `RUN` | `<HW>-<时间戳>` | 报告目录名 |

Fmax 的计算：

```text
Fmax = 1 / (CLK_PERIOD - slack)
```

`slack` 已包含 clock uncertainty、library setup time 和（可选的）IO delay。
`CLK_PERIOD` 只是 probe 值；一般设为明显大于关键路径的值即可。

## Corner 选择

默认覆盖三个代表性 setup corner：

- `typ_tt_1p2_25`：典型，用于 nominal 参考；
- `ss_cworst_1p08_m40`：慢管、低电压、-40°C；
- `ss_rcworst_1p08_125`：慢管、低电压、125°C（默认最差）。

最终 signoff 取最差 corner。Hold 检查需要另跑 FF corner；本脚本目前只做 setup。

## 重要限制

- **Post-synthesis only**：理想时钟、没有布线延迟、CTS、OCV。真实 Fmax 会更低。
- **SRAM `stub` 模式**：`TARGET_ASIC_STUB` 仅用单寄存器替代每个 1RW SRAM，用于纯逻辑面积与时序评估；切换为真实 SRAM 宏后，面积与时序需在 `SRAM_MODE=real` 下重新测量。
- **不是 signoff**：需要 signoff 时用 OpenROAD/OpenSTA 做 place/CTS/route 后的多 corner STA，并加入 SPEF、OCV/AOCV、真实 SDC。
- OpenSTA 的 JSON 报告和 `report_checks > file` 需要较新的 OpenSTA；本目录按 OpenSTA 3.1.0 编写。
