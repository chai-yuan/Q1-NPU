# 开源加速器一次性综合指南

目标是用与 Q1 相同的 ICS55 H7CR 标准单元库，取得**排除 SRAM 的整核逻辑面积**。在 `/tmp` 的独立目录内完成源码生成、适配、综合和复核。仓库只保留[对照总表、数据来源](README.md)和有复核价值的小型统计文件。

## 1. 固定版本，建立临时目录

在仓库根目录启动独立的 Bash 会话，以下命令在同一会话中执行。先确认目标子模块和 `hw/icsprout55-pdk` 已初始化。将 `design` 改为目标子模块的目录名。

```bash
set -euo pipefail
root=$(git rev-parse --show-toplevel)
design=nvdla
src="$root/references/$design"
rev=$(git -C "$src" rev-parse HEAD)
git -C "$root" submodule status "references/$design" hw/icsprout55-pdk
yosys -V

work=$(mktemp -d "/tmp/${design}-ics55.XXXXXXXX")
echo "$work"
mkdir -p "$work"/{src,home,tmp}
git -C "$src" archive "$rev" | tar -x -C "$work/src"
cd "$work"
export HOME="$work/home" TMPDIR="$work/tmp"
export XDG_CACHE_HOME="$HOME/.cache" UV_CACHE_DIR="$HOME/.cache/uv"
export COURSIER_CACHE="$HOME/.cache/coursier"
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:-} -Duser.home=$HOME"
```

`git archive` 提取已提交的文件，嵌套子模块需要单独处理。仅在临时副本上修改生成器或 RTL。额外依赖用临时虚拟环境或解包到 `$work`，沿用系统已有的工具。大设计先用 `df -h "$work"` 检查空间，`/tmp` 可能占用内存。

## 2. 生成可综合 RTL，确定 SRAM 边界

记录顶层、配置、精度、阵列尺寸、是否含 DMA、后处理、主机 CPU 和外设。按上游流程生成 Verilog。需要时用 `sv2v` 转换 SystemVerilog，保留包顺序、宏和 include 路径。

- **已有 RAM wrapper**。从文件列表分离出存储模块，用 `read_verilog -lib` 保留其端口和参数。若 wrapper 内含旁路、ECC 或流水寄存器，记录被一并排除的逻辑。
- **Chisel 等推断的 RAM**。优先在生成阶段导出独立存储模块。也可在临时脚本中用 Yosys `proc`、`memory -nomap` 检查 `$mem_v2` 的深度、宽度和端口，再将目标 SRAM 替换成匹配的黑盒。保留原设计的寄存器 FIFO、ROM 和控制逻辑。
- **检查黑盒**。保留地址、使能、写掩码、读写数据及所有时钟。读数据接常量会导致下游逻辑被裁剪。上级 `SRAM_MODE=stub` 使用 Q1 专用的占位寄存器，不能自动处理第三方 SRAM。

## 3. 复用 Q1 的映射参数

用[上级 Makefile](../Makefile)在临时目录生成 ABC 脚本及约束。基线为 H7CR、`ss_rcworst_1p08_125`，驱动单元 `BUFX2H7R`，负载 `0.01`。

```bash
cd "$work"
sta_args=(-s --no-print-directory -C "$root/hw/sta" HW=v3 BUILD="$work"
          FAMILY=H7CR MAP_CORNER=ss_rcworst_1p08_125)
make "${sta_args[@]}" "$work/abc.constr" "$work/abc.script"
lib=$(make "${sta_args[@]}" print-config | sed -n 's/^MAP_LIB=//p')
test -s "$lib"
```

下面是最小模板。将 `top` 换成实际顶层，`ram.v` 放黑盒声明，`design.v` 放其余 RTL。多文件设计可将两条 `read_verilog` 改成实际文件列表，按需加 `-I` 和 `-D`。两份列表不要重复定义 RAM。

```bash
top=NV_nvdla
cat > map.ys <<EOF
read_verilog -lib -D SYNTHESIS ram.v
read_verilog -defer -D SYNTHESIS design.v
hierarchy -check -top $top
proc
opt_clean
check -assert
tee -o before.json stat -json
synth -top $top -noshare -noabc
dfflibmap -liberty $lib
abc -liberty $lib -constr abc.constr -script abc.script
read_liberty -lib $lib
opt_clean
check -assert
tee -o mapped.json stat -json -liberty $lib
tee -o mapped.txt stat -liberty $lib
EOF
yosys -ql synth.log -s map.ys
tail -n 25 mapped.txt
```

首次接入可先执行到 `before.json`，检查 RAM 数量、乘法器数量和各分区实例数，再继续映射。保留层次便于统计重复实例，也能降低峰值内存需求。

## 4. 复核与归档

1. 检查 `synth.log`。`hierarchy -check` 和 `check` 应通过。对比 `before.json` 和 `mapped.json`，逐项解释消失的 RAM 或计算单元。若大型 RAM 变成大量 DFF，先修正黑盒边界。
2. 从顶层递归遍历 `modules[模块名].num_cells_by_type`，将实例数沿层次相乘。只累计叶单元。分区的 `num_cells` 只统计本层，`area` 已含下层，不能再叠加子模块面积。
3. 除预期的 SRAM 黑盒外，每种叶单元都应能在 Liberty 查到面积。将 `数量 × 单元面积` 求和，与 `stat -liberty` 的顶层面积核对。标准单元数排除黑盒，DFF 统计 `DFF`、`SDFF`、`EDFF` 系列。`mm² = µm² / 10⁶`，`KiB = Σ(实例数 × 深度 × 位宽) / 8192`。
4. 更新总表并在表后注明版本、日期、工具、工艺角、配置、改动、未计入部分和来源。黑盒 SRAM 只报容量，面积与含 SRAM 总面积留空。缺少 SRAM 时序弧时不报整核 Fmax。保留原平台的模型速度，标明实板、仿真或论文估算。
5. 需要分区明细时沿用 [分区 CSV](nvdla-1024-partitions.csv) 和 [SRAM CSV](nvdla-1024-sram.csv) 的字段。检查 `git -C "$root" status --short`，确认子模块干净。核对归档结果后，临时目录即可清理。

## NVDLA-1024

2026-12-15 的基准使用 `nvdla/hw@1a65f1f`、PDK `bedd656`、Yosys 0.70 和 [nv_medium_1024_full](../../../references/nvdla/spec/defs/nv_medium_1024_full.spec)。在 `$work/src` 用上游 `make` 生成 `tree.make`，选择该项目和 `USE_DESIGNWARE=0`，指定本机 CPP、Perl、Python 3、Java 路径。`tools/bin/tmake -build vmod` 生成 `outdir/nv_medium_1024_full/vmod/`。

- `rams/synth/nv_ram_*.v` 排除 `*_logic.v` 后按库读取。设计文件来自 `nvdla/`、`fifos/` 和 `vlibs/`，包含目录为 `include/`、`vlibs/`。定义 `SYNTHESIS` 和 `SYNTH_LEVEL1`。
- 临时副本排除了未实例化且端口重复的 `NV_NVDLA_nocif.v`。`NV_NVDLA_CSC_dl.v` 中已声明的 9 位 `sc2buf_dat_rd_shift` 用连续赋值置零，避免标量重声明。`NV_DW_lsd.v` 的提前退出循环改为固定次数倒序扫描，用 `done` 保留第一次符号变化的位置。未做功能等价性验证。
- 顶层 `NV_nvdla` 包含两个 `partition_m`，每个有 512 个 INT8 乘法器。`partition_o` 通过两个 `NV_NVDLA_mcif` 连接 MCIF 和 CVIF。`nv_ram_*` 内部旁路随黑盒排除，寄存器 FIFO、配置 ROM 和时钟门控模型计入逻辑。
