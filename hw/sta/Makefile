# Post-synthesis timing and area analysis for Q1-NPU RTL.
#
# Tool chain:
#   yosys   Yosys 0.70+ with built-in read_slang frontend + ABC mapping (ICS55)
#   sta     OpenSTA static timing analysis
#   python3 Markdown / CSV report generation
#
# Usage:
#   make                      # synth + STA + report (defaults to HW=v4)
#   make HW=v3                # analyze v3 with real ICS55 SRAM macros
#   make HW=v3 SRAM_MODE=stub # analyze v3 logic-only (placeholder SRAMs)
#   make synth                # read_slang + Yosys mapping + netlist + area log
#   make sta                  # OpenSTA over $(CORNERS)
#   make summarize            # build reports/<RUN>/report.md
#   make clean                # remove build/
#   make distclean            # remove build/ and reports/

SHELL := /bin/bash

PDK       ?= $(abspath ../icsprout55-pdk)
HW        ?= v4
HW_DIR    ?= ../$(HW)
HW_STA_MK ?= $(HW_DIR)/sta.mk
RTL_DIR   ?= $(HW_DIR)/rtl

# Load per-version target manifest (defines TOP, CLK_PORT, SRAM_MACROS, etc.)
ifneq ($(wildcard $(HW_STA_MK)),)
include $(HW_STA_MK)
else ifeq ($(strip $(TOP)),)
ifeq ($(filter clean distclean help,$(MAKECMDGOALS)),)
$(error Missing STA target config: $(HW_STA_MK) (create it or pass TOP=...))
endif
endif

CLK_PORT    ?= clock
SRAM_MACROS ?=
STA_TCL     ?= sta.tcl

FAMILY     ?= H7CR
SRAM_MODE  ?= real
MAP_CORNER ?= ss_rcworst_1p08_125
CORNERS    ?= typ_tt_1p2_25 ss_cworst_1p08_m40 ss_rcworst_1p08_125
CLK_PERIOD ?= 100.0
CLK_UNC    ?= 0.1
TOP_N      ?= 10
IO_DELAY   ?=
OUT_LOAD   ?=
RUN        ?= $(HW)-$(shell date +%Y%m%d-%H%M%S)

YOSYS             ?= yosys
SLANG_FLAGS       ?= --best-effort-hierarchy
RTL_DEFS_EXTRA    ?=
YOSYS_SYNTH_FLAGS ?= -noshare -noabc
YOSYS_ABC_FLAGS   ?=
MEM_LIMIT_GB      ?= 8
STA               ?= sta
PYTHON            ?= python3

ifneq ($(strip $(MEM_LIMIT_GB)),)
ifneq ($(MEM_LIMIT_GB),0)
ULIMIT_CMD := ulimit -v $$(( $(MEM_LIMIT_GB) * 1048576 ));
endif
endif

BUILD      ?= build/$(HW)
REPORT_DIR := reports/$(RUN)

STD_ROOT   := $(PDK)/IP/STD_cell/ics55_LLSC_H7C_V1p10C100
LIB_PREFIX := ics55_LLSC_$(FAMILY)
STD_DIR    := $(STD_ROOT)/$(LIB_PREFIX)
MAP_LIB    := $(STD_DIR)/liberty/$(LIB_PREFIX)_$(MAP_CORNER)_nldm.lib
FAM_SUFFIX := $(patsubst H7C%,%,$(FAMILY))
BUF_CELL   := BUFX2H7$(FAM_SUFFIX)

# Real ICS55 SRAM macros (used when SRAM_MODE=real)
SRAM_ROOT  := $(PDK)/IP/SRAM

# Map standard-cell corner names to SRAM Liberty corner suffixes:
#   typ_tt_1p2_25       -> tt1p2v25cctyp
#   ss_cworst_1p08_m40  -> ss1p08vm40ccmax
#   ss_rcworst_1p08_125 -> ss1p08v125ccmax
#   ss_rcworst_1p2_m40  -> ss1p08vm40ccmax (conservative 1.08V -40C fallback)
sram_corner_for = $(if $(filter typ_tt_1p2_25,$(1)),tt1p2v25cctyp,$(if $(filter ss_rcworst_1p08_125,$(1)),ss1p08v125ccmax,$(if $(filter ss_cworst_1p08_m40 ss_rcworst_1p2_m40,$(1)),ss1p08vm40ccmax,$(error No SRAM corner mapping for '$(1)'))))
sram_libs_for   = $(foreach m,$(SRAM_MACROS),$(SRAM_ROOT)/$(m)/lib/$(m)_$(call sram_corner_for,$(1)).lib)

ifeq ($(SRAM_MODE),real)
ifeq ($(strip $(SRAM_MACROS)),)
ifeq ($(filter clean distclean help print-config,$(MAKECMDGOALS)),)
$(error SRAM_MODE=real requires SRAM_MACROS to be defined in $(HW_STA_MK) (or pass SRAM_MODE=stub))
endif
endif
RTL_DEFS       ?= $(strip -D TARGET_ASIC $(RTL_DEFS_EXTRA))
SRAM_STUBS     := $(foreach m,$(SRAM_MACROS),$(SRAM_ROOT)/$(m)/verilog/$(m)_stub.v)
SRAM_MAP_LIBS  := $(call sram_libs_for,$(MAP_CORNER))
YOSYS_READ_LIB := $(foreach s,$(SRAM_STUBS),read_verilog -lib $(s);)
YOSYS_STAT_LIB := $(foreach l,$(SRAM_MAP_LIBS),-liberty $(l))
else ifeq ($(SRAM_MODE),stub)
RTL_DEFS       ?= $(strip -D TARGET_ASIC_STUB $(RTL_DEFS_EXTRA))
SRAM_STUBS     :=
SRAM_MAP_LIBS  :=
YOSYS_READ_LIB :=
YOSYS_STAT_LIB :=
else
$(error Unsupported SRAM_MODE '$(SRAM_MODE)'; use 'real' or 'stub')
endif

# Include both top-level RTL and platform primitive subdirectories (e.g. rtl/plat/*.sv).
RTL_SV     := $(sort $(wildcard $(RTL_DIR)/*.sv $(RTL_DIR)/*/*.sv))
MAPPED_IL  := $(BUILD)/$(TOP)_mapped.rtlil
RAW_NET    := $(BUILD)/$(TOP)_raw.v
NETLIST    := $(BUILD)/$(TOP)_sta.v
MAP_LOG    := $(BUILD)/map.log
SYNTH_LOG  := $(BUILD)/synth.log
ABC_CONSTR := $(BUILD)/abc.constr
ABC_SCRIPT := $(BUILD)/abc.script
CONFIG     := $(BUILD)/config.mk

.PHONY: all report synth sta summarize tools-check clean distclean help print-config force

.NOTPARALLEL: report

all: report

force:

$(BUILD):
	@mkdir -p $@

$(ABC_CONSTR): Makefile | $(BUILD)
	@printf 'set_driving_cell %s\nset_load 0.01\n' '$(BUF_CELL)' > $@

# Bounded resyn2 + NF mapping + time-bounded sizing: avoids exponential SAT/sizing
# hangs (&fraig -x / dc2 / &dch -f / unbounded upsize) on wide FP multiplier cones.
$(ABC_SCRIPT): Makefile | $(BUILD)
	@printf '%s\n' \
		'strash' \
		'balance; rewrite; refactor; balance; rewrite; rewrite -z; balance; refactor -z; rewrite -z; balance' \
		'&get -n; &nf; &put' \
		'buffer' \
		'upsize -I 50 -T 3' \
		'dnsize -I 5 -T 3' \
		'stime -p' > $@

$(CONFIG): force | $(BUILD)
	@printf '%s\n' \
		'HW=$(HW)' \
		'RTL_DIR=$(RTL_DIR)' \
		'TOP=$(TOP)' \
		'FAMILY=$(FAMILY)' \
		'SRAM_MODE=$(SRAM_MODE)' \
		'SRAM_MACROS=$(SRAM_MACROS)' \
		'MAP_CORNER=$(MAP_CORNER)' \
		'PDK=$(PDK)' \
		'SLANG_FLAGS=$(SLANG_FLAGS)' \
		'RTL_DEFS=$(RTL_DEFS)' > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv $@.tmp $@; fi

tools-check:
	@for t in '$(YOSYS)' '$(STA)' '$(PYTHON)'; do \
		command -v $$t >/dev/null || { echo "ERROR: missing tool: $$t" >&2; exit 1; }; \
	done
	@$(YOSYS) -q -p "help read_slang" >/dev/null 2>&1 || { \
		echo "ERROR: $(YOSYS) does not support built-in read_slang (requires Yosys >= 0.67)" >&2; \
		exit 1; \
	}
	@test -f '$(MAP_LIB)' || { \
		echo "ERROR: missing liberty file: $(MAP_LIB)" >&2; \
		echo "       check PDK=..., FAMILY=..., MAP_CORNER=..." >&2; \
		exit 1; \
	}
	@test -d '$(STD_DIR)' || { echo "ERROR: missing library dir: $(STD_DIR)" >&2; exit 1; }
	@for f in $(SRAM_STUBS) $(SRAM_MAP_LIBS); do \
		test -f "$$f" || { echo "ERROR: missing SRAM file: $$f" >&2; exit 1; }; \
	done

synth: $(NETLIST)

# Split into two Yosys processes (map/ABC -> RTLIL -> flatten/export) so ABC and
# flatten memory peaks do not stack on low-RAM machines.
$(NETLIST): $(RTL_SV) $(SRAM_STUBS) Makefile $(wildcard $(HW_STA_MK)) $(CONFIG) $(ABC_CONSTR) $(ABC_SCRIPT) | tools-check $(BUILD)
	@mkdir -p $(BUILD)
	@set -o pipefail; $(ULIMIT_CMD) $(YOSYS) -p "\
		$(YOSYS_READ_LIB) \
		read_slang --top $(TOP) $(SLANG_FLAGS) $(RTL_DEFS) $(RTL_SV); \
		synth -top $(TOP) $(YOSYS_SYNTH_FLAGS); \
		dfflibmap -liberty $(MAP_LIB); \
		abc -liberty $(MAP_LIB) -constr $(ABC_CONSTR) -script $(ABC_SCRIPT) $(YOSYS_ABC_FLAGS); \
		write_rtlil $(MAPPED_IL)" 2>&1 | tee $(MAP_LOG)
	@set -o pipefail; $(ULIMIT_CMD) $(YOSYS) -p "\
		read_rtlil $(MAPPED_IL); \
		read_liberty -lib $(MAP_LIB); \
		flatten; \
		opt_clean; \
		stat -liberty $(MAP_LIB) $(YOSYS_STAT_LIB); \
		rename -unescape; \
		write_verilog -noattr -simple-lhs $(RAW_NET)" 2>&1 | tee $(SYNTH_LOG)
	@sed 's/wire signed /wire /g' $(RAW_NET) > $(NETLIST)
	@rm -f $(MAPPED_IL) $(RAW_NET)
	@echo "netlist: $(NETLIST)"
	@echo "map log: $(MAP_LOG)"
	@echo "synth log: $(SYNTH_LOG)"

define run_sta_corner
	@lib="$(STD_DIR)/liberty/$(LIB_PREFIX)_$(1)_nldm.lib"; \
	test -f "$$lib" || { echo "ERROR: missing liberty file: $$lib" >&2; exit 1; }; \
	extra_libs="$(if $(filter real,$(SRAM_MODE)),$(call sram_libs_for,$(1)))"; \
	for slib in $$extra_libs; do \
		test -f "$$slib" || { echo "ERROR: missing SRAM liberty: $$slib" >&2; exit 1; }; \
	done; \
	echo "=== STA $(1) ==="; \
	$(ULIMIT_CMD) TOP="$(TOP)" NETLIST="$(NETLIST)" LIB="$$lib" EXTRA_LIBS="$$extra_libs" \
	CLK_PORT="$(CLK_PORT)" CLK_PERIOD="$(CLK_PERIOD)" CLK_UNC="$(CLK_UNC)" TOP_N="$(TOP_N)" \
	IO_DELAY="$(IO_DELAY)" OUT_LOAD="$(OUT_LOAD)" \
	JSON_OUT="$(REPORT_DIR)/sta_$(1).json" \
	RPT_OUT="$(REPORT_DIR)/sta_$(1).rpt" \
	$(STA) -no_init -no_splash -exit $(STA_TCL) \
		> "$(REPORT_DIR)/sta_$(1).log" 2>&1
endef

sta: $(NETLIST)
	@mkdir -p $(REPORT_DIR)
	$(foreach c,$(CORNERS),$(call run_sta_corner,$(c))$(newline))
	@echo "raw STA reports: $(REPORT_DIR)"

define newline


endef

summarize:
	@test -d '$(REPORT_DIR)' || { \
		echo "ERROR: missing report directory: $(REPORT_DIR)" >&2; \
		echo "       run 'make report' first, or pass RUN=<run> / RUN=latest" >&2; \
		exit 1; \
	}
	$(PYTHON) summarize.py \
		--run-dir '$(REPORT_DIR)' \
		--hw '$(HW)' \
		--top '$(TOP)' \
		--family '$(FAMILY)' \
		--sram-mode '$(SRAM_MODE)' \
		--sram-root '$(SRAM_ROOT)' \
		--sram-macros '$(SRAM_MACROS)' \
		--map-corner '$(MAP_CORNER)' \
		--corners '$(CORNERS)' \
		--period '$(CLK_PERIOD)' \
		--uncertainty '$(CLK_UNC)' \
		--io-delay '$(IO_DELAY)' \
		--out-load '$(OUT_LOAD)' \
		--top-n '$(TOP_N)' \
		--synth-log '$(SYNTH_LOG)' \
		--netlist '$(NETLIST)' \
		--liberty '$(MAP_LIB)'

report: sta summarize
	@if [ '$(RUN)' != 'latest' ]; then ln -sfn '$(RUN)' reports/latest; fi
	@echo "report: $(REPORT_DIR)/report.md"

clean:
	rm -rf build

distclean: clean
	rm -rf reports

print-config:
	@printf '%s\n' \
		'PDK=$(PDK)' \
		'HW=$(HW)' \
		'HW_STA_MK=$(HW_STA_MK)' \
		'RTL_DIR=$(RTL_DIR)' \
		'BUILD=$(BUILD)' \
		'TOP=$(TOP)' \
		'FAMILY=$(FAMILY)' \
		'SRAM_MODE=$(SRAM_MODE)' \
		'SRAM_MACROS=$(SRAM_MACROS)' \
		'MAP_CORNER=$(MAP_CORNER)' \
		'CORNERS=$(CORNERS)' \
		'CLK_PORT=$(CLK_PORT)' \
		'CLK_PERIOD=$(CLK_PERIOD)' \
		'CLK_UNC=$(CLK_UNC)' \
		'TOP_N=$(TOP_N)' \
		'MEM_LIMIT_GB=$(MEM_LIMIT_GB)' \
		'SLANG_FLAGS=$(SLANG_FLAGS)' \
		'RTL_DEFS=$(RTL_DEFS)' \
		'MAP_LIB=$(MAP_LIB)' \
		'RUN=$(RUN)'

help:
	@printf '%s\n' \
		'make [report]            synth + STA + Markdown report (HW=$(HW), SRAM_MODE=$(SRAM_MODE))' \
		'make HW=v3               analyze v3 (default real SRAM macros)' \
		'make HW=v4               analyze v4 (default stub logic-only mode)' \
		'make SRAM_MODE=stub      run logic-only placeholder SRAM flow' \
		'make synth               read_slang + Yosys synthesis/mapping/area' \
		'make sta                 run OpenSTA over $(CORNERS)' \
		'make summarize           generate reports/<RUN>/report.md (use RUN=latest)' \
		'make print-config        show resolved paths and options' \
		'make clean               remove build/' \
		'make distclean           remove build/ and reports/'
