# =============================================================================
# Vivado FPGA synthesis, place-and-route, and timing/resource reporting flow
# for Q1-NPU (no bitstream generation; focused on PPA & resource evaluation).
#
# Usage:
#   make                                  # synth + opt + place + route + report.md (v3, q1_soc_top, xczu3eg)
#   make synth                            # synthesis-only fast resource check
#   make HW=v2                            # evaluate v2 q1_soc_top
#   make TOP=q1_core_top                  # evaluate core-only (auto-uses CLK_PORT=clock)
#   make PART=xc7z020clg400-1             # evaluate on Zynq-7020
#   make CLK_PERIOD=4.000                 # 250 MHz target clock
#   make USE_FAKE_UDEV=0                  # disable container libudev.so.1 shim
#   make summarize RUN=latest             # re-generate report.md from existing run
#   make clean / distclean
# =============================================================================

SHELL := /bin/bash

HW              ?= v3
HW_DIR          ?= ../$(HW)
HW_STA_MK       ?= $(HW_DIR)/sta.mk
RTL_DIR         ?= $(HW_DIR)/rtl

TOP             ?= q1_soc_top
CLK_PORT        ?= $(if $(filter q1_soc_top,$(TOP)),ap_clk,clock)

# Reuse PKG_SV ordering from hw/<HW>/sta.mk if present (TOP/CLK_PORT already set above).
ifneq ($(wildcard $(HW_STA_MK)),)
include $(HW_STA_MK)
endif
PKG_SV          ?=

PART            ?= xczu3eg-sfvc784-1-i
CLK_PERIOD      ?= 5.000
OOC             ?= 1
FLATTEN         ?= rebuilt
JOBS            ?= 4
WRITE_DCP       ?= 0
VERILOG_DEFINES ?= TARGET_FPGA

# Vivado environment (defaults match headless container server)
VIVADO_SETTINGS ?= /root/Xilinx/2025.1/Vivado/settings64.sh
VIVADO          ?= vivado
CC              ?= gcc
PYTHON          ?= python3

# Container workaround: WebTalk/libudev device enumeration crashes during impl.
USE_FAKE_UDEV   ?= 1
FAKE_PROXY      ?= http://127.0.0.1:9

RUN             ?= $(HW)-$(TOP)-$(PART)-$(shell date +%Y%m%d-%H%M%S)
BUILD           := build/$(HW)/$(TOP)
FAKELIB_DIR     := build/fakelib
FAKELIB_SO      := $(FAKELIB_DIR)/libudev.so.1
XDC_FILE        := $(BUILD)/constraints.xdc
REPORT_DIR      := reports/$(RUN)

PKG_SV_PATHS    := $(foreach f,$(PKG_SV),$(RTL_DIR)/$(f))
ALL_SV          := $(sort $(wildcard $(RTL_DIR)/*.sv))
RTL_FILES       := $(PKG_SV_PATHS) $(filter-out $(PKG_SV_PATHS),$(ALL_SV))

ifeq ($(USE_FAKE_UDEV),1)
FAKELIB_DEP     := $(FAKELIB_SO)
VIVADO_ENV_PREP := export LD_LIBRARY_PATH="$(abspath $(FAKELIB_DIR)):$$LD_LIBRARY_PATH"; \
                   export HTTP_PROXY="$(FAKE_PROXY)"; \
                   export HTTPS_PROXY="$(FAKE_PROXY)";
else
FAKELIB_DEP     :=
VIVADO_ENV_PREP :=
endif

VIVADO_SOURCE   := if [ -f "$(VIVADO_SETTINGS)" ]; then source "$(VIVADO_SETTINGS)"; fi;

.PHONY: all report impl route synth summarize fakelib xdc print-config clean distclean help

.DEFAULT_GOAL := report

all: report

$(BUILD) $(FAKELIB_DIR):
	@mkdir -p $@

$(FAKELIB_SO): fake_udev.c | $(FAKELIB_DIR)
	$(CC) -shared -fPIC -O2 -Wl,-soname,libudev.so.1 -o $@ $<

fakelib: $(FAKELIB_SO)

xdc: $(XDC_FILE)

$(XDC_FILE): Makefile | $(BUILD)
	@mkdir -p $(BUILD)
	@printf 'create_clock -period %s -name sys_clk [get_ports %s]\n' '$(CLK_PERIOD)' '$(CLK_PORT)' > $@
	@if [ '$(OOC)' != '1' ]; then \
		printf '%s\n' \
			'set_property SEVERITY {Warning} [get_drc_checks NSTD-1]' \
			'set_property SEVERITY {Warning} [get_drc_checks UCIO-1]' >> $@; \
	fi

define RUN_VIVADO
	@test -n "$(strip $(RTL_FILES))" || { echo "ERROR: no .sv files found in $(RTL_DIR)" >&2; exit 1; }
	@mkdir -p "$(REPORT_DIR)"
	@set -euo pipefail; \
	$(VIVADO_SOURCE) \
	$(VIVADO_ENV_PREP) \
	command -v "$(VIVADO)" >/dev/null || { echo "ERROR: vivado not found (checked VIVADO_SETTINGS=$(VIVADO_SETTINGS))" >&2; exit 1; }; \
	HW="$(HW)" \
	PART="$(PART)" \
	TOP="$(TOP)" \
	RTL_FILES="$(abspath $(RTL_FILES))" \
	XDC_FILE="$(abspath $(XDC_FILE))" \
	OUT_DIR="$(abspath $(REPORT_DIR))" \
	STAGE="$(1)" \
	OOC="$(OOC)" \
	FLATTEN="$(FLATTEN)" \
	JOBS="$(JOBS)" \
	WRITE_DCP="$(WRITE_DCP)" \
	VERILOG_DEFINES="$(VERILOG_DEFINES)" \
	"$(VIVADO)" -mode batch -nojournal -log "$(REPORT_DIR)/vivado.log" -source build.tcl
	@$(PYTHON) summarize.py \
		--run-dir "$(REPORT_DIR)" \
		--hw "$(HW)" \
		--top "$(TOP)" \
		--part "$(PART)" \
		--clk-port "$(CLK_PORT)" \
		--period "$(CLK_PERIOD)" \
		--stage "$(1)" \
		--ooc "$(OOC)"
	@if [ "$(RUN)" != "latest" ]; then ln -sfn "$(RUN)" reports/latest; fi
	@echo "report: $(REPORT_DIR)/report.md"
endef

synth: $(XDC_FILE) $(FAKELIB_DEP)
	$(call RUN_VIVADO,synth)

impl: $(XDC_FILE) $(FAKELIB_DEP)
	$(call RUN_VIVADO,impl)

route: impl
report: impl

summarize:
	@test -d "$(REPORT_DIR)" || { \
		echo "ERROR: missing report directory: $(REPORT_DIR)" >&2; \
		echo "       pass RUN=<run> or RUN=latest" >&2; \
		exit 1; \
	}
	$(PYTHON) summarize.py \
		--run-dir "$(REPORT_DIR)" \
		--hw "$(HW)" \
		--top "$(TOP)" \
		--part "$(PART)" \
		--clk-port "$(CLK_PORT)" \
		--period "$(CLK_PERIOD)" \
		--stage "impl" \
		--ooc "$(OOC)"

print-config:
	@printf '%s\n' \
		'HW=$(HW)' \
		'RTL_DIR=$(RTL_DIR)' \
		'TOP=$(TOP)' \
		'CLK_PORT=$(CLK_PORT)' \
		'PART=$(PART)' \
		'CLK_PERIOD=$(CLK_PERIOD)' \
		'OOC=$(OOC)' \
		'FLATTEN=$(FLATTEN)' \
		'JOBS=$(JOBS)' \
		'WRITE_DCP=$(WRITE_DCP)' \
		'VERILOG_DEFINES=$(VERILOG_DEFINES)' \
		'VIVADO_SETTINGS=$(VIVADO_SETTINGS)' \
		'USE_FAKE_UDEV=$(USE_FAKE_UDEV)' \
		'RUN=$(RUN)' \
		'REPORT_DIR=$(REPORT_DIR)' \
		'RTL_FILES=$(RTL_FILES)'

clean:
	rm -rf build .Xil

distclean: clean
	rm -rf reports

help:
	@printf '%s\n' \
		'make [report|impl]     Synth + opt + place + route + Markdown report (no bitstream)' \
		'make synth             Fast synthesis-only resource/timing check' \
		'make summarize         Re-generate report.md (use RUN=latest or RUN=<dir>)' \
		'make fakelib           Build container libudev.so.1 shim only' \
		'make print-config      Show resolved paths, part, clock, and RTL file list' \
		'make clean             Remove build/ and .Xil/' \
		'make distclean         Remove build/, .Xil/, and reports/' \
		'' \
		'Common overrides:' \
		'  HW=v3|v2  TOP=q1_soc_top|q1_core_top  PART=xczu3eg-sfvc784-1-i' \
		'  CLK_PERIOD=5.000  OOC=1  JOBS=4  USE_FAKE_UDEV=1  WRITE_DCP=0'
