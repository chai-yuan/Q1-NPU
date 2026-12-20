# =============================================================================
# Common Makefile fragment shared by board-specific Vivado flows (hw/fpga/*).
# Expects BOARD_DIR to be the board directory (default: current working dir)
# and COMMON_DIR to point to hw/fpga/common.
# =============================================================================

SHELL := /bin/bash

COMMON_DIR      ?= ../common
HW              ?= v3
HW_DIR          ?= ../../$(HW)
HW_FPGA_MK      ?= $(HW_DIR)/fpga.mk
RTL_DIR         ?= $(HW_DIR)/rtl

# Load per-version FPGA target manifest (defines PKG_SV, RTL_SUBDIRS, PL_FREQ_MHZ, ...).
# Command-line variables are preserved because the manifest uses ?= assignments.
ifneq ($(wildcard $(HW_FPGA_MK)),)
include $(HW_FPGA_MK)
endif

# Fallbacks for projects without a fpga.mk; the per-project manifest wins when present.
PL_FREQ_MHZ     ?= 100
GMEM_ADDR_WIDTH ?= 40
GMEM_DATA_WIDTH ?= 64
HP_PORT         ?= hp0
HP_DATA_WIDTH   ?= $(if $(and $(filter hp0,$(HP_PORT)),$(filter 64,$(GMEM_DATA_WIDTH))),64,128)

PKG_SV_PATHS    := $(foreach f,$(PKG_SV),$(RTL_DIR)/$(f))
ALL_SV          := $(sort $(wildcard $(RTL_DIR)/*.sv) $(foreach d,$(RTL_SUBDIRS),$(wildcard $(RTL_DIR)/$(d)/*.sv)))
RTL_SV_FILES    := $(PKG_SV_PATHS) $(filter-out $(PKG_SV_PATHS),$(ALL_SV))
WRAP_V_FILE     := $(COMMON_DIR)/q1_soc_v_wrap.v

# Vivado environment (defaults match headless container server)
VIVADO_SETTINGS ?= /root/Xilinx/2025.1/Vivado/settings64.sh
VIVADO          ?= vivado
CC              ?= gcc
PYTHON          ?= python3

# Memory-friendly defaults: single Vivado process, bounded thread count.
JOBS            ?= 4
FLATTEN         ?= rebuilt
WRITE_DCP       ?= 0
WRITE_XSA       ?= 0
VERILOG_DEFINES ?= TARGET_FPGA

# Container workaround: WebTalk/libudev device enumeration crashes during impl.
USE_FAKE_UDEV   ?= 1
FAKE_PROXY      ?= http://127.0.0.1:9

FAKELIB_DIR     := build/fakelib
FAKELIB_SO      := $(FAKELIB_DIR)/libudev.so.1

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

$(FAKELIB_DIR):
	@mkdir -p $@

$(FAKELIB_SO): $(COMMON_DIR)/fake_udev.c | $(FAKELIB_DIR)
	$(CC) -shared -fPIC -O2 -Wl,-soname,libudev.so.1 -o $@ $<

.PHONY: fakelib
fakelib: $(FAKELIB_SO)
