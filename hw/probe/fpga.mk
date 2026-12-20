# FPGA target configuration for Q1-Probe (platform bring-up and AXI benchmark core).
# Loaded by hw/fpga/common/common.mk; every entry is overridable on the make command line.

# Probe has no SystemVerilog package file.
PKG_SV          ?=

# PL clock and AXI data-path geometry.
PL_FREQ_MHZ     ?= 100
GMEM_ADDR_WIDTH ?= 40
GMEM_DATA_WIDTH ?= 64
HP_PORT         ?= hp0
HP_DATA_WIDTH   ?= $(if $(and $(filter hp0,$(HP_PORT)),$(filter 64,$(GMEM_DATA_WIDTH))),64,128)
