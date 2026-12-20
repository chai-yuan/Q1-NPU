# FPGA target configuration for Q1-NPU v4.
# Loaded by hw/fpga/common/common.mk; every entry is overridable on the make command line.

# SystemVerilog package files must be compiled before the rest of the RTL.
PKG_SV          ?= q1_pkg.sv

# Platform primitives and the target check live one level below rtl/ and must be
# compiled together with the top-level RTL.
RTL_SUBDIRS     ?= plat

# PL clock and AXI data-path geometry.
PL_FREQ_MHZ     ?= 100
GMEM_ADDR_WIDTH ?= 40
GMEM_DATA_WIDTH ?= 128
HP_PORT         ?= hp1
HP_DATA_WIDTH   ?= $(if $(and $(filter hp0,$(HP_PORT)),$(filter 64,$(GMEM_DATA_WIDTH))),64,128)
