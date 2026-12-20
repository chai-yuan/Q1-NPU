# FPGA target configuration for Q1-NPU v3.
# Loaded by hw/fpga/common/common.mk; every entry is overridable on the make command line.

# SystemVerilog package files must be compiled before the rest of the RTL.
PKG_SV          ?= q1_pkg.sv q1_fp_math.sv

# PL clock and AXI data-path geometry.
PL_FREQ_MHZ     ?= 100
GMEM_ADDR_WIDTH ?= 40
GMEM_DATA_WIDTH ?= 64
HP_PORT         ?= hp0
HP_DATA_WIDTH   ?= $(if $(and $(filter hp0,$(HP_PORT)),$(filter 64,$(GMEM_DATA_WIDTH))),64,128)
