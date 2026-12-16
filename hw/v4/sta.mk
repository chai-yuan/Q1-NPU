# STA target configuration for Q1-NPU v4.
# q1_core_top is the protocol-independent, area/timing signoff boundary;
# v4 uses inferred 1RW SRAM primitives only, so no SRAM macros are listed.
TOP         ?= q1_core_top
CLK_PORT    ?= clock
PKG_SV      ?= q1_pkg.sv
SRAM_MACROS ?=
