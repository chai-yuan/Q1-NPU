# STA target configuration for Q1-NPU v4.
# q1_core_top is the protocol-independent, area/timing signoff boundary;
# v4 does not bind real ICS55 SRAM macros yet, so default to logic-only stub mode.
TOP         ?= q1_core_top
CLK_PORT    ?= clock
PKG_SV      ?= q1_pkg.sv
SRAM_MODE   ?= stub
SRAM_MACROS ?=
