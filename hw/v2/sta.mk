# STA target configuration for Q1-NPU v2.
TOP         ?= bnn_core_top
CLK_PORT    ?= clock
PKG_SV      ?= bnn_fp_math.sv
SRAM_MACROS ?= \
	ics55_ecos_sram_128x144_m4_ww \
	ics55_ecos_sram_1024x128_m4
