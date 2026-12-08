# STA target configuration for Q1-NPU v3.
TOP         ?= q1_core_top
CLK_PORT    ?= clock
PKG_SV      ?= q1_pkg.sv q1_fp_math.sv
SRAM_MACROS ?= \
	ics55_ecos_sram_256x144_m4_ww \
	ics55_ecos_sram_1024x128_m4 \
	ics55_ecos_sram_128x33_m4_ww \
	ics55_ecos_sram_256x128_m4_ww
