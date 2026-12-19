# STA target configuration for Q1-NPU v4.
# The last macro supports the compact VSP_DEPTH=256 configuration.
TOP         ?= q1_core_top
CLK_PORT    ?= clock
PKG_SV      ?= q1_pkg.sv
SRAM_MODE   ?= real
SRAM_MACROS ?= \
	ics55_ecos_sram_1024x128_m4_ww \
	ics55_ecos_sram_128x33_m4_ww \
	ics55_ecos_sram_256x32_m4_ww \
	ics55_ecos_sram_128x128_m4_ww \
	ics55_ecos_sram_64x128_m4_ww \
	ics55_ecos_sram_256x96_m4_ww \
	ics55_ecos_sram_512x128_m4_ww \
	ics55_ecos_sram_256x128_m4_ww
