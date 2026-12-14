# =============================================================================
# Q1-NPU Hardware Top-Level Makefile (hw/)
#
# Usage:
#   make -C hw build           Build both simple_test and remote_sim simulators
#   make -C hw test            Run offline regression + TCP co-sim test
#   make -C hw simple-test     Run offline Verilator + DPI-C regression
#   make -C hw remote-test     Run Verilator + TCP co-simulation regression
#   make -C hw remote-run      Launch TCP co-simulation server on 127.0.0.1:12345
#   make -C hw sta             Run Yosys + OpenSTA post-synthesis timing/area flow
#   make -C hw fpga            Run Vivado FPGA synth + P&R reporting flow
#   make -C hw clean           Clean build outputs across sim/, sta/, and fpga/
# =============================================================================

HW          ?= v2
DDR_PROFILE ?=
SIM_ARGS    ?=

.PHONY: all build test simple-test remote-test remote-run sta fpga clean help
.DEFAULT_GOAL := build

all: build

build:
	$(MAKE) -C sim/simple_test HW=$(HW) build
	$(MAKE) -C sim/remote_sim HW=$(HW) build

test: simple-test remote-test

simple-test:
	$(MAKE) -C sim/simple_test HW=$(HW) DDR_PROFILE="$(DDR_PROFILE)" SIM_ARGS="$(SIM_ARGS)" test

remote-test:
	$(MAKE) -C sim/remote_sim HW=$(HW) DDR_PROFILE="$(DDR_PROFILE)" SIM_ARGS="$(SIM_ARGS)" test

remote-run:
	$(MAKE) -C sim/remote_sim HW=$(HW) DDR_PROFILE="$(DDR_PROFILE)" SIM_ARGS="$(SIM_ARGS)" run

sta:
	$(MAKE) -C sta HW=$(HW)

fpga:
	$(MAKE) -C fpga HW=$(HW)

clean:
	$(MAKE) -C sim/simple_test clean
	$(MAKE) -C sim/remote_sim clean
	$(MAKE) -C sta clean
	$(MAKE) -C fpga clean

help:
	@printf '%s\n' \
		'make [build]        Build simple_test and remote_sim (HW=$(HW))' \
		'make test           Run simple_test and remote_sim regressions' \
		'make simple-test    Run sim/simple_test fixed-case regression' \
		'make remote-test    Run sim/remote_sim TCP co-sim test' \
		'make remote-run     Start TCP co-sim server on 127.0.0.1:12345' \
		'make sta            Run Yosys + OpenSTA timing/area flow' \
		'make fpga           Run Vivado FPGA synth + P&R reporting flow' \
		'make clean          Remove build outputs in sim/, sta/, and fpga/'
