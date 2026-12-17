# Verilator + TCP co-simulation for the Q1-NPU SoC top.
VERILATOR   ?= verilator
PYTHON      ?= python3
JOBS        ?= 2
HW          ?= v2
RTL_DIR     ?= ../../$(HW)/rtl
ifeq ($(HW),v4)
AXI_DATA_WIDTH ?= 128
else
AXI_DATA_WIDTH ?= 64
endif
DDR_PROFILE ?=
SIM_ARGS    ?=

# Example:
#   make HW=v3 run DDR_PROFILE=ddr4_zu3eg
#   make HW=v3 run SIM_ARGS="+ddr_profile=ddr4_zu3eg +ddr_stats=1"
ifneq ($(strip $(DDR_PROFILE)),)
EFFECTIVE_SIM_ARGS := +ddr_profile=$(DDR_PROFILE) $(SIM_ARGS)
else
EFFECTIVE_SIM_ARGS := $(SIM_ARGS)
endif

BUILD     := build
SIM       := $(BUILD)/Vbnn_sim_top
CASE      := ../simple_test/tests/case
REFERENCE := $(CASE)/memory_out.img

PKG_RTL    := $(wildcard $(RTL_DIR)/q1_pkg.sv $(RTL_DIR)/q1_fp_math.sv $(RTL_DIR)/bnn_fp_math.sv)
PLAT_RTL   := $(sort $(wildcard $(RTL_DIR)/plat/*.sv))
CORE_RTL   := $(PKG_RTL) $(PLAT_RTL) $(filter-out $(PKG_RTL),$(sort $(wildcard $(RTL_DIR)/*.sv)))
SIM_RTL    := $(sort $(wildcard ../sim_top/*.sv))
HW_CFG_KEY := $(HW)_axi$(AXI_DATA_WIDTH)
HW_CFG_STAMP := $(BUILD)/.hw_cfg
PREV_HW_CFG := $(shell cat $(HW_CFG_STAMP) 2>/dev/null)
ifneq ($(PREV_HW_CFG),$(HW_CFG_KEY))
.PHONY: $(SIM)
endif

.PHONY: all build run test clean help
.DEFAULT_GOAL := all

all: build
build: $(SIM)

$(SIM): $(SIM_RTL) $(CORE_RTL) remote_sim_main.cpp Makefile
	@if [ ! -f $(HW_CFG_STAMP) ] || [ "$$(cat $(HW_CFG_STAMP))" != "$(HW_CFG_KEY)" ]; then \
		rm -rf $(BUILD); \
		mkdir -p $(BUILD); \
		printf '%s\n' "$(HW_CFG_KEY)" > $(HW_CFG_STAMP); \
	fi
	$(VERILATOR) --cc --exe --build --assert -Wall -Wno-UNUSEDPARAM -Wno-UNUSEDSIGNAL -Wno-PINCONNECTEMPTY -Wno-SYMRSVDWORD -j $(JOBS) \
		-DTARGET_SIM \
		-GC_M_AXI_GMEM_DATA_WIDTH=$(AXI_DATA_WIDTH) \
		--Mdir $(BUILD) --top-module bnn_sim_top \
		-CFLAGS "-std=c++17 -pthread" \
		$(SIM_RTL) $(CORE_RTL) remote_sim_main.cpp

run: $(SIM)
	$(SIM) --port 12345 $(EFFECTIVE_SIM_ARGS)

# Run the regression test matching HW (v2: mock TCP client, v3: error & soft-reset DRAIN suite, v4: AXI error injection suite, probe: AXI probe suite).
test: $(SIM)
ifeq ($(HW),v4)
	$(PYTHON) tests/test_v4_axi_err.py
else ifeq ($(HW),v3)
	$(PYTHON) tests/test_v3_error_drain.py
else ifeq ($(HW),probe)
	$(PYTHON) tests/test_probe.py
else
	@if [ ! -f $(REFERENCE) ]; then $(MAKE) -C ../simple_test test; fi
	$(PYTHON) tests/mock_client.py --server $(SIM) \
		--commands $(CASE)/commands.hex --memory $(CASE)/memory.img \
		--output $(BUILD)/memory_out.img --reference $(REFERENCE)
endif

clean:
	rm -rf $(BUILD)

help:
	@printf '%s\n' \
		'make / make build   Build $(SIM)' \
		'make run            Start the TCP server on 127.0.0.1:12345 (supports DDR_PROFILE/SIM_ARGS)' \
		'make test           Run the committed case through the mock TCP client' \
		'make clean          Remove build outputs'
