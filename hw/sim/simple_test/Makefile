# Verilator + DPI-C regression flow for the Q1-NPU simulation top.
VERILATOR   ?= verilator
PYTHON      ?= python3
JOBS        ?= 2
HW          ?= v2
RTL_DIR     ?= ../../$(HW)/rtl
MODEL       ?= ../../../qwen3-zh-5k.gguf
DDR_PROFILE ?=
SIM_ARGS    ?=

# Example:
#   make HW=v3 test DDR_PROFILE=ddr4_zu3eg
#   make HW=v3 test SIM_ARGS="+ddr_profile=ddr4_zu3eg +ddr_stats=1"
ifneq ($(strip $(DDR_PROFILE)),)
EFFECTIVE_SIM_ARGS := +ddr_profile=$(DDR_PROFILE) $(SIM_ARGS)
else
EFFECTIVE_SIM_ARGS := $(SIM_ARGS)
endif

BUILD     := build
DATA_DIR  := tests/case
SIM       := $(BUILD)/Vbnn_sim_top

PKG_RTL    := $(wildcard $(RTL_DIR)/q1_pkg.sv $(RTL_DIR)/q1_fp_math.sv $(RTL_DIR)/bnn_fp_math.sv)
CORE_RTL   := $(PKG_RTL) $(filter-out $(PKG_RTL),$(sort $(wildcard $(RTL_DIR)/*.sv)))
SIM_RTL    := $(sort $(wildcard ../sim_top/*.sv))

.PHONY: all build test run gen check clean help
.DEFAULT_GOAL := all

all: build
build: $(SIM)

$(SIM): $(SIM_RTL) $(CORE_RTL) simple_test_main.cpp Makefile
	$(VERILATOR) --cc --exe --build --assert -Wall -Wno-UNUSEDPARAM -Wno-UNUSEDSIGNAL -j $(JOBS) \
		-DTARGET_SIM \
		--Mdir $(BUILD) --top-module bnn_sim_top \
		-CFLAGS "-std=c++17" \
		$(SIM_RTL) $(CORE_RTL) simple_test_main.cpp

# Run the regression test matching HW (v2: committed Qwen3 case, v3: end-to-end smoke suite).
test: $(SIM)
ifeq ($(HW),v3)
	$(PYTHON) tests/test_v3_smoke.py $(EFFECTIVE_SIM_ARGS)
else
	$(SIM) $(DATA_DIR)/commands.hex $(DATA_DIR)/memory.img $(EFFECTIVE_SIM_ARGS)
	$(PYTHON) tests/check_model_case.py $(DATA_DIR)
endif

# Run the committed case without checking.
run: $(SIM)
	$(SIM) $(DATA_DIR)/commands.hex $(DATA_DIR)/memory.img $(EFFECTIVE_SIM_ARGS)

# Regenerate tests/case from the Qwen3 GGUF (requires numpy and the model).
gen:
	$(PYTHON) tests/gen_model_case.py --model $(MODEL) --out $(DATA_DIR)

# Verify the last run of the committed case.
check:
	$(PYTHON) tests/check_model_case.py $(DATA_DIR)

clean:
	rm -rf $(BUILD)
	rm -f $(DATA_DIR)/memory_out.img $(DATA_DIR)/memory_profile.txt \
		$(DATA_DIR)/memory_trace.json $(DATA_DIR)/memory_flame.folded

help:
	@printf '%s\n' \
		'make / make build   Build $(SIM)' \
		'make test           Run the committed case and verify with golden tolerance' \
		'make run            Run the committed tests/case case' \
		'make gen [MODEL=K]  Regenerate tests/case from a Qwen3-zh-5k GGUF' \
		'make check          Verify tests/case/memory_out.img from the last run' \
		'make clean          Remove build outputs and generated profiles'
