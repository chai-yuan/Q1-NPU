# =============================================================================
# EdgeBoard Lite FZ3B (xczu3eg-sfvc784-1-i) full-SoC Vivado build flow
#
# Produces:
#   - fz3b_<HW>.bit      : standard Vivado bitstream
#   - fz3b_<HW>.bit.bin  : byte-swapped image for FZ3B Linux fpga_manager
#   - report.md          : dual-view report (whole SoC + q1_soc_top breakdown)
#   - fz3b_<HW>.xsa      : optional hardware handoff (when WRITE_XSA=1 / make xsa)
#
# Usage:
#   make                                  # v3 full build + .bit.bin + report.md
#   make HW=probe                         # fast bring-up probe core (~1K LUT)
#   make synth                            # synthesis-only resource/timing check
#   make impl                             # P&R + reports without bitstream
#   make xsa                              # full build + .xsa export
#   make PL_FREQ_MHZ=150                  # stricter timing sign-off frequency
#   make JOBS=4                           # single Vivado process, 4 threads
#   make USE_FAKE_UDEV=0                  # disable container libudev.so.1 shim
#   make summarize RUN=latest             # re-generate report.md
#   make clean / distclean
# =============================================================================

BOARD           := fz3b
COMMON_DIR      := ../common

include $(COMMON_DIR)/common.mk

PART            ?= xczu3eg-sfvc784-1-i
PL_FREQ_MHZ     ?= 100
GMEM_ADDR_WIDTH ?= $(if $(filter v2,$(HW)),32,40)
GMEM_DATA_WIDTH ?= $(if $(filter v2 v3 probe,$(HW)),64,128)
HP_PORT         ?= $(if $(filter 128,$(GMEM_DATA_WIDTH)),hp1,hp0)
HP_DATA_WIDTH   ?= $(if $(and $(filter hp0,$(HP_PORT)),$(filter 64,$(GMEM_DATA_WIDTH))),64,128)

RUN             ?= $(HW)-$(PL_FREQ_MHZ)m-$(shell date +%Y%m%d-%H%M%S)
PROJ_DIR        := build/proj-$(HW)
REPORT_DIR      := reports/$(RUN)
XDC_FILE        := constraints/fz3b.xdc

.PHONY: all bit impl route synth xsa bitbin summarize print-config clean distclean help

.DEFAULT_GOAL := bit

all: bit

define RUN_FZ3B
	@test -n "$(strip $(RTL_SV_FILES))" || { echo "ERROR: no .sv files found in $(RTL_DIR)" >&2; exit 1; }
	@mkdir -p "$(REPORT_DIR)"
	@set -euo pipefail; \
	$(VIVADO_SOURCE) \
	$(VIVADO_ENV_PREP) \
	command -v "$(VIVADO)" >/dev/null || { echo "ERROR: vivado not found (checked VIVADO_SETTINGS=$(VIVADO_SETTINGS))" >&2; exit 1; }; \
	HW="$(HW)" \
	PART="$(PART)" \
	RTL_SV_FILES="$(abspath $(RTL_SV_FILES))" \
	WRAP_V_FILE="$(abspath $(WRAP_V_FILE))" \
	XDC_FILE="$(abspath $(XDC_FILE))" \
	PROJ_DIR="$(abspath $(PROJ_DIR))" \
	OUT_DIR="$(abspath $(REPORT_DIR))" \
	STAGE="$(1)" \
	PL_FREQ_MHZ="$(PL_FREQ_MHZ)" \
	GMEM_ADDR_WIDTH="$(GMEM_ADDR_WIDTH)" \
	GMEM_DATA_WIDTH="$(GMEM_DATA_WIDTH)" \
	HP_PORT="$(HP_PORT)" \
	HP_DATA_WIDTH="$(HP_DATA_WIDTH)" \
	FLATTEN="$(FLATTEN)" \
	JOBS="$(JOBS)" \
	WRITE_DCP="$(WRITE_DCP)" \
	WRITE_XSA="$(2)" \
	VERILOG_DEFINES="$(VERILOG_DEFINES)" \
	"$(VIVADO)" -mode batch -nojournal -log "$(REPORT_DIR)/vivado.log" -source scripts/build.tcl
	@if [ "$(1)" = "bit" ]; then \
		$(PYTHON) $(COMMON_DIR)/bit2bin.py \
			"$(REPORT_DIR)/fz3b_$(HW).bit" \
			"$(REPORT_DIR)/fz3b_$(HW).bit.bin"; \
	fi
	@$(PYTHON) $(COMMON_DIR)/summarize.py \
		--run-dir "$(REPORT_DIR)" \
		--board "$(BOARD)" \
		--hw "$(HW)" \
		--part "$(PART)" \
		--pl-freq-mhz "$(PL_FREQ_MHZ)" \
		--stage "$(1)" \
		--gmem-addr-width "$(GMEM_ADDR_WIDTH)" \
		--gmem-data-width "$(GMEM_DATA_WIDTH)" \
		--hp-port "$(HP_PORT)" \
		--hp-data-width "$(HP_DATA_WIDTH)"
	@if [ "$(RUN)" != "latest" ]; then ln -sfn "$(RUN)" reports/latest; fi
	@echo "report : $(REPORT_DIR)/report.md"
	@if [ "$(1)" = "bit" ]; then echo "bitbin : $(REPORT_DIR)/fz3b_$(HW).bit.bin"; fi
endef

synth: $(FAKELIB_DEP)
	$(call RUN_FZ3B,synth,0)

impl: $(FAKELIB_DEP)
	$(call RUN_FZ3B,impl,0)

route: impl

bit: $(FAKELIB_DEP)
	$(call RUN_FZ3B,bit,$(WRITE_XSA))

xsa: $(FAKELIB_DEP)
	$(call RUN_FZ3B,bit,1)

bitbin:
	@test -f "$(REPORT_DIR)/fz3b_$(HW).bit" || { \
		echo "ERROR: missing $(REPORT_DIR)/fz3b_$(HW).bit (pass RUN=latest or RUN=<dir>)" >&2; \
		exit 1; \
	}
	$(PYTHON) $(COMMON_DIR)/bit2bin.py \
		"$(REPORT_DIR)/fz3b_$(HW).bit" \
		"$(REPORT_DIR)/fz3b_$(HW).bit.bin"

summarize:
	@test -d "$(REPORT_DIR)" || { \
		echo "ERROR: missing report directory: $(REPORT_DIR) (pass RUN=latest or RUN=<dir>)" >&2; \
		exit 1; \
	}
	$(PYTHON) $(COMMON_DIR)/summarize.py \
		--run-dir "$(REPORT_DIR)" \
		--board "$(BOARD)" \
		--hw "$(HW)" \
		--part "$(PART)" \
		--pl-freq-mhz "$(PL_FREQ_MHZ)" \
		--stage "bit" \
		--gmem-addr-width "$(GMEM_ADDR_WIDTH)" \
		--gmem-data-width "$(GMEM_DATA_WIDTH)" \
		--hp-port "$(HP_PORT)" \
		--hp-data-width "$(HP_DATA_WIDTH)"

print-config:
	@printf '%s\n' \
		'BOARD=$(BOARD)' \
		'HW=$(HW)' \
		'RTL_DIR=$(RTL_DIR)' \
		'PART=$(PART)' \
		'PL_FREQ_MHZ=$(PL_FREQ_MHZ)' \
		'GMEM_ADDR_WIDTH=$(GMEM_ADDR_WIDTH)' \
		'GMEM_DATA_WIDTH=$(GMEM_DATA_WIDTH)' \
		'HP_PORT=$(HP_PORT)' \
		'HP_DATA_WIDTH=$(HP_DATA_WIDTH)' \
		'FLATTEN=$(FLATTEN)' \
		'JOBS=$(JOBS)' \
		'WRITE_DCP=$(WRITE_DCP)' \
		'WRITE_XSA=$(WRITE_XSA)' \
		'VERILOG_DEFINES=$(VERILOG_DEFINES)' \
		'VIVADO_SETTINGS=$(VIVADO_SETTINGS)' \
		'USE_FAKE_UDEV=$(USE_FAKE_UDEV)' \
		'RUN=$(RUN)' \
		'PROJ_DIR=$(PROJ_DIR)' \
		'REPORT_DIR=$(REPORT_DIR)' \
		'WRAP_V_FILE=$(WRAP_V_FILE)' \
		'RTL_SV_FILES=$(RTL_SV_FILES)'

clean:
	rm -rf build .Xil

distclean: clean
	rm -rf reports

help:
	@printf '%s\n' \
		'make [bit]             Full SoC build -> .bit + .bit.bin (fpga_manager) + report.md' \
		'make synth             Synthesis-only resource/timing check (single Vivado process)' \
		'make impl              Synth + opt + place + route + report.md (no bitstream)' \
		'make xsa               Full build + export .xsa hardware platform' \
		'make bitbin            Convert existing .bit -> .bit.bin (pass RUN=latest|<dir>)' \
		'make summarize         Re-generate report.md (pass RUN=latest|<dir>)' \
		'make print-config      Show resolved paths, part, clock, and RTL file list' \
		'make clean             Remove build/ and .Xil/' \
		'make distclean         Remove build/, .Xil/, and reports/' \
		'' \
		'Common overrides:' \
		'  HW=v4|v3|probe|v2  PL_FREQ_MHZ=100  HP_PORT=hp0|hp1|hp2|hp3  GMEM_DATA_WIDTH=64|128  JOBS=4'
