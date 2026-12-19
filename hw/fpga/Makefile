# =============================================================================
# Q1-NPU FPGA Top-Level Dispatcher (hw/fpga/)
#
# Delegates all targets to hw/fpga/$(BOARD)/ (default BOARD=fz3b).
# Usage:
#   make -C hw/fpga                   # build FZ3B v3 .bit + .bit.bin + report.md
#   make -C hw/fpga HW=probe          # build FZ3B bring-up probe core
#   make -C hw/fpga synth             # synthesis-only check
#   make -C hw/fpga impl              # P&R + report (no bitstream)
#   make -C hw/fpga BOARD=fz3b clean
# =============================================================================

BOARD ?= fz3b

.PHONY: all bit impl route synth xsa bitbin summarize fakelib print-config clean distclean help
.DEFAULT_GOAL := bit

all bit impl route synth xsa bitbin summarize fakelib print-config clean distclean help:
	$(MAKE) -C $(BOARD) $@
