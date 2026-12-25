# =============================================================================
# Q1-NPU Software Stack (sw/)
#
# Usage:
#   make -C sw                      Build q1-infer (TRANSPORT=remote) + model plugins (.so)
#   make -C sw q1-infer-soft        Build single-binary pure-CPU q1-infer-soft (zero driver/dlopen)
#   make -C sw dist-soft            Cross-compile standalone q1-infer-soft binaries via zig cc
#                                   (Linux x86_64/aarch64 musl-static + Windows x86_64 .exe)
#   make -C sw TRANSPORT=devmem     Build q1-infer for real FPGA board (/dev/mem, e.g. FZ3B)
#   make -C sw CC="zig cc -target aarch64-linux-gnu.2.27" TRANSPORT=devmem
#                                   Cross-compile FPGA board binaries via zig cc
#   make -C sw test                 Build & run pure-software framework + GGUF contract tests
#   make -C sw test-remote-v4       Run v4 RTL smoke tests against Verilator
#   make -C sw test-remote-v4-perf  Benchmark v4 GEMM against Verilator
# =============================================================================

CC ?= cc
ZIG ?= zig
TRANSPORT ?= remote
ifeq ($(filter $(TRANSPORT),remote devmem),)
$(error Unsupported TRANSPORT='$(TRANSPORT)' (expected remote or devmem))
endif
SW_VERSION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)
CFLAGS ?= -O3 -Wall -Wextra -Wpedantic
override CFLAGS += -std=c11 -fPIC -DQ1_SW_VERSION=\"$(SW_VERSION)\"
LDLIBS += -lm
LINK_FLAGS := $(filter-out -std=c11,$(CFLAGS))

BUILD_DIR    := build
OBJ_DIR      := $(BUILD_DIR)/obj
SOFT_OBJ_DIR := $(BUILD_DIR)/obj-soft
MODEL_DIR    := $(BUILD_DIR)/models
DIST_DIR     := $(BUILD_DIR)/dist

# ---------------- 分层源文件 ----------------

DRIVER_SRCS := \
	driver/q1-driver-core.c \
	driver/q1-transport-$(TRANSPORT).c

TRANSPORT_STAMP := $(OBJ_DIR)/.transport-$(TRANSPORT)

UTIL_FP_SRCS := \
	util/q1-fp.c

UTIL_GGUF_SRCS := \
	util/q1-fp.c \
	util/q1-format.c \
	util/q1-gguf.c

UTIL_SOFT_SRCS := \
	$(UTIL_GGUF_SRCS) \
	util/q1-soft-linear.c

UTIL_IMGIO_SRCS := \
	util/q1-imgio.c

ISA_V4_SRCS := \
	isa/v4/q1-v4-fmt.c \
	isa/v4/q1-v4-cmd.c

ISA_V4_EXEC_SRCS := \
	$(ISA_V4_SRCS) \
	isa/v4/q1-v4-linear.c

# ---------------- 目标产物 ----------------

HOST_SRCS := q1-infer.c $(DRIVER_SRCS) $(UTIL_GGUF_SRCS) $(UTIL_IMGIO_SRCS)
HOST_OBJS := $(addprefix $(OBJ_DIR)/,$(HOST_SRCS:.c=.o))

# 纯 CPU 单文件静态推理/校验工具（零硬件驱动、零 dlopen、全平台可移植）
STATIC_SOFT_SRCS := \
	q1-infer.c \
	model/qwen3/soft/q1-qwen3-soft.c \
	model/mae/soft/q1-mae-soft.c \
	$(UTIL_SOFT_SRCS) \
	util/q1-bpe.c \
	util/q1-imgio.c
STATIC_SOFT_OBJS := $(addprefix $(SOFT_OBJ_DIR)/,$(STATIC_SOFT_SRCS:.c=.o))
STATIC_SOFT_DEFS := -DQ1_INFER_STATIC_SOFT -DQ1_MODEL_STATIC_ONLY

DIST_LINUX_X64   := $(DIST_DIR)/q1-infer-soft-linux-x86_64
DIST_LINUX_ARM64 := $(DIST_DIR)/q1-infer-soft-linux-aarch64
DIST_WIN_X64     := $(DIST_DIR)/q1-infer-soft-windows-x86_64.exe
ZIG_DIST_FLAGS   := -std=c11 -O3 -s -fno-sanitize=undefined -Wall -Wextra -Wpedantic \
                    -DQ1_SW_VERSION=\"$(SW_VERSION)\" $(STATIC_SOFT_DEFS)

TEST_SRCS := tests/test_sw_framework.c $(DRIVER_SRCS) $(UTIL_SOFT_SRCS) $(UTIL_IMGIO_SRCS) $(ISA_V4_SRCS)
TEST_OBJS := $(addprefix $(OBJ_DIR)/,$(TEST_SRCS:.c=.o))
TEST_BIN  := $(BUILD_DIR)/tests/test_sw_framework

TEST_V4_COMMON    := $(addprefix $(OBJ_DIR)/,$(DRIVER_SRCS:.c=.o) $(UTIL_FP_SRCS:.c=.o))
TEST_V4_OBJS      := $(OBJ_DIR)/tests/test_v4_smoke.o $(TEST_V4_COMMON)
TEST_V4_BIN       := $(BUILD_DIR)/tests/test_v4_smoke
TEST_V4_PERF_OBJS := $(OBJ_DIR)/tests/test_v4_perf.o $(TEST_V4_COMMON)
TEST_V4_PERF_BIN  := $(BUILD_DIR)/tests/test_v4_perf

QWEN3_SOFT_SRCS := \
	model/qwen3/soft/q1-qwen3-soft.c \
	$(UTIL_SOFT_SRCS) \
	util/q1-bpe.c
QWEN3_SOFT_OBJS := $(addprefix $(OBJ_DIR)/,$(QWEN3_SOFT_SRCS:.c=.o))
QWEN3_SOFT_SO   := $(MODEL_DIR)/q1_qwen3_soft.so

QWEN3_Q1V3_SRCS := \
	model/qwen3/q1v3/q1-qwen3-q1v3.c \
	isa/v3/q1-v3-verify.c \
	$(UTIL_GGUF_SRCS) \
	util/q1-bpe.c
QWEN3_Q1V3_OBJS := $(addprefix $(OBJ_DIR)/,$(QWEN3_Q1V3_SRCS:.c=.o))
QWEN3_Q1V3_SO   := $(MODEL_DIR)/q1_qwen3_q1v3.so

QWEN3_Q1V4_SRCS := \
	model/qwen3/q1v4/q1-qwen3-q1v4.c \
	model/qwen3/q1v4/q1-qwen3-kernels.c \
	$(ISA_V4_EXEC_SRCS) \
	$(UTIL_SOFT_SRCS) \
	util/q1-bpe.c
QWEN3_Q1V4_OBJS := $(addprefix $(OBJ_DIR)/,$(QWEN3_Q1V4_SRCS:.c=.o))
QWEN3_Q1V4_SO   := $(MODEL_DIR)/q1_qwen3_q1v4.so

TEST_QWEN3_V4_OBJS := $(OBJ_DIR)/tests/test_qwen3_v4.o $(QWEN3_Q1V4_OBJS) $(addprefix $(OBJ_DIR)/,$(DRIVER_SRCS:.c=.o))
TEST_QWEN3_V4_BIN := $(BUILD_DIR)/tests/test_qwen3_v4

MAE_SOFT_SRCS := \
	model/mae/soft/q1-mae-soft.c \
	$(UTIL_SOFT_SRCS)
MAE_SOFT_OBJS := $(addprefix $(OBJ_DIR)/,$(MAE_SOFT_SRCS:.c=.o))
MAE_SOFT_SO   := $(MODEL_DIR)/q1_mae_soft.so

MODELS   := $(QWEN3_SOFT_SO) $(QWEN3_Q1V3_SO) $(QWEN3_Q1V4_SO) $(MAE_SOFT_SO)
ALL_OBJS := $(sort $(HOST_OBJS) $(STATIC_SOFT_OBJS) $(TEST_OBJS) $(TEST_V4_OBJS) $(TEST_V4_PERF_OBJS) $(TEST_QWEN3_V4_OBJS) \
                   $(QWEN3_SOFT_OBJS) $(QWEN3_Q1V3_OBJS) $(QWEN3_Q1V4_OBJS) $(MAE_SOFT_OBJS))
DEPS     := $(ALL_OBJS:.o=.d)

.PHONY: all models q1-infer q1-infer-soft dist-soft test test-gguf-contract test-remote-v4 test-remote-v4-perf test-remote-qwen3-v4 clean

all: q1-infer models

models: $(MODELS)

$(OBJ_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(SOFT_OBJ_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STATIC_SOFT_DEFS) -MMD -MP -c $< -o $@

$(TRANSPORT_STAMP):
	@mkdir -p $(dir $@)
	@$(RM) $(OBJ_DIR)/.transport-*
	@touch $@

q1-infer: $(HOST_OBJS) $(TRANSPORT_STAMP)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $(HOST_OBJS) $(LDLIBS) -ldl

q1-infer-soft: $(STATIC_SOFT_OBJS)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $(STATIC_SOFT_OBJS) $(LDLIBS)

dist-soft: $(DIST_LINUX_X64) $(DIST_LINUX_ARM64) $(DIST_WIN_X64)
	@echo "[OK] Built standalone q1-infer-soft binaries in $(DIST_DIR)/"

$(DIST_LINUX_X64): $(STATIC_SOFT_SRCS)
	@mkdir -p $(dir $@)
	$(ZIG) cc -target x86_64-linux-musl -static $(ZIG_DIST_FLAGS) -o $@ $(STATIC_SOFT_SRCS) -lm

$(DIST_LINUX_ARM64): $(STATIC_SOFT_SRCS)
	@mkdir -p $(dir $@)
	$(ZIG) cc -target aarch64-linux-musl -static $(ZIG_DIST_FLAGS) -o $@ $(STATIC_SOFT_SRCS) -lm

$(DIST_WIN_X64): $(STATIC_SOFT_SRCS)
	@mkdir -p $(dir $@)
	$(ZIG) cc -target x86_64-windows-gnu $(ZIG_DIST_FLAGS) -o $@ $(STATIC_SOFT_SRCS) -lm

$(QWEN3_SOFT_SO): $(QWEN3_SOFT_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -shared -Wl,-z,defs -o $@ $(QWEN3_SOFT_OBJS) $(LDLIBS)

$(QWEN3_Q1V3_SO): $(QWEN3_Q1V3_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -shared -Wl,-z,defs -o $@ $(QWEN3_Q1V3_OBJS) $(LDLIBS)

$(QWEN3_Q1V4_SO): $(QWEN3_Q1V4_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -shared -Wl,-z,defs -o $@ $(QWEN3_Q1V4_OBJS) $(LDLIBS)

$(MAE_SOFT_SO): $(MAE_SOFT_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -shared -Wl,-z,defs -o $@ $(MAE_SOFT_OBJS) $(LDLIBS)

$(TEST_BIN): $(TEST_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $(TEST_OBJS) $(LDLIBS) -ldl

$(TEST_V4_BIN): $(TEST_V4_OBJS)
$(TEST_V4_PERF_BIN): $(TEST_V4_PERF_OBJS)
$(TEST_QWEN3_V4_BIN): $(TEST_QWEN3_V4_OBJS)
$(TEST_V4_BIN) $(TEST_V4_PERF_BIN) $(TEST_QWEN3_V4_BIN): $(TRANSPORT_STAMP)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $(filter %.o,$^) $(LDLIBS)

test-gguf-contract: q1-infer q1-infer-soft models
	python3 tests/test_gguf_contract.py

test: q1-infer q1-infer-soft models $(TEST_BIN)
	./$(TEST_BIN)
	python3 tests/test_gguf_contract.py

SIM_ARGS ?=

test-remote-qwen3-v4: $(TEST_QWEN3_V4_BIN)
	$(MAKE) -C ../hw/sim/remote_sim HW=v4 build
	Q1_SIM_ARGS="$(SIM_ARGS)" python3 tests/run_qwen3_v4.py ../hw/sim/remote_sim/build/Vbnn_sim_top $(TEST_QWEN3_V4_BIN)

test-remote-v4: $(TEST_V4_BIN)
	$(MAKE) -C ../hw/sim/remote_sim HW=v4 build
	Q1_SIM_ARGS="$(SIM_ARGS)" python3 tests/run_remote_test.py ../hw/sim/remote_sim/build/Vbnn_sim_top ./$(TEST_V4_BIN)

test-remote-v4-perf: AXI_DATA_WIDTH ?= 128
test-remote-v4-perf: $(TEST_V4_PERF_BIN)
	$(MAKE) -C ../hw/sim/remote_sim HW=v4 AXI_DATA_WIDTH=$(AXI_DATA_WIDTH) build >&2
	Q1_SIM_ARGS="$(SIM_ARGS)" python3 tests/run_remote_test.py ../hw/sim/remote_sim/build/Vbnn_sim_top ./$(TEST_V4_PERF_BIN) $(AXI_DATA_WIDTH) $(PERF_ARGS)

clean:
	$(RM) q1-infer q1-infer-soft
	$(RM) -r $(BUILD_DIR)

-include $(DEPS)
