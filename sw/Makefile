# =============================================================================
# Q1-NPU Software Stack (sw/)
#
# Usage:
#   make -C sw                 Build q1-infer host + all model plugins (.so)
#   make -C sw test            Build & run unit tests (soft backend)
#   make -C sw test-remote     Build & run unit tests against hw/v2 Verilator sim
#   make -C sw test-remote-v4-perf   Benchmark v4 GEMM against Verilator
# =============================================================================

CC ?= cc
CFLAGS ?= -O3 -Wall -Wextra -Wpedantic
override CFLAGS += -std=c11 -fPIC
LDLIBS += -lm
LINK_FLAGS := $(filter-out -std=c11,$(CFLAGS))

BUILD_DIR  := build
OBJ_DIR    := $(BUILD_DIR)/obj
MODEL_DIR  := $(BUILD_DIR)/models

# ---------------- 分层源文件 ----------------

DRIVER_SRCS := \
	driver/q1-driver-core.c \
	driver/q1-transport-remote.c

ACCEL_CORE_SRCS := \
	accel/q1-accel-common.c \
	accel/q1-accel-soft.c \
	accel/q1-accel-v2.c \
	accel/q1-accel-v3.c \
	isa/v3/q1-v3-verify.c

UTIL_FP_SRCS := \
	util/q1-fp.c

UTIL_GGUF_SRCS := \
	util/q1-fp.c \
	util/q1-gguf.c

UTIL_ALL_SRCS := \
	util/q1-fp.c \
	util/q1-gguf.c \
	util/q1-bpe.c

UTIL_IMGIO_SRCS := \
	util/q1-imgio.c

QWEN3_COMMON_SRCS := \
	model/qwen3/common/q1-qwen3.c

# ---------------- 目标产物 ----------------

HOST_SRCS := q1-infer.c $(DRIVER_SRCS) $(UTIL_FP_SRCS) $(UTIL_IMGIO_SRCS)
HOST_OBJS := $(addprefix $(OBJ_DIR)/,$(HOST_SRCS:.c=.o))

TEST_SRCS := tests/test_q1_stack.c $(DRIVER_SRCS) $(ACCEL_CORE_SRCS) $(UTIL_FP_SRCS)
TEST_OBJS := $(addprefix $(OBJ_DIR)/,$(TEST_SRCS:.c=.o))
TEST_BIN  := $(BUILD_DIR)/tests/test_q1_stack

TEST_V4_COMMON    := $(addprefix $(OBJ_DIR)/,$(DRIVER_SRCS:.c=.o) $(UTIL_FP_SRCS:.c=.o))
TEST_V4_OBJS      := $(OBJ_DIR)/tests/test_v4_smoke.o $(TEST_V4_COMMON)
TEST_V4_BIN       := $(BUILD_DIR)/tests/test_v4_smoke
TEST_V4_PERF_OBJS := $(OBJ_DIR)/tests/test_v4_perf.o $(TEST_V4_COMMON)
TEST_V4_PERF_BIN  := $(BUILD_DIR)/tests/test_v4_perf

QWEN3_GENERIC_SRCS := \
	model/qwen3/generic/q1-qwen3-generic.c \
	$(QWEN3_COMMON_SRCS) \
	$(ACCEL_CORE_SRCS) \
	$(UTIL_ALL_SRCS)
QWEN3_GENERIC_OBJS := $(addprefix $(OBJ_DIR)/,$(QWEN3_GENERIC_SRCS:.c=.o))
QWEN3_GENERIC_SO   := $(MODEL_DIR)/q1_qwen3_generic.so

QWEN3_Q1V3_SRCS := \
	model/qwen3/q1v3/q1-qwen3-q1v3.c \
	isa/v3/q1-v3-verify.c \
	$(UTIL_ALL_SRCS)
QWEN3_Q1V3_OBJS := $(addprefix $(OBJ_DIR)/,$(QWEN3_Q1V3_SRCS:.c=.o))
QWEN3_Q1V3_SO   := $(MODEL_DIR)/q1_qwen3_q1v3.so

MAE_GENERIC_SRCS := \
	model/mae/generic/q1-mae-generic.c \
	$(ACCEL_CORE_SRCS) \
	$(UTIL_GGUF_SRCS)
MAE_GENERIC_OBJS := $(addprefix $(OBJ_DIR)/,$(MAE_GENERIC_SRCS:.c=.o))
MAE_GENERIC_SO   := $(MODEL_DIR)/q1_mae_generic.so

MODELS := $(QWEN3_GENERIC_SO) $(QWEN3_Q1V3_SO) $(MAE_GENERIC_SO)
ALL_OBJS := $(sort $(HOST_OBJS) $(TEST_OBJS) $(TEST_V4_OBJS) $(TEST_V4_PERF_OBJS) $(QWEN3_GENERIC_OBJS) $(QWEN3_Q1V3_OBJS) $(MAE_GENERIC_OBJS))
DEPS := $(ALL_OBJS:.o=.d)

.PHONY: all models q1-infer test test-remote test-remote-v3 test-remote-v4 test-remote-v4-perf clean

all: q1-infer models

models: $(MODELS)

$(OBJ_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

q1-infer: $(HOST_OBJS)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $(HOST_OBJS) $(LDLIBS) -ldl

$(QWEN3_GENERIC_SO): $(QWEN3_GENERIC_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -shared -Wl,-z,defs -o $@ $(QWEN3_GENERIC_OBJS) $(LDLIBS)

$(QWEN3_Q1V3_SO): $(QWEN3_Q1V3_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -shared -Wl,-z,defs -o $@ $(QWEN3_Q1V3_OBJS) $(LDLIBS)

$(MAE_GENERIC_SO): $(MAE_GENERIC_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -shared -Wl,-z,defs -o $@ $(MAE_GENERIC_OBJS) $(LDLIBS)

$(TEST_BIN): $(TEST_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $(TEST_OBJS) $(LDLIBS)

$(TEST_V4_BIN): $(TEST_V4_OBJS)
$(TEST_V4_PERF_BIN): $(TEST_V4_PERF_OBJS)
$(TEST_V4_BIN) $(TEST_V4_PERF_BIN):
	@mkdir -p $(dir $@)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

test: $(TEST_BIN)
	Q1_BACKEND=soft ./$(TEST_BIN)

SIM_ARGS ?=

test-remote: $(TEST_BIN)
	$(MAKE) -C ../hw/sim/remote_sim build
	Q1_SIM_ARGS="$(SIM_ARGS)" python3 tests/run_remote_test.py ../hw/sim/remote_sim/build/Vbnn_sim_top ./$(TEST_BIN)

test-remote-v3: $(TEST_BIN)
	$(MAKE) -C ../hw/sim/remote_sim HW=v3 build
	Q1_SIM_ARGS="$(SIM_ARGS)" python3 tests/run_remote_test.py ../hw/sim/remote_sim/build/Vbnn_sim_top ./$(TEST_BIN)

test-remote-v4: $(TEST_V4_BIN)
	$(MAKE) -C ../hw/sim/remote_sim HW=v4 build
	Q1_SIM_ARGS="$(SIM_ARGS)" python3 tests/run_remote_test.py ../hw/sim/remote_sim/build/Vbnn_sim_top ./$(TEST_V4_BIN)

test-remote-v4-perf: AXI_DATA_WIDTH ?= 128
test-remote-v4-perf: $(TEST_V4_PERF_BIN)
	$(MAKE) -C ../hw/sim/remote_sim HW=v4 AXI_DATA_WIDTH=$(AXI_DATA_WIDTH) build >&2
	Q1_SIM_ARGS="$(SIM_ARGS)" python3 tests/run_remote_test.py ../hw/sim/remote_sim/build/Vbnn_sim_top ./$(TEST_V4_PERF_BIN) $(AXI_DATA_WIDTH) $(PERF_ARGS)

clean:
	$(RM) q1-infer
	$(RM) -r $(BUILD_DIR)

-include $(DEPS)
