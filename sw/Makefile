# =============================================================================
# Q1-NPU Software Stack (sw/)
#
# Usage:
#   make -C sw                 Build q1-infer with ACCE=soft (default)
#   make -C sw ACCE=remote     Build q1-infer against remote_sim TCP RTL backend
#   make -C sw test            Build & run unit tests (ACCE=soft or ACCE=remote)
# =============================================================================

ACCE ?= soft

CC ?= cc
AR ?= ar
CFLAGS ?= -O3 -Wall -Wextra -Wpedantic
override CFLAGS += -std=c11
LDLIBS += -lm
LINK_FLAGS := $(filter-out -std=c11,$(CFLAGS))

ifeq ($(ACCE),soft)
BUILD_DIR := build/soft
ACCEL_SRCS := accel/q1-accel-common.c accel/q1-accel-soft.c
else ifeq ($(ACCE),remote)
BUILD_DIR := build/remote
ACCEL_SRCS := accel/q1-accel-common.c accel/q1-driver-remote.c accel/q1-accel-hw.c
else
$(error Unsupported ACCE '$(ACCE)'; use ACCE=soft or ACCE=remote)
endif

CORE_SRCS := $(ACCEL_SRCS) util/q1-gguf.c util/q1-bpe.c qwen3/q1-qwen3.c
CORE_OBJS := $(addprefix $(BUILD_DIR)/,$(CORE_SRCS:.c=.o))
CLI_OBJ   := $(BUILD_DIR)/q1-infer.o
TEST_OBJ  := $(BUILD_DIR)/tests/test_q1_stack.o
LIB       := $(BUILD_DIR)/libq1.a
TEST_BIN  := $(BUILD_DIR)/test_q1_stack

DEPS := $(CORE_OBJS:.o=.d) $(CLI_OBJ:.o=.d) $(TEST_OBJ:.o=.d)

.PHONY: all q1-infer test test-remote clean

all: q1-infer

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(LIB): $(CORE_OBJS) Makefile
	$(AR) rcs $@ $(CORE_OBJS)

q1-infer: $(CLI_OBJ) $(LIB)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $(CLI_OBJ) $(LIB) $(LDLIBS)

$(TEST_BIN): $(TEST_OBJ) $(LIB)
	$(CC) $(LINK_FLAGS) $(LDFLAGS) -o $@ $(TEST_OBJ) $(LIB) $(LDLIBS)

test: $(TEST_BIN)
	./$(TEST_BIN)

test-remote:
	$(MAKE) -C ../hw/sim/remote_sim build
	$(MAKE) ACCE=remote build/remote/test_q1_stack
	python3 tests/run_remote_test.py ../hw/sim/remote_sim/build/Vbnn_sim_top ./build/remote/test_q1_stack

clean:
	$(RM) q1-infer
	$(RM) -r build

-include $(DEPS)
