ARCH          ?= arm64
CROSS_COMPILE ?= aarch64-linux-gnu-
KDIR          ?= $(CURDIR)/../local-notes/FZ3B/custom-os/build/linux
ZIG           ?= $(shell command -v zig 2>/dev/null || echo $(HOME)/.local/bin/zig)

.PHONY: all module test clean

all: module

module:
	$(MAKE) -C $(KDIR) M=$(CURDIR) ARCH=$(ARCH) CROSS_COMPILE=$(CROSS_COMPILE) modules

test: tests/q1_drv_test

tests/q1_drv_test: tests/q1_drv_test.c uapi/q1_npu_uapi.h
	$(ZIG) cc -target aarch64-linux-musl -static -O2 -s -Wall -Wextra \
		-I$(CURDIR) -o $@ $<

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) ARCH=$(ARCH) CROSS_COMPILE=$(CROSS_COMPILE) clean
	rm -f tests/q1_drv_test
