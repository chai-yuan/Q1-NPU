# Q1-NPU Linux Kernel Driver (`linux-driver/`)

Out-of-tree Linux `platform_driver` + `miscdevice` driver exposing `/dev/q1_npu` for Q1-NPU PL accelerators (`probe` / `v2` / `v3` / `v4`) on ZynqMP (FZ3B) and compatible ARM64 SoCs.

## Features

- **Device Tree Binding**: Matches `q1,npu-v4`, `q1,npu-v3`, `q1,npu` (`reg` CSR @ `0xA000_0000`, `interrupts` GIC SPI 89 / IRQ 121, `memory-region` high CMA).
- **Safe Boot-Time Probe**: Does not touch PL CSR during `probe()`, allowing `insmod q1_npu.ko` even before a bitstream is programmed via `fpga_manager`.
- **Dual-Pool Chunked DMA Allocator**:
  - Supports 1 MiB / 2 MiB (or larger) physically contiguous chunks across `q1_cma_high` (DDR_HIGH), `linux,cma` (DDR_LOW), and buddy pages (**3.0+ GiB** usable on 4 GiB FZ3B).
  - Default **Write-Back Cacheable** `mmap()` with range-based `Q1_IOC_MEM_SYNC` (`TO_DEVICE` / `FROM_DEVICE`), plus optional `Q1_MEM_F_WC` coherent allocation.
  - Refcounted VMAs (`kref` + `vm_ops`) prevent use-after-free and automatically reclaim all buffers on process exit/crash.
- **Hybrid Execution Interface (Plan C)**:
  - Main path: `Q1_IOC_SUBMIT` + `Q1_IOC_RESET` (hardware mutex, GIC IRQ sleep, automatic timeout soft-reset).
  - Transport / Probe path: `Q1_IOC_MMIO_READ` / `Q1_IOC_MMIO_WRITE`, `mmap(offset=0)` for CSR, and `Q1_IOC_WAIT_IRQ`.
- **Owner Tracking & Diagnostics**:
  - `Q1_IOC_CLAIM` / `Q1_IOC_YIELD` tracks cross-process volatile on-chip state ownership.
  - `cat /dev/q1_npu` dumps `CORE_ID`, CSR status, IRQ count, and active DMA usage.

## Build

```sh
# Build q1_npu.ko against the custom Linux 6.12 build tree
make -C linux-driver KDIR=/path/to/linux/build

# Build static aarch64 userspace verification tool (uses zig cc)
make -C linux-driver test
```

## On-Board Usage

```sh
insmod q1_npu.ko
cat /dev/q1_npu
./q1_drv_test 3200
```
