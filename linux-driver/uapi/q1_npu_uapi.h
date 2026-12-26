/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/*
 * q1_npu_uapi.h - Userspace/Kernel ABI for the Q1-NPU Linux driver (/dev/q1_npu)
 *
 * Shared by linux-driver/q1_npu_drv.c and userspace runtimes / tests.
 */

#ifndef _UAPI_Q1_NPU_H
#define _UAPI_Q1_NPU_H

#ifdef __KERNEL__
#include <linux/ioctl.h>
#include <linux/types.h>
#else
#include <linux/ioctl.h>
#include <stdint.h>
typedef uint8_t  __u8;
typedef uint16_t __u16;
typedef uint32_t __u32;
typedef uint64_t __u64;
#endif

#define Q1_NPU_ABI_VERSION      1u
#define Q1_NPU_DEV_PATH         "/dev/q1_npu"
#define Q1_NPU_IOC_MAGIC        'Q'

/* Common AXI4-Lite CSR offsets (shared across probe / v2 / v3 / v4) */
#define Q1_REG_CTRL_STATUS      0x00u
#define Q1_REG_CYCLE_CNT        0x04u
#define Q1_REG_CMD_LO           0x08u /* v3/v4: INSN_ADDR; probe: CFG_MODE */
#define Q1_REG_CMD_HI           0x0Cu /* v3/v4: INSN_COUNT; probe: CFG_BEATS */
#define Q1_REG_DATA_BASE_LO     0x10u
#define Q1_REG_DATA_BASE_HI     0x14u
#define Q1_REG_INSN_RET_CNT     0x18u /* probe: SCRATCH */
#define Q1_REG_ERR_CODE         0x1Cu
#define Q1_REG_CORE_ID          0x20u

/* Q1_REG_CTRL_STATUS bit definitions */
#define Q1_CTRL_LAUNCH          (1u << 0)
#define Q1_CTRL_DONE            (1u << 1) /* R/W1C */
#define Q1_CTRL_BUSY            (1u << 2) /* RO */
#define Q1_CTRL_ERROR           (1u << 3) /* R/W1C */
#define Q1_CTRL_SOFT_RESET      (1u << 4) /* WO */
#define Q1_CTRL_IRQ_EN          (1u << 8) /* RW */

/* mmap() offset for CSR MMIO window (64 KiB, Device-nGnRE) */
#define Q1_MMAP_CSR_OFFSET      0ULL

/* Memory allocation flags (q1_mem_alloc.flags) */
#define Q1_MEM_F_PREFER_HIGH    0u        /* Default: try device high CMA, then low CMA / buddy */
#define Q1_MEM_F_PREFER_LOW     (1u << 0) /* Try 32-bit low CMA / buddy first, then high */
#define Q1_MEM_F_HIGH_ONLY      (1u << 1) /* Require phys_addr >= 4 GiB (DDR_HIGH) */
#define Q1_MEM_F_LOW_ONLY       (1u << 2) /* Require phys_addr + size <= 4 GiB (DDR_LOW) */
#define Q1_MEM_F_WC             (1u << 3) /* Write-Combine (non-cacheable coherent) instead of WB */

/* Reported allocation source pool (q1_mem_alloc.pool) */
#define Q1_MEM_POOL_HIGH        1u /* Device-bound high pool / DDR_HIGH (>= 4 GiB) */
#define Q1_MEM_POOL_LOW         2u /* 32-bit low CMA / DDR_LOW (< 4 GiB) */

/* Cache sync direction (q1_mem_sync.dir) */
#define Q1_SYNC_TO_DEVICE       0u /* Clean CPU D-cache before NPU reads DDR */
#define Q1_SYNC_FROM_DEVICE     1u /* Invalidate CPU D-cache after NPU writes DDR */

/* Submit flags (q1_submit.flags) */
#define Q1_SUBMIT_F_POLL        (1u << 0) /* Poll CTRL_STATUS instead of sleeping on IRQ */

/* Q1_IOC_GET_INFO */
struct q1_npu_info {
	__u32 abi_version;
	__u32 core_id;        /* REG_CORE_ID (0x20), read lazily on ioctl */
	__u32 status_reg;     /* REG_CTRL_STATUS (0x00) */
	__u32 csr_size;       /* CSR MMIO aperture size in bytes (65536) */
	__u32 dma_addr_bits;  /* Supported DMA address width (40 on ZynqMP) */
	__u32 irq_num;        /* Linux virtual IRQ number (0 if none) */
	__u64 irq_count;      /* Total hardware IRQs handled since probe */
	__u32 active_chunks;  /* Currently allocated DMA buffers across all fds */
	__u32 reserved;
	__u64 active_bytes;   /* Currently allocated DMA bytes across all fds */
};

/* Q1_IOC_MEM_ALLOC */
struct q1_mem_alloc {
	__u64 size;           /* IN: requested bytes; OUT: page-aligned bytes */
	__u32 flags;          /* IN: Q1_MEM_F_* */
	__u32 handle;         /* OUT: non-zero buffer handle (per-fd) */
	__u64 phys_addr;      /* OUT: 40-bit DMA/physical address */
	__u64 mmap_offset;    /* OUT: offset to pass to mmap(fd, size, ..., mmap_offset) */
	__u32 pool;           /* OUT: Q1_MEM_POOL_HIGH or Q1_MEM_POOL_LOW */
	__u32 reserved;
};

/* Q1_IOC_MEM_FREE */
struct q1_mem_free {
	__u32 handle;         /* IN: buffer handle returned by Q1_IOC_MEM_ALLOC */
	__u32 reserved;
};

/* Q1_IOC_MEM_SYNC */
struct q1_mem_sync {
	__u32 handle;         /* IN: buffer handle */
	__u32 dir;            /* IN: Q1_SYNC_TO_DEVICE or Q1_SYNC_FROM_DEVICE */
	__u64 offset;         /* IN: byte offset within buffer */
	__u64 size;           /* IN: bytes to sync (0 = to end of buffer) */
};

/* Q1_IOC_SUBMIT */
struct q1_submit {
	__u64 data_base;      /* IN: written to REG_DATA_BASE_LO/HI */
	__u32 insn_addr;      /* IN: written to REG_CMD_LO */
	__u32 insn_count;     /* IN: written to REG_CMD_HI */
	__u32 timeout_ms;     /* IN: 0 -> default 5000 ms */
	__u32 flags;          /* IN: Q1_SUBMIT_F_* */
	__u32 status_reg;     /* OUT: latched CTRL_STATUS */
	__u32 err_code;       /* OUT: REG_ERR_CODE */
	__u32 cycles;         /* OUT: REG_CYCLE_CNT */
	__u32 insn_retired;   /* OUT: REG_INSN_RET_CNT */
};

/* Q1_IOC_RESET */
struct q1_reset {
	__u32 timeout_ms;     /* IN: 0 -> default 1000 ms */
	__u32 status_reg;     /* OUT: CTRL_STATUS after reset */
};

/* Q1_IOC_MMIO_READ / Q1_IOC_MMIO_WRITE */
struct q1_mmio {
	__u32 offset;         /* IN: 4-byte aligned register offset (< csr_size) */
	__u32 value;          /* IN (write) / OUT (read) */
};

/* Q1_IOC_WAIT_IRQ */
struct q1_wait_irq {
	__u32 timeout_ms;     /* IN: 0 -> default 5000 ms */
	__u32 status_reg;     /* OUT: latched CTRL_STATUS from ISR */
	__u32 err_code;       /* OUT: latched REG_ERR_CODE from ISR */
	__u32 reserved;
	__u64 irq_count;      /* OUT: total IRQ count after wakeup */
};

/* Q1_IOC_CLAIM / Q1_IOC_YIELD */
struct q1_claim {
	__u64 owner_token;    /* IN: caller-chosen non-zero owner token */
	__u32 switched;       /* OUT (CLAIM): 1 if hardware owner changed, 0 if same */
	__u32 reserved;
};

#define Q1_IOC_GET_INFO         _IOR(Q1_NPU_IOC_MAGIC,  0x01, struct q1_npu_info)
#define Q1_IOC_MEM_ALLOC        _IOWR(Q1_NPU_IOC_MAGIC, 0x02, struct q1_mem_alloc)
#define Q1_IOC_MEM_FREE         _IOW(Q1_NPU_IOC_MAGIC,  0x03, struct q1_mem_free)
#define Q1_IOC_MEM_SYNC         _IOW(Q1_NPU_IOC_MAGIC,  0x04, struct q1_mem_sync)
#define Q1_IOC_SUBMIT           _IOWR(Q1_NPU_IOC_MAGIC, 0x05, struct q1_submit)
#define Q1_IOC_RESET            _IOWR(Q1_NPU_IOC_MAGIC, 0x06, struct q1_reset)
#define Q1_IOC_MMIO_READ        _IOWR(Q1_NPU_IOC_MAGIC, 0x07, struct q1_mmio)
#define Q1_IOC_MMIO_WRITE       _IOW(Q1_NPU_IOC_MAGIC,  0x08, struct q1_mmio)
#define Q1_IOC_WAIT_IRQ         _IOWR(Q1_NPU_IOC_MAGIC, 0x09, struct q1_wait_irq)
#define Q1_IOC_CLAIM            _IOWR(Q1_NPU_IOC_MAGIC, 0x0A, struct q1_claim)
#define Q1_IOC_YIELD            _IOW(Q1_NPU_IOC_MAGIC,  0x0B, struct q1_claim)

#endif /* _UAPI_Q1_NPU_H */
