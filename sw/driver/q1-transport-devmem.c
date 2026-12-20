/*
 * q1-transport-devmem.c —— 面向 Linux FPGA 真机（FZ3B / ZynqMP）的 /dev/mem 物理传输实现。
 *
 * 设计要点（避开 ARM64 /dev/mem Device-nGnRnE SIGBUS 并保证 CPU 端满血性能）：
 * 1. 控制寄存器窗口（默认 0xA000_0000 / 64 KiB）以 O_RDWR | O_SYNC 映射，读写配 dsb sy。
 * 2. 预留连续 DMA 物理内存池（默认 FZ3B buffer@0 @ 0x4000_0000 / 1 GiB）同样以
 *    O_RDWR | O_SYNC 映射，确保绕过 CPU Cache、物理内容与 PL DMA 严格一致。
 * 3. 在 ARM64 Linux 4.14 上，no-map 预留区通过 /dev/mem 映射为 MT_DEVICE_nGnRnE：
 *    直接让上层在其上执行非对齐 memcpy 或 glibc memset (DC ZVA) 会触发 SIGBUS，
 *    且逐字节计算极慢。因此本传输层为每块 Q1_TransportMem 维护一份普通可缓存的
 *    cpu_buf 供上层软件栈高速读写；在 mem_sync(TO_DEVICE / FROM_DEVICE) 时，使用
 *    严格自然对齐的 64-bit/8-bit volatile IO 拷贝函数在 cpu_buf 与物理 /dev/mem 间
 *    同步数据，既彻底免疫 SIGBUS，又让 CPU 侧算子享受满血 L1/L2 Cache。
 *
 * 可选环境变量覆盖：
 *   Q1_DEVMEM_CSR_BASE   控制寄存器物理基址（默认 0xA0000000）
 *   Q1_DEVMEM_CSR_BYTES  控制寄存器窗口大小（默认 0x10000 = 64 KiB）
 *   Q1_DEVMEM_MEM_BASE   连续 DMA 物理内存池基址（默认 0x40000000）
 *   Q1_DEVMEM_MEM_BYTES  连续 DMA 物理内存池大小（默认 0x40000000 = 1 GiB，最大 1 GiB）
 */

#define _POSIX_C_SOURCE 200809L

#include "q1-transport.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define DEVMEM_DMA_ALIGN         8u
#define DEVMEM_CACHE_LINE        64u
#define DEVMEM_ADDR_BITS         32u

#define DEVMEM_DEFAULT_CSR_BASE  0xA0000000ULL
#define DEVMEM_DEFAULT_CSR_SIZE  0x00010000UL
#define DEVMEM_DEFAULT_MEM_BASE  0x40000000ULL
#define DEVMEM_DEFAULT_MEM_SIZE  0x40000000UL /* 1 GiB (FZ3B buffer@0) */
#define DEVMEM_MIN_MEM_SIZE      0x00400000UL /* 4 MiB */
#define DEVMEM_MAX_MEM_SIZE      0x40000000UL /* 1 GiB (FZ3B buffer@0) */

typedef struct FreeBlock {
    size_t offset;
    size_t size;
    struct FreeBlock* next;
} FreeBlock;

struct q1_transport_ctx {
    int fd;
    volatile uint8_t* csr_map;
    size_t csr_size;
    volatile uint8_t* mem_map;
    uint64_t mem_phys_base;
    size_t mem_size;
    FreeBlock* free_list;
    size_t alloc_count;
};

struct q1_transport_mem {
    struct q1_transport_ctx* owner;
    uint8_t* cpu_buf;
    size_t offset;
    size_t req_bytes;
    size_t alloc_bytes;
};

static inline void hw_mb(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("dsb sy" : : : "memory");
#elif defined(__arm__)
    __asm__ __volatile__("dsb" : : : "memory");
#else
    __sync_synchronize();
#endif
}

/*
 * 严格自然对齐的 Device-Memory 写入拷贝（禁止非对齐 64-bit 访存与 DC ZVA）。
 * src 为普通可缓存 RAM，允许通过 memcpy 读取 64-bit 字；dst 为 Device 映射。
 */
static void devmem_copy_to_io(volatile uint8_t* dst, const uint8_t* src, size_t n) {
    while (n > 0u && (((uintptr_t)dst & 7u) != 0u)) {
        *dst++ = *src++;
        n--;
    }
    while (n >= 8u) {
        uint64_t word = 0u;
        memcpy(&word, src, 8u);
        *(volatile uint64_t*)dst = word;
        dst += 8u;
        src += 8u;
        n   -= 8u;
    }
    while (n > 0u) {
        *dst++ = *src++;
        n--;
    }
}

/* 严格自然对齐的 Device-Memory 读出拷贝。 */
static void devmem_copy_from_io(uint8_t* dst, const volatile uint8_t* src, size_t n) {
    while (n > 0u && (((uintptr_t)src & 7u) != 0u)) {
        *dst++ = *src++;
        n--;
    }
    while (n >= 8u) {
        uint64_t word = *(const volatile uint64_t*)src;
        memcpy(dst, &word, 8u);
        dst += 8u;
        src += 8u;
        n   -= 8u;
    }
    while (n > 0u) {
        *dst++ = *src++;
        n--;
    }
}

static uint64_t parse_env_u64(const char* name, uint64_t def_val) {
    const char* s = getenv(name);
    if (!s || !*s)
        return def_val;
    errno = 0;
    char* end = NULL;
    unsigned long long v = strtoull(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0')
        return def_val;
    return (uint64_t)v;
}

static int pool_alloc(Q1_TransportCtx ctx, size_t aligned_bytes, size_t* out_offset) {
    FreeBlock** prev = &ctx->free_list;
    for (FreeBlock* cur = ctx->free_list; cur != NULL; prev = &cur->next, cur = cur->next) {
        if (cur->size >= aligned_bytes) {
            *out_offset = cur->offset;
            if (cur->size == aligned_bytes) {
                *prev = cur->next;
                free(cur);
            } else {
                cur->offset += aligned_bytes;
                cur->size   -= aligned_bytes;
            }
            return 1;
        }
    }
    return 0;
}

static void pool_free(Q1_TransportCtx ctx, size_t offset, size_t aligned_bytes) {
    FreeBlock* blk = malloc(sizeof *blk);
    if (!blk)
        return;
    blk->offset = offset;
    blk->size   = aligned_bytes;

    FreeBlock** prev = &ctx->free_list;
    FreeBlock* cur = ctx->free_list;
    while (cur && cur->offset < offset) {
        prev = &cur->next;
        cur  = cur->next;
    }
    blk->next = cur;
    *prev = blk;

    if (blk->next && blk->offset + blk->size == blk->next->offset) {
        FreeBlock* next = blk->next;
        blk->size += next->size;
        blk->next  = next->next;
        free(next);
    }
    if (prev != &ctx->free_list) {
        FreeBlock* left = ctx->free_list;
        while (left && left->next != blk)
            left = left->next;
        if (left && left->offset + left->size == blk->offset) {
            left->size += blk->size;
            left->next  = blk->next;
            free(blk);
        }
    }
}

static Q1_Status devmem_open(uint32_t device_index, Q1_TransportCtx* out_ctx) {
    if (!out_ctx)
        return Q1_EINVAL;
    *out_ctx = NULL;
    if (device_index != 0)
        return Q1_ENOTSUP;

    long page_sz_raw = sysconf(_SC_PAGESIZE);
    size_t page_sz = (page_sz_raw > 0) ? (size_t)page_sz_raw : 4096u;

    uint64_t csr_base  = parse_env_u64("Q1_DEVMEM_CSR_BASE", DEVMEM_DEFAULT_CSR_BASE);
    uint64_t csr_bytes = parse_env_u64("Q1_DEVMEM_CSR_BYTES", DEVMEM_DEFAULT_CSR_SIZE);
    uint64_t mem_base  = parse_env_u64("Q1_DEVMEM_MEM_BASE", DEVMEM_DEFAULT_MEM_BASE);
    uint64_t mem_bytes = parse_env_u64("Q1_DEVMEM_MEM_BYTES", DEVMEM_DEFAULT_MEM_SIZE);

    if ((csr_base % page_sz) != 0 || (mem_base % page_sz) != 0)
        return Q1_EINVAL;
    if (csr_bytes < page_sz || csr_bytes > 0x01000000ULL)
        csr_bytes = DEVMEM_DEFAULT_CSR_SIZE;
    if (mem_bytes < DEVMEM_MIN_MEM_SIZE || mem_bytes > DEVMEM_MAX_MEM_SIZE)
        mem_bytes = DEVMEM_DEFAULT_MEM_SIZE;
    csr_bytes = Q1_ALIGN_UP((size_t)csr_bytes, page_sz);
    mem_bytes = Q1_ALIGN_UP((size_t)mem_bytes, page_sz);

    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0)
        return Q1_EIO;

    void* csr_map = mmap(NULL, (size_t)csr_bytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED, fd, (off_t)csr_base);
    if (csr_map == MAP_FAILED) {
        close(fd);
        return Q1_EIO;
    }

    void* mem_map = mmap(NULL, (size_t)mem_bytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED, fd, (off_t)mem_base);
    if (mem_map == MAP_FAILED) {
        munmap(csr_map, (size_t)csr_bytes);
        close(fd);
        return Q1_EIO;
    }

    Q1_TransportCtx ctx = calloc(1, sizeof *ctx);
    FreeBlock* root = malloc(sizeof *root);
    if (!ctx || !root) {
        free(root);
        free(ctx);
        munmap(mem_map, (size_t)mem_bytes);
        munmap(csr_map, (size_t)csr_bytes);
        close(fd);
        return Q1_ENOMEM;
    }

    root->offset = 0u;
    root->size   = (size_t)mem_bytes;
    root->next   = NULL;

    ctx->fd            = fd;
    ctx->csr_map       = (volatile uint8_t*)csr_map;
    ctx->csr_size      = (size_t)csr_bytes;
    ctx->mem_map       = (volatile uint8_t*)mem_map;
    ctx->mem_phys_base = mem_base;
    ctx->mem_size      = (size_t)mem_bytes;
    ctx->free_list     = root;
    ctx->alloc_count   = 0u;

    *out_ctx = ctx;
    return Q1_OK;
}

static Q1_Status devmem_close(Q1_TransportCtx ctx) {
    if (!ctx)
        return Q1_EINVAL;
    if (ctx->alloc_count != 0u)
        return Q1_EBUSY;

    while (ctx->free_list) {
        FreeBlock* next = ctx->free_list->next;
        free(ctx->free_list);
        ctx->free_list = next;
    }

    if (ctx->mem_map)
        munmap((void*)ctx->mem_map, ctx->mem_size);
    if (ctx->csr_map)
        munmap((void*)ctx->csr_map, ctx->csr_size);
    if (ctx->fd >= 0)
        close(ctx->fd);

    free(ctx);
    return Q1_OK;
}

static int devmem_mmio_read32(Q1_TransportCtx ctx, uint32_t reg_offset, uint32_t* out_val) {
    if (!ctx || !out_val || (reg_offset & 3u) != 0u ||
        (size_t)reg_offset + 4u > ctx->csr_size) {
        return 0;
    }
    hw_mb();
    const volatile uint32_t* reg = (const volatile uint32_t*)(ctx->csr_map + reg_offset);
    *out_val = *reg;
    hw_mb();
    return 1;
}

static int devmem_mmio_write32(Q1_TransportCtx ctx, uint32_t reg_offset, uint32_t val) {
    if (!ctx || (reg_offset & 3u) != 0u ||
        (size_t)reg_offset + 4u > ctx->csr_size) {
        return 0;
    }
    hw_mb();
    volatile uint32_t* reg = (volatile uint32_t*)(ctx->csr_map + reg_offset);
    *reg = val;
    hw_mb();
    return 1;
}

static Q1_Status devmem_mem_alloc(Q1_TransportCtx ctx, size_t bytes, Q1_TransportMem* out_mem) {
    if (!out_mem)
        return Q1_EINVAL;
    *out_mem = NULL;
    if (!ctx || bytes == 0u || bytes > ctx->mem_size)
        return Q1_EINVAL;

    size_t aligned = Q1_ALIGN_UP(bytes, DEVMEM_CACHE_LINE);
    if (aligned < bytes || aligned > ctx->mem_size)
        return Q1_ENOMEM;

    size_t offset = 0u;
    if (!pool_alloc(ctx, aligned, &offset))
        return Q1_ENOMEM;

    void* cpu_buf = NULL;
    if (posix_memalign(&cpu_buf, DEVMEM_CACHE_LINE, aligned) != 0 || !cpu_buf) {
        pool_free(ctx, offset, aligned);
        return Q1_ENOMEM;
    }
    memset(cpu_buf, 0, aligned);

    Q1_TransportMem mem = calloc(1, sizeof *mem);
    if (!mem) {
        free(cpu_buf);
        pool_free(ctx, offset, aligned);
        return Q1_ENOMEM;
    }
    mem->owner       = ctx;
    mem->cpu_buf     = (uint8_t*)cpu_buf;
    mem->offset      = offset;
    mem->req_bytes   = bytes;
    mem->alloc_bytes = aligned;
    ctx->alloc_count++;
    *out_mem = mem;
    return Q1_OK;
}

static void devmem_mem_free(Q1_TransportCtx ctx, Q1_TransportMem mem) {
    (void)ctx;
    if (!mem)
        return;
    free(mem->cpu_buf);
    pool_free(mem->owner, mem->offset, mem->alloc_bytes);
    mem->owner->alloc_count--;
    free(mem);
}

static void* devmem_mem_ptr(Q1_TransportMem mem) {
    return mem ? (void*)mem->cpu_buf : NULL;
}

static const uint8_t* devmem_mem_dev_ptr(Q1_TransportMem mem) {
    return mem ? (const uint8_t*)mem->cpu_buf : NULL;
}

static q1_phy_addr_t devmem_mem_phy_addr(Q1_TransportMem mem) {
    return mem ? (q1_phy_addr_t)(mem->owner->mem_phys_base + mem->offset) : 0u;
}

static size_t devmem_mem_size(Q1_TransportMem mem) {
    return mem ? mem->req_bytes : 0u;
}

static Q1_Status devmem_mem_sync(Q1_TransportCtx ctx, Q1_TransportMem mem,
                                 size_t offset, size_t bytes, Q1_SyncDir dir) {
    (void)ctx;
    if (!mem || offset > mem->req_bytes || bytes > mem->req_bytes - offset)
        return Q1_EINVAL;
    if (bytes == 0u)
        return Q1_OK;

    volatile uint8_t* io_ptr = mem->owner->mem_map + mem->offset + offset;
    uint8_t* cpu_ptr         = mem->cpu_buf + offset;

    if (dir == Q1_SYNC_TO_DEVICE) {
        devmem_copy_to_io(io_ptr, cpu_ptr, bytes);
        hw_mb();
        return Q1_OK;
    }
    if (dir == Q1_SYNC_FROM_DEVICE) {
        hw_mb();
        devmem_copy_from_io(cpu_ptr, io_ptr, bytes);
        return Q1_OK;
    }
    return Q1_EINVAL;
}

static q1_phy_addr_t devmem_data_base(Q1_TransportCtx ctx) {
    return ctx ? (q1_phy_addr_t)ctx->mem_phys_base : 0u;
}

static const Q1_TransportOps g_devmem_transport_ops = {
    .name         = "linux-devmem",
    .dma_align    = DEVMEM_DMA_ALIGN,
    .addr_bits    = DEVMEM_ADDR_BITS,
    .open         = devmem_open,
    .close        = devmem_close,
    .data_base    = devmem_data_base,
    .mmio_read32  = devmem_mmio_read32,
    .mmio_write32 = devmem_mmio_write32,
    .mem_alloc    = devmem_mem_alloc,
    .mem_free     = devmem_mem_free,
    .mem_ptr      = devmem_mem_ptr,
    .mem_dev_ptr  = devmem_mem_dev_ptr,
    .mem_phy_addr = devmem_mem_phy_addr,
    .mem_size     = devmem_mem_size,
    .mem_sync     = devmem_mem_sync
};

const Q1_TransportOps* q1_transport_default(void) {
    return &g_devmem_transport_ops;
}
