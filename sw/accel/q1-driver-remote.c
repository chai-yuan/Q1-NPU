/*
 * q1-driver-remote.c —— 对接 hw/sim/remote_sim TCP 协同仿真的 q1-driver 实现。
 *
 * 相比旧版 remote-bnn-accelerator.c 的改进：
 * 1. 纯粹实现 q1-driver.h 的物理内存 + 指令流提交接口，与算子分块/Epilogue 完全解耦；
 * 2. 使用支持合并回收的空闲链表分配器取代只增不减的 bump 分配器，彻底消除重复分配泄漏；
 * 3. 在 Q1_DrvSubmit 中自动读取硬件 REG_CYCLE_CNT 统计精确的硬件执行周期。
 *
 * 环境变量（同时兼容 Q1_* 与旧版 BNN_*）：
 *   Q1_REMOTE_ADDR / BNN_REMOTE_ADDR           默认 127.0.0.1:12345
 *   Q1_REMOTE_MEM_BYTES / BNN_REMOTE_MEM_BYTES 默认 512 MiB（范围 8 MiB .. 3 GiB）
 *   Q1_REMOTE_CHECK_COHERENCY                  默认 1（启用 CPU/DMA 双份影子内存与 64B Cache Line 刷新模拟，设为 0 关闭）
 */

#define _POSIX_C_SOURCE 200809L

#include "q1-driver.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define REMOTE_INSN_BYTES    8u
#define REMOTE_DMA_ALIGN     8u
#define REMOTE_CACHE_LINE    64u
#define REMOTE_POISON_CPU    0xCCu
#define REMOTE_POISON_DEV    0xDDu
#define REMOTE_ADDR_BITS     32u
#define REMOTE_TILE_M        32u
#define REMOTE_TILE_N        128u
#define REMOTE_TILE_K        128u
#define REMOTE_ADDR_START    0x1000u
#define REMOTE_DEFAULT_MEM   (512ull << 20)
#define REMOTE_MIN_MEM       (8ull << 20)
#define REMOTE_MAX_MEM       (3ull << 30)

/* TCP RPC 协议常量（对应 hw/sim/remote_sim） */
#define REMOTE_MAGIC         0x424E4E53u
#define TYPE_READ            0x02u
#define TYPE_WRITE           0x03u
#define TYPE_QUIT            0x04u
#define TYPE_READ_BURST      0x05u
#define TYPE_MMIO_WRITE      0x10u
#define TYPE_MMIO_READ       0x11u
#define TYPE_READ_RSP        0x81u
#define TYPE_QUIT_ACK        0x83u
#define TYPE_READ_BURST_RSP  0x85u
#define TYPE_MMIO_WRITE_RSP  0x90u
#define TYPE_MMIO_READ_RSP   0x91u
#define HEADER_BYTES         16u
#define MAX_MSG_PAYLOAD      8u

/* AXI4-Lite 控制寄存器映射（对应 bnn_soc_ctrl.sv） */
#define REG_CTRL_STATUS      0x00u
#define REG_CYCLE_CNT        0x04u
#define REG_CMD_LO           0x08u
#define REG_CMD_HI           0x0Cu
#define REG_DATA_BASE_LO     0x10u
#define REG_DATA_BASE_HI     0x14u
#define REG_CORE_ID          0x20u

#define HW_MAGIC_ID          0x424E4E32u /* "BNN2" */
#define CTRL_LAUNCH          (1u << 0)
#define CTRL_DONE            (1u << 1)
#define CTRL_ERROR           (1u << 3)
#define CTRL_SOFT_RESET      (1u << 4)

typedef struct FreeBlock {
    size_t offset;
    size_t size;
    struct FreeBlock* next;
} FreeBlock;

struct q1_driver {
    int fd;
    uint32_t hw_id;
    uint8_t* cpu_memory;
    uint8_t* dev_memory;
    int check_coherency;
    size_t memory_size;
    FreeBlock* free_list;
    size_t alloc_count;
    uint16_t next_seq;
};

struct q1_drv_mem {
    Q1_Driver owner;
    size_t offset;
    size_t req_bytes;
    size_t alloc_bytes;
};

typedef struct {
    uint8_t type;
    uint8_t flags;
    uint16_t seq;
    uint32_t addr;
    uint32_t length;
    uint8_t payload[MAX_MSG_PAYLOAD];
} RpcMsg;

static void put_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void put_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static uint16_t get_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int send_exact(int fd, const uint8_t* data, size_t size) {
    size_t done = 0;
    while (done < size) {
        ssize_t n = send(fd, data + done, size - done, 0);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return 0;
        }
        done += (size_t)n;
    }
    return 1;
}

static int recv_exact(int fd, uint8_t* data, size_t size) {
    size_t done = 0;
    while (done < size) {
        ssize_t n = recv(fd, data + done, size - done, 0);
        if (n == 0)
            return 0;
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return 0;
        }
        done += (size_t)n;
    }
    return 1;
}

static int send_msg(int fd, uint8_t type, uint8_t flags, uint16_t seq,
                    uint32_t addr, const uint8_t* payload, uint32_t length) {
    uint8_t hdr[HEADER_BYTES];
    put_u32(hdr, REMOTE_MAGIC);
    hdr[4] = type;
    hdr[5] = flags;
    put_u16(hdr + 6, seq);
    put_u32(hdr + 8, addr);
    put_u32(hdr + 12, length);
    if (!send_exact(fd, hdr, sizeof hdr))
        return 0;
    return length == 0 || send_exact(fd, payload, length);
}

static int recv_msg(int fd, RpcMsg* msg) {
    uint8_t hdr[HEADER_BYTES];
    if (!recv_exact(fd, hdr, sizeof hdr))
        return 0;
    if (get_u32(hdr) != REMOTE_MAGIC)
        return 0;
    msg->type   = hdr[4];
    msg->flags  = hdr[5];
    msg->seq    = get_u16(hdr + 6);
    msg->addr   = get_u32(hdr + 8);
    msg->length = get_u32(hdr + 12);
    if (msg->length > MAX_MSG_PAYLOAD)
        return 0;
    return msg->length == 0 || recv_exact(fd, msg->payload, msg->length);
}

static int serve_axi_mem(Q1_Driver drv, const RpcMsg* msg) {
    if (msg->type == TYPE_READ) {
        if (msg->addr > drv->memory_size || drv->memory_size - msg->addr < 8u)
            return 0;
        return send_msg(drv->fd, TYPE_READ_RSP, 0, msg->seq, msg->addr,
                        drv->dev_memory + msg->addr, 8u);
    }
    if (msg->type == TYPE_WRITE) {
        if (msg->length != 8u || msg->addr > drv->memory_size ||
            drv->memory_size - msg->addr < 8u)
            return 0;
        for (int b = 0; b < 8; b++) {
            if (msg->flags & (1u << b))
                drv->dev_memory[msg->addr + (uint32_t)b] = msg->payload[b];
        }
        return 1;
    }
    if (msg->type == TYPE_READ_BURST) {
        if (msg->length != 4u)
            return 0;
        uint32_t bytes = get_u32(msg->payload);
        if (bytes == 0 || msg->addr > drv->memory_size ||
            drv->memory_size - msg->addr < bytes)
            return 0;
        return send_msg(drv->fd, TYPE_READ_BURST_RSP, 0, msg->seq, msg->addr,
                        drv->dev_memory + msg->addr, bytes);
    }
    return 0;
}

static int mmio_write32(Q1_Driver drv, uint16_t reg, uint32_t val) {
    uint8_t payload[4];
    uint16_t seq = ++drv->next_seq;
    put_u32(payload, val);
    if (!send_msg(drv->fd, TYPE_MMIO_WRITE, 0x0Fu, seq, reg, payload, 4u))
        return 0;
    for (;;) {
        RpcMsg msg;
        if (!recv_msg(drv->fd, &msg))
            return 0;
        if (msg.type == TYPE_MMIO_WRITE_RSP)
            return msg.seq == seq && msg.flags == 0;
        if (!serve_axi_mem(drv, &msg))
            return 0;
    }
}

static int mmio_read32(Q1_Driver drv, uint16_t reg, uint32_t* out_val) {
    uint16_t seq = ++drv->next_seq;
    if (!send_msg(drv->fd, TYPE_MMIO_READ, 0, seq, reg, NULL, 0u))
        return 0;
    for (;;) {
        RpcMsg msg;
        if (!recv_msg(drv->fd, &msg))
            return 0;
        if (msg.type == TYPE_MMIO_READ_RSP) {
            if (msg.seq != seq || msg.flags != 0 || msg.length != 4u)
                return 0;
            *out_val = get_u32(msg.payload);
            return 1;
        }
        if (!serve_axi_mem(drv, &msg))
            return 0;
    }
}

/* ---------------- 空闲链表物理内存分配器（16B 对齐 + 相邻块自动合并） ---------------- */

static int pool_alloc(Q1_Driver drv, size_t aligned_bytes, size_t* out_offset) {
    FreeBlock** prev = &drv->free_list;
    for (FreeBlock* cur = drv->free_list; cur != NULL; prev = &cur->next, cur = cur->next) {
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

static void pool_free(Q1_Driver drv, size_t offset, size_t aligned_bytes) {
    FreeBlock* blk = malloc(sizeof *blk);
    if (!blk)
        return;
    blk->offset = offset;
    blk->size   = aligned_bytes;

    FreeBlock** prev = &drv->free_list;
    FreeBlock* cur = drv->free_list;
    while (cur && cur->offset < offset) {
        prev = &cur->next;
        cur  = cur->next;
    }
    blk->next = cur;
    *prev = blk;

    /* 向后合并 */
    if (blk->next && blk->offset + blk->size == blk->next->offset) {
        FreeBlock* next = blk->next;
        blk->size += next->size;
        blk->next  = next->next;
        free(next);
    }
    /* 向前合并 */
    if (prev != &drv->free_list) {
        FreeBlock* left = drv->free_list;
        while (left && left->next != blk)
            left = left->next;
        if (left && left->offset + left->size == blk->offset) {
            left->size += blk->size;
            left->next  = blk->next;
            free(blk);
        }
    }
}

/* ---------------- 连接辅助 ---------------- */

static const char* get_env_either(const char* primary, const char* fallback) {
    const char* v = getenv(primary);
    if (v && *v)
        return v;
    v = getenv(fallback);
    return (v && *v) ? v : NULL;
}

static int parse_check_coherency(void) {
    const char* text = getenv("Q1_REMOTE_CHECK_COHERENCY");
    if (!text || !*text)
        return 1;
    return strcmp(text, "0") != 0;
}

static size_t parse_mem_bytes(void) {
    const char* text = get_env_either("Q1_REMOTE_MEM_BYTES", "BNN_REMOTE_MEM_BYTES");
    if (!text)
        return (size_t)REMOTE_DEFAULT_MEM;
    errno = 0;
    char* end = NULL;
    unsigned long long val = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' ||
        val < REMOTE_MIN_MEM || val > REMOTE_MAX_MEM || val > SIZE_MAX)
        return (size_t)REMOTE_DEFAULT_MEM;
    return (size_t)val;
}

static int connect_sim(const char* spec, int* out_fd) {
    char host[128];
    const char* colon = strrchr(spec, ':');
    uint16_t port = 12345u;
    if (colon) {
        size_t len = (size_t)(colon - spec);
        if (len == 0 || len >= sizeof host)
            return 0;
        memcpy(host, spec, len);
        host[len] = '\0';
        errno = 0;
        char* end = NULL;
        unsigned long p = strtoul(colon + 1, &end, 10);
        if (errno != 0 || end == colon + 1 || *end != '\0' || p == 0 || p > 65535u)
            return 0;
        port = (uint16_t)p;
    } else {
        if (strlen(spec) >= sizeof host)
            return 0;
        strcpy(host, spec);
    }

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1)
        return 0;

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return 0;

    struct timeval tv = { .tv_sec = 120, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    if (connect(fd, (struct sockaddr*)&addr, sizeof addr) != 0) {
        close(fd);
        return 0;
    }
    int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof nodelay);
    *out_fd = fd;
    return 1;
}

/* ---------------- q1-driver.h 接口实现 ---------------- */

Q1_Status Q1_DrvOpen(uint32_t device_index, Q1_Driver* out_drv) {
    if (!out_drv)
        return Q1_EINVAL;
    *out_drv = NULL;
    if (device_index != 0)
        return Q1_ENOTSUP;

    signal(SIGPIPE, SIG_IGN);
    const char* spec = get_env_either("Q1_REMOTE_ADDR", "BNN_REMOTE_ADDR");
    if (!spec)
        spec = "127.0.0.1:12345";

    int fd = -1;
    if (!connect_sim(spec, &fd))
        return Q1_EIO;

    Q1_Driver drv = calloc(1, sizeof *drv);
    if (!drv) {
        close(fd);
        return Q1_ENOMEM;
    }
    drv->fd              = fd;
    drv->memory_size     = parse_mem_bytes();
    drv->check_coherency = parse_check_coherency();
    drv->cpu_memory      = calloc(1, drv->memory_size);
    drv->dev_memory      = drv->check_coherency ? calloc(1, drv->memory_size) : drv->cpu_memory;
    drv->free_list       = malloc(sizeof *drv->free_list);
    if (!drv->cpu_memory || !drv->dev_memory || !drv->free_list) {
        close(fd);
        if (drv->check_coherency)
            free(drv->dev_memory);
        free(drv->cpu_memory);
        free(drv->free_list);
        free(drv);
        return Q1_ENOMEM;
    }
    drv->free_list->offset = REMOTE_ADDR_START;
    drv->free_list->size   = drv->memory_size - REMOTE_ADDR_START;
    drv->free_list->next   = NULL;

    uint32_t core_id = 0;
    if (!mmio_read32(drv, REG_CORE_ID, &core_id) ||
        core_id != HW_MAGIC_ID ||
        !mmio_write32(drv, REG_CTRL_STATUS, CTRL_SOFT_RESET) ||
        !mmio_write32(drv, REG_DATA_BASE_LO, 0u) ||
        !mmio_write32(drv, REG_DATA_BASE_HI, 0u)) {
        close(fd);
        if (drv->check_coherency)
            free(drv->dev_memory);
        free(drv->cpu_memory);
        free(drv->free_list);
        free(drv);
        return Q1_EIO;
    }
    drv->hw_id = core_id;
    *out_drv   = drv;
    return Q1_OK;
}

Q1_Status Q1_DrvClose(Q1_Driver drv) {
    if (!drv)
        return Q1_EINVAL;
    if (drv->alloc_count != 0)
        return Q1_EBUSY;

    Q1_Status status = Q1_OK;
    if (drv->fd >= 0) {
        if (!send_msg(drv->fd, TYPE_QUIT, 0, 0, 0, NULL, 0u)) {
            status = Q1_EIO;
        } else {
            for (;;) {
                RpcMsg msg;
                if (!recv_msg(drv->fd, &msg)) {
                    status = Q1_EIO;
                    break;
                }
                if (msg.type == TYPE_QUIT_ACK)
                    break;
                if (!serve_axi_mem(drv, &msg)) {
                    status = Q1_EIO;
                    break;
                }
            }
        }
        close(drv->fd);
    }

    while (drv->free_list) {
        FreeBlock* next = drv->free_list->next;
        free(drv->free_list);
        drv->free_list = next;
    }
    if (drv->check_coherency)
        free(drv->dev_memory);
    free(drv->cpu_memory);
    free(drv);
    return status;
}

Q1_Status Q1_DrvGetInfo(Q1_Driver drv, Q1_DrvInfo* out_info) {
    if (!drv || !out_info)
        return Q1_EINVAL;
    out_info->hw_id      = drv->hw_id;
    out_info->insn_bytes = REMOTE_INSN_BYTES;
    out_info->dma_align  = REMOTE_DMA_ALIGN;
    out_info->addr_bits  = REMOTE_ADDR_BITS;
    out_info->tile_m     = REMOTE_TILE_M;
    out_info->tile_n     = REMOTE_TILE_N;
    out_info->tile_k     = REMOTE_TILE_K;
    return Q1_OK;
}

Q1_Status Q1_DrvMemAlloc(Q1_Driver drv, size_t bytes, Q1_DrvMem* out_mem) {
    if (!out_mem)
        return Q1_EINVAL;
    *out_mem = NULL;
    if (!drv || bytes == 0 || bytes > UINT32_MAX - REMOTE_CACHE_LINE)
        return Q1_EINVAL;

    /* 按 64B Cache Line 粒度分配与对齐，彻底杜绝独立缓冲区之间的伪共享 */
    size_t aligned = Q1_ALIGN_UP(bytes, REMOTE_CACHE_LINE);
    size_t offset = 0;
    if (!pool_alloc(drv, aligned, &offset))
        return Q1_ENOMEM;

    Q1_DrvMem mem = calloc(1, sizeof *mem);
    if (!mem) {
        pool_free(drv, offset, aligned);
        return Q1_ENOMEM;
    }
    if (drv->check_coherency) {
        memset(drv->cpu_memory + offset, REMOTE_POISON_CPU, aligned);
        memset(drv->dev_memory + offset, REMOTE_POISON_DEV, aligned);
    }
    mem->owner       = drv;
    mem->offset      = offset;
    mem->req_bytes   = bytes;
    mem->alloc_bytes = aligned;
    drv->alloc_count++;
    *out_mem = mem;
    return Q1_OK;
}

void Q1_DrvMemFree(Q1_DrvMem mem) {
    if (!mem)
        return;
    pool_free(mem->owner, mem->offset, mem->alloc_bytes);
    mem->owner->alloc_count--;
    free(mem);
}

void* Q1_DrvMemPtr(Q1_DrvMem mem) {
    return mem ? (mem->owner->cpu_memory + mem->offset) : NULL;
}

q1_phy_addr_t Q1_DrvMemPhyAddr(Q1_DrvMem mem) {
    return mem ? (q1_phy_addr_t)mem->offset : 0u;
}

size_t Q1_DrvMemSize(Q1_DrvMem mem) {
    return mem ? mem->req_bytes : 0u;
}

Q1_Status Q1_DrvMemSync(Q1_DrvMem mem, size_t offset, size_t bytes, Q1_SyncDir dir) {
    if (!mem || offset > mem->req_bytes || bytes > mem->req_bytes - offset)
        return Q1_EINVAL;
    Q1_Driver drv = mem->owner;
    if (!drv->check_coherency || bytes == 0)
        return Q1_OK;

    size_t start = mem->offset + offset;
    size_t end   = start + bytes;
    if (dir == Q1_SYNC_TO_DEVICE) {
        /* 精确拷贝请求字节数，暴露上层同步长度不足的 Bug */
        memcpy(drv->dev_memory + start, drv->cpu_memory + start, bytes);
        return Q1_OK;
    }
    if (dir == Q1_SYNC_FROM_DEVICE) {
        /* 按 64B Cache Line 边界扩展拷贝，模拟真实 Invalidate 并捕获伪共享 */
        size_t line_start = start & ~(size_t)(REMOTE_CACHE_LINE - 1u);
        size_t line_end   = Q1_ALIGN_UP(end, REMOTE_CACHE_LINE);
        size_t block_end  = mem->offset + mem->alloc_bytes;
        if (line_end > block_end)
            line_end = block_end;
        memcpy(drv->cpu_memory + line_start, drv->dev_memory + line_start, line_end - line_start);
        return Q1_OK;
    }
    return Q1_EINVAL;
}

Q1_Status Q1_DrvSubmit(Q1_Driver drv,
                       Q1_DrvMem insn_mem,
                       size_t byte_offset,
                       uint32_t insn_count,
                       uint64_t* out_cycles) {
    if (out_cycles)
        *out_cycles = 0u;
    if (!drv || !insn_mem || insn_mem->owner != drv || insn_count == 0)
        return Q1_EINVAL;
    size_t count_sz = (size_t)insn_count;
    if ((byte_offset % REMOTE_INSN_BYTES) != 0 ||
        count_sz > SIZE_MAX / REMOTE_INSN_BYTES)
        return Q1_EINVAL;

    size_t total_bytes = (size_t)insn_count * REMOTE_INSN_BYTES;
    if (byte_offset > insn_mem->req_bytes || total_bytes > insn_mem->req_bytes - byte_offset)
        return Q1_EINVAL;

    if (out_cycles && !mmio_write32(drv, REG_CYCLE_CNT, 0u))
        return Q1_EIO;

    const uint8_t* p = drv->dev_memory + insn_mem->offset + byte_offset;
    for (uint32_t i = 0; i < insn_count; i++) {
        uint32_t lo = get_u32(p + (size_t)i * 8u);
        uint32_t hi = get_u32(p + (size_t)i * 8u + 4u);
        if (!mmio_write32(drv, REG_CMD_LO, lo) ||
            !mmio_write32(drv, REG_CMD_HI, hi) ||
            !mmio_write32(drv, REG_CTRL_STATUS, CTRL_LAUNCH))
            return Q1_EIO;

        for (;;) {
            uint32_t st = 0;
            if (!mmio_read32(drv, REG_CTRL_STATUS, &st))
                return Q1_EIO;
            if (st & CTRL_ERROR)
                return Q1_EIO;
            if (st & CTRL_DONE)
                break;
        }
    }

    if (out_cycles) {
        uint32_t cyc = 0;
        if (!mmio_read32(drv, REG_CYCLE_CNT, &cyc))
            return Q1_EIO;
        *out_cycles = cyc;
    }
    return Q1_OK;
}
