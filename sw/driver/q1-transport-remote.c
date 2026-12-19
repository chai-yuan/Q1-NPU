/*
 * q1-transport-remote.c —— 对接 hw/sim/remote_sim TCP 协同仿真的物理传输实现。
 *
 * 职责严格限定为物理通道与 DMA 内存模拟：
 * 1. TCP RPC 协议（MMIO 读写 + 响应仿真侧发起的 AXI 读写突发）；
 * 2. 支持相邻块自动合并的空闲链表物理内存分配器；
 * 3. CPU/DMA 双份影子内存与 64B Cache Line 一致性检查。
 *
 * 环境变量（兼容 Q1_* 与旧版 BNN_*）：
 *   Q1_REMOTE_ADDR / BNN_REMOTE_ADDR           默认 127.0.0.1:12345
 *   Q1_REMOTE_MEM_BYTES / BNN_REMOTE_MEM_BYTES 默认 512 MiB（范围 8 MiB .. 3 GiB）
 *   Q1_REMOTE_CHECK_COHERENCY                  默认 1（设为 0 关闭双份影子内存校验）
 */

#define _POSIX_C_SOURCE 200809L

#include "q1-transport.h"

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

#define REMOTE_DMA_ALIGN     8u
#define REMOTE_CACHE_LINE    64u
#define REMOTE_POISON_CPU    0xCCu
#define REMOTE_POISON_DEV    0xDDu
#define REMOTE_ADDR_BITS     32u
#define REMOTE_ADDR_START    0x1000u
#define REMOTE_DEFAULT_MEM   (512ull << 20)
#define REMOTE_MIN_MEM       (8ull << 20)
#define REMOTE_MAX_MEM       (3ull << 30)

/* TCP RPC 协议常量（对应 hw/sim/remote_sim/PROTOCOL.md） */
#define REMOTE_MAGIC         0x424E4E53u
#define TYPE_READ_A          0x02u
#define TYPE_WRITE_A         0x03u
#define TYPE_QUIT            0x04u
#define TYPE_MMIO_WRITE      0x10u
#define TYPE_MMIO_READ       0x11u
#define TYPE_READ_R          0x82u
#define TYPE_WRITE_R         0x83u
#define TYPE_QUIT_ACK        0x84u
#define TYPE_MMIO_WRITE_RSP  0x90u
#define TYPE_MMIO_READ_RSP   0x91u

#define AXI_RESP_OKAY        0x00u
#define AXI_RESP_SLVERR      0x02u
#define AXI_RESP_DECERR      0x03u
#define FLAG_HAS_ERR_BEAT    0x04u

#define HEADER_BYTES         16u
#define MAX_BURST_BYTES      4096u
#define MAX_MSG_PAYLOAD      (4u + MAX_BURST_BYTES + MAX_BURST_BYTES / 8u)

typedef struct FreeBlock {
    size_t offset;
    size_t size;
    struct FreeBlock* next;
} FreeBlock;

struct q1_transport_ctx {
    int fd;
    uint8_t* cpu_memory;
    uint8_t* dev_memory;
    int check_coherency;
    size_t memory_size;
    FreeBlock* free_list;
    size_t alloc_count;
    uint16_t next_seq;
};

struct q1_transport_mem {
    struct q1_transport_ctx* owner;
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

static void fill_err_pattern(uint8_t* dst, size_t n) {
    static const uint8_t kPat[4] = { 0xEFu, 0xBEu, 0xADu, 0xDEu };
    for (size_t i = 0; i < n; i++)
        dst[i] = kPat[i & 3u];
}

/*
 * 校验 DMA 突发区间 [addr, addr + bytes) 的合法性：
 *   - 越出物理映射范围 [REMOTE_ADDR_START, ctx->memory_size) -> DECERR (3)
 *   - 落入或跨入未分配/已释放的空闲区 (ctx->free_list)        -> SLVERR (2)
 * 若突发起始合法但后半段跨入非法区，自动计算首个出错拍 err_beat。
 */
static void check_dma_range(Q1_TransportCtx ctx, uint64_t addr, uint32_t bytes,
                            uint32_t beat_bytes, uint8_t* out_resp,
                            uint32_t* out_err_beat) {
    *out_resp = AXI_RESP_OKAY;
    *out_err_beat = 0u;

    if (addr < REMOTE_ADDR_START || addr >= ctx->memory_size) {
        *out_resp = AXI_RESP_DECERR;
        return;
    }

    uint64_t end = addr + (uint64_t)bytes;
    uint64_t bad_rel = (uint64_t)bytes;
    uint8_t resp = AXI_RESP_OKAY;

    for (const FreeBlock* blk = ctx->free_list; blk != NULL; blk = blk->next) {
        uint64_t b_start = (uint64_t)blk->offset;
        uint64_t b_end   = b_start + (uint64_t)blk->size;
        if (b_end <= addr)
            continue;
        if (b_start >= end)
            break;
        uint64_t overlap = (addr > b_start) ? addr : b_start;
        bad_rel = overlap - addr;
        resp = AXI_RESP_SLVERR;
        break;
    }

    if (resp == AXI_RESP_OKAY && bytes > ctx->memory_size - addr) {
        bad_rel = ctx->memory_size - addr;
        resp = AXI_RESP_DECERR;
    }

    if (resp != AXI_RESP_OKAY) {
        *out_resp = resp;
        *out_err_beat = (beat_bytes > 0u) ? (uint32_t)(bad_rel / beat_bytes) : 0u;
    }
}

static int serve_axi_mem(Q1_TransportCtx ctx, const RpcMsg* msg) {
    if (msg->type == TYPE_READ_A) {
        if (msg->length != 4u)
            return 0;
        uint32_t bytes = get_u32(msg->payload);
        uint32_t beat_bytes = msg->flags;
        if (bytes == 0u || bytes > MAX_BURST_BYTES ||
            beat_bytes == 0u || (bytes % beat_bytes) != 0u) {
            return 0;
        }

        uint8_t resp = AXI_RESP_OKAY;
        uint32_t err_beat = 0u;
        check_dma_range(ctx, (uint64_t)msg->addr, bytes, beat_bytes, &resp, &err_beat);
        if (resp == AXI_RESP_OKAY) {
            return send_msg(ctx->fd, TYPE_READ_R, AXI_RESP_OKAY, msg->seq, msg->addr,
                            ctx->dev_memory + msg->addr, bytes);
        }

        uint8_t out[MAX_BURST_BYTES + 1u];
        uint32_t good_bytes = err_beat * beat_bytes;
        if (good_bytes > 0u)
            memcpy(out, ctx->dev_memory + msg->addr, good_bytes);
        fill_err_pattern(out + good_bytes, bytes - good_bytes);

        uint8_t rsp_flags = resp;
        uint32_t rsp_len = bytes;
        if (err_beat > 0u) {
            rsp_flags |= FLAG_HAS_ERR_BEAT;
            out[bytes] = (uint8_t)err_beat;
            rsp_len = bytes + 1u;
        }
        return send_msg(ctx->fd, TYPE_READ_R, rsp_flags, msg->seq, msg->addr, out, rsp_len);
    }
    if (msg->type == TYPE_WRITE_A) {
        if (msg->length < 4u)
            return 0;
        uint32_t bytes = get_u32(msg->payload);
        uint32_t beat_bytes = msg->flags;
        uint32_t strb_bytes = bytes / 8u;
        if (bytes == 0u || bytes > MAX_BURST_BYTES || (bytes % 8u) != 0u ||
            msg->length != 4u + bytes + strb_bytes) {
            return 0;
        }

        uint8_t resp = AXI_RESP_OKAY;
        uint32_t err_beat = 0u;
        check_dma_range(ctx, (uint64_t)msg->addr, bytes, beat_bytes, &resp, &err_beat);
        if (resp == AXI_RESP_OKAY) {
            const uint8_t* data = msg->payload + 4u;
            const uint8_t* strb = msg->payload + 4u + bytes;
            for (uint32_t i = 0; i < bytes; i++) {
                if ((strb[i >> 3] >> (i & 7u)) & 1u)
                    ctx->dev_memory[msg->addr + i] = data[i];
            }
        }
        return send_msg(ctx->fd, TYPE_WRITE_R, resp, msg->seq, msg->addr, NULL, 0u);
    }
    return 0;
}

static int remote_mmio_write32(Q1_TransportCtx ctx, uint32_t reg, uint32_t val) {
    uint8_t payload[4];
    uint16_t seq = ++ctx->next_seq;
    put_u32(payload, val);
    if (!send_msg(ctx->fd, TYPE_MMIO_WRITE, 0x0Fu, seq, reg, payload, 4u))
        return 0;
    for (;;) {
        RpcMsg msg;
        if (!recv_msg(ctx->fd, &msg))
            return 0;
        if (msg.type == TYPE_MMIO_WRITE_RSP)
            return msg.seq == seq && msg.flags == 0;
        if (!serve_axi_mem(ctx, &msg))
            return 0;
    }
}

static int remote_mmio_read32(Q1_TransportCtx ctx, uint32_t reg, uint32_t* out_val) {
    uint16_t seq = ++ctx->next_seq;
    if (!send_msg(ctx->fd, TYPE_MMIO_READ, 0, seq, reg, NULL, 0u))
        return 0;
    for (;;) {
        RpcMsg msg;
        if (!recv_msg(ctx->fd, &msg))
            return 0;
        if (msg.type == TYPE_MMIO_READ_RSP) {
            if (msg.seq != seq || msg.flags != 0 || msg.length != 4u)
                return 0;
            *out_val = get_u32(msg.payload);
            return 1;
        }
        if (!serve_axi_mem(ctx, &msg))
            return 0;
    }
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

static Q1_Status remote_open(uint32_t device_index, Q1_TransportCtx* out_ctx) {
    if (!out_ctx)
        return Q1_EINVAL;
    *out_ctx = NULL;
    if (device_index != 0)
        return Q1_ENOTSUP;

    signal(SIGPIPE, SIG_IGN);
    const char* spec = get_env_either("Q1_REMOTE_ADDR", "BNN_REMOTE_ADDR");
    if (!spec)
        spec = "127.0.0.1:12345";

    int fd = -1;
    if (!connect_sim(spec, &fd))
        return Q1_EIO;

    Q1_TransportCtx ctx = calloc(1, sizeof *ctx);
    if (!ctx) {
        close(fd);
        return Q1_ENOMEM;
    }
    ctx->fd              = fd;
    ctx->memory_size     = parse_mem_bytes();
    ctx->check_coherency = parse_check_coherency();
    ctx->cpu_memory      = calloc(1, ctx->memory_size);
    ctx->dev_memory      = ctx->check_coherency ? calloc(1, ctx->memory_size) : ctx->cpu_memory;
    ctx->free_list       = malloc(sizeof *ctx->free_list);
    if (!ctx->cpu_memory || !ctx->dev_memory || !ctx->free_list) {
        close(fd);
        if (ctx->check_coherency)
            free(ctx->dev_memory);
        free(ctx->cpu_memory);
        free(ctx->free_list);
        free(ctx);
        return Q1_ENOMEM;
    }
    ctx->free_list->offset = REMOTE_ADDR_START;
    ctx->free_list->size   = ctx->memory_size - REMOTE_ADDR_START;
    ctx->free_list->next   = NULL;

    *out_ctx = ctx;
    return Q1_OK;
}

static Q1_Status remote_close(Q1_TransportCtx ctx) {
    if (!ctx)
        return Q1_EINVAL;
    if (ctx->alloc_count != 0)
        return Q1_EBUSY;

    Q1_Status status = Q1_OK;
    if (ctx->fd >= 0) {
        if (!send_msg(ctx->fd, TYPE_QUIT, 0, 0, 0, NULL, 0u)) {
            status = Q1_EIO;
        } else {
            for (;;) {
                RpcMsg msg;
                if (!recv_msg(ctx->fd, &msg)) {
                    status = Q1_EIO;
                    break;
                }
                if (msg.type == TYPE_QUIT_ACK)
                    break;
                if (!serve_axi_mem(ctx, &msg)) {
                    status = Q1_EIO;
                    break;
                }
            }
        }
        close(ctx->fd);
    }

    while (ctx->free_list) {
        FreeBlock* next = ctx->free_list->next;
        free(ctx->free_list);
        ctx->free_list = next;
    }
    if (ctx->check_coherency)
        free(ctx->dev_memory);
    free(ctx->cpu_memory);
    free(ctx);
    return status;
}

static Q1_Status remote_mem_alloc(Q1_TransportCtx ctx, size_t bytes, Q1_TransportMem* out_mem) {
    if (!out_mem)
        return Q1_EINVAL;
    *out_mem = NULL;
    if (!ctx || bytes == 0 || bytes > UINT32_MAX - REMOTE_CACHE_LINE)
        return Q1_EINVAL;

    size_t aligned = Q1_ALIGN_UP(bytes, REMOTE_CACHE_LINE);
    size_t offset = 0;
    if (!pool_alloc(ctx, aligned, &offset))
        return Q1_ENOMEM;

    Q1_TransportMem mem = calloc(1, sizeof *mem);
    if (!mem) {
        pool_free(ctx, offset, aligned);
        return Q1_ENOMEM;
    }
    if (ctx->check_coherency) {
        memset(ctx->cpu_memory + offset, REMOTE_POISON_CPU, aligned);
        memset(ctx->dev_memory + offset, REMOTE_POISON_DEV, aligned);
    }
    mem->owner       = ctx;
    mem->offset      = offset;
    mem->req_bytes   = bytes;
    mem->alloc_bytes = aligned;
    ctx->alloc_count++;
    *out_mem = mem;
    return Q1_OK;
}

static void remote_mem_free(Q1_TransportCtx ctx, Q1_TransportMem mem) {
    (void)ctx;
    if (!mem)
        return;
    pool_free(mem->owner, mem->offset, mem->alloc_bytes);
    mem->owner->alloc_count--;
    free(mem);
}

static void* remote_mem_ptr(Q1_TransportMem mem) {
    return mem ? (mem->owner->cpu_memory + mem->offset) : NULL;
}

static const uint8_t* remote_mem_dev_ptr(Q1_TransportMem mem) {
    return mem ? (mem->owner->dev_memory + mem->offset) : NULL;
}

static q1_phy_addr_t remote_mem_phy_addr(Q1_TransportMem mem) {
    return mem ? (q1_phy_addr_t)mem->offset : 0u;
}

static size_t remote_mem_size(Q1_TransportMem mem) {
    return mem ? mem->req_bytes : 0u;
}

static Q1_Status remote_mem_sync(Q1_TransportCtx ctx, Q1_TransportMem mem,
                                 size_t offset, size_t bytes, Q1_SyncDir dir) {
    (void)ctx;
    if (!mem || offset > mem->req_bytes || bytes > mem->req_bytes - offset)
        return Q1_EINVAL;
    Q1_TransportCtx owner = mem->owner;
    if (!owner->check_coherency || bytes == 0)
        return Q1_OK;

    size_t start = mem->offset + offset;
    size_t end   = start + bytes;
    if (dir == Q1_SYNC_TO_DEVICE) {
        memcpy(owner->dev_memory + start, owner->cpu_memory + start, bytes);
        return Q1_OK;
    }
    if (dir == Q1_SYNC_FROM_DEVICE) {
        size_t line_start = start & ~(size_t)(REMOTE_CACHE_LINE - 1u);
        size_t line_end   = Q1_ALIGN_UP(end, REMOTE_CACHE_LINE);
        size_t block_end  = mem->offset + mem->alloc_bytes;
        if (line_end > block_end)
            line_end = block_end;
        memcpy(owner->cpu_memory + line_start, owner->dev_memory + line_start, line_end - line_start);
        return Q1_OK;
    }
    return Q1_EINVAL;
}

static q1_phy_addr_t remote_data_base(Q1_TransportCtx ctx) {
    (void)ctx;
    return 0u;
}

static const Q1_TransportOps g_remote_transport_ops = {
    .name         = "remote-tcp",
    .dma_align    = REMOTE_DMA_ALIGN,
    .addr_bits    = REMOTE_ADDR_BITS,
    .open         = remote_open,
    .close        = remote_close,
    .data_base    = remote_data_base,
    .mmio_read32  = remote_mmio_read32,
    .mmio_write32 = remote_mmio_write32,
    .mem_alloc    = remote_mem_alloc,
    .mem_free     = remote_mem_free,
    .mem_ptr      = remote_mem_ptr,
    .mem_dev_ptr  = remote_mem_dev_ptr,
    .mem_phy_addr = remote_mem_phy_addr,
    .mem_size     = remote_mem_size,
    .mem_sync     = remote_mem_sync
};

const Q1_TransportOps* q1_transport_default(void) {
    return &g_remote_transport_ops;
}
