/*
 * q1-driver-core.c —— 传输无关的 Q1-NPU 硬件驱动控制核心。
 *
 * 职责：
 * 1. 通过 q1-transport.h 访问底层物理通道与 DMA 内存；
 * 2. 在 Q1_DrvOpen 时读取 REG_CORE_ID (0x20)，自动识别 hw/v2 ("BNN2") 或 hw/v3 ("Q1V3")；
 * 3. 在 Q1_DrvSubmit 中按设备代际执行对应的硬件提交流程（v2 逐条 MMIO 发射 / v3 DMA Fetch）；
 * 4. 通过 Q1_DrvGetOps() 导出函数表供模型推理包 (.so) 依赖倒置使用。
 */

#define _POSIX_C_SOURCE 200809L

#include "q1-transport.h"

#include <stdlib.h>
#include <time.h>

/* 通用 AXI4-Lite 控制寄存器偏移（v2 / v3 / v4 兼容基线） */
#define REG_CTRL_STATUS   0x00u
#define REG_CYCLE_CNT     0x04u
#define REG_CMD_LO        0x08u /* v2: 64-bit 指令低 32 位；v3/v4: INSN_ADDR */
#define REG_CMD_HI        0x0Cu /* v2: 64-bit 指令高 32 位；v3/v4: INSN_COUNT */
#define REG_DATA_BASE_LO  0x10u
#define REG_DATA_BASE_HI  0x14u
#define REG_INSN_RET_CNT  0x18u /* v2: CMD_DONE_CNT；v3/v4: INSN_RET_CNT */
#define REG_ERR_CODE      0x1Cu /* v3/v4: 详细硬件错误码位掩码 */
#define REG_CORE_ID       0x20u
#define REG_V3_COMP_ACT   0x24u /* v3: PERF_COMP_ACTIVE */
#define REG_V3_LOAD_BUSY  0x28u /* v3: PERF_LOAD_BUSY */
#define REG_V3_COMP_STALL 0x2Cu /* v3: PERF_COMP_STALL */
#define REG_V4_LOAD_ACT   0x24u
#define REG_V4_COMP_ACT   0x28u
#define REG_V4_VPU_ACT    0x2Cu
#define REG_V4_STORE_ACT  0x30u
#define REG_V4_LOAD_WSEM  0x34u
#define REG_V4_COMP_WSEM  0x38u
#define REG_V4_VPU_WSEM   0x3Cu
#define REG_V4_STORE_WSEM 0x40u
#define REG_V4_LOAD_WDMA  0x44u
#define REG_V4_STORE_WDMA 0x48u
#define REG_V4_FETCH_WDMA 0x4Cu

#define CTRL_LAUNCH       (1u << 0)
#define CTRL_DONE         (1u << 1)
#define CTRL_BUSY         (1u << 2)
#define CTRL_ERROR        (1u << 3)
#define CTRL_SOFT_RESET   (1u << 4)

/* 防止超长推理下硬件 32-bit 计数器饱和的兜底刷回间隔（提交次数） */
#define DRV_PERF_FLUSH_INTERVAL 1024u

typedef struct {
    uint32_t       reg_offset;
    const char*    name;
    Q1_CounterUnit unit;
} DrvCounterDesc;

static const DrvCounterDesc g_v2_counters[] = {
    { REG_CYCLE_CNT,    "cycles",       Q1_COUNTER_CYCLES },
    { REG_INSN_RET_CNT, "insn_retired", Q1_COUNTER_COUNT  }
};

static const DrvCounterDesc g_v3_counters[] = {
    { REG_CYCLE_CNT,     "cycles",       Q1_COUNTER_CYCLES },
    { REG_INSN_RET_CNT,  "insn_retired", Q1_COUNTER_COUNT  },
    { REG_V3_COMP_ACT,   "comp_active",  Q1_COUNTER_CYCLES },
    { REG_V3_LOAD_BUSY,  "load_busy",    Q1_COUNTER_CYCLES },
    { REG_V3_COMP_STALL, "comp_stall",   Q1_COUNTER_CYCLES }
};

static const DrvCounterDesc g_v4_counters[] = {
    { REG_CYCLE_CNT,     "cycles",         Q1_COUNTER_CYCLES },
    { REG_INSN_RET_CNT,  "insn_retired",   Q1_COUNTER_COUNT  },
    { REG_V4_LOAD_ACT,   "load_active",    Q1_COUNTER_CYCLES },
    { REG_V4_COMP_ACT,   "comp_active",    Q1_COUNTER_CYCLES },
    { REG_V4_VPU_ACT,    "vpu_active",     Q1_COUNTER_CYCLES },
    { REG_V4_STORE_ACT,  "store_active",   Q1_COUNTER_CYCLES },
    { REG_V4_LOAD_WSEM,  "load_wait_sem",  Q1_COUNTER_CYCLES },
    { REG_V4_COMP_WSEM,  "comp_wait_sem",  Q1_COUNTER_CYCLES },
    { REG_V4_VPU_WSEM,   "vpu_wait_sem",   Q1_COUNTER_CYCLES },
    { REG_V4_STORE_WSEM, "store_wait_sem", Q1_COUNTER_CYCLES },
    { REG_V4_LOAD_WDMA,  "load_wait_dma",  Q1_COUNTER_CYCLES },
    { REG_V4_STORE_WDMA, "store_wait_dma", Q1_COUNTER_CYCLES },
    { REG_V4_FETCH_WDMA, "fetch_wait_dma", Q1_COUNTER_CYCLES }
};

struct q1_driver {
    const Q1_TransportOps* tx;
    Q1_TransportCtx tx_ctx;
    Q1_DrvInfo info;
    q1_phy_addr_t data_base;
    size_t alloc_count;

    const DrvCounterDesc* counter_descs;
    size_t counter_count;
    uint64_t* perf_accum;
    uint64_t submit_ns;
    uint32_t submits_since_flush;
    uint32_t last_hw_error;
};

static uint64_t drv_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0u;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

struct q1_drv_mem {
    Q1_Driver owner;
    Q1_TransportMem tx_mem;
};

static uint32_t load_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static Q1_Status drv_perf_clear_hw(Q1_Driver drv) {
    for (size_t i = 0; i < drv->counter_count; i++) {
        if (!drv->tx->mmio_write32(drv->tx_ctx, drv->counter_descs[i].reg_offset, 0u))
            return Q1_EIO;
    }
    return Q1_OK;
}

static Q1_Status drv_perf_flush(Q1_Driver drv) {
    for (size_t i = 0; i < drv->counter_count; i++) {
        uint32_t val = 0u;
        uint32_t reg = drv->counter_descs[i].reg_offset;
        if (!drv->tx->mmio_read32(drv->tx_ctx, reg, &val))
            return Q1_EIO;
        if (val != 0u) {
            drv->perf_accum[i] += (uint64_t)val;
            if (!drv->tx->mmio_write32(drv->tx_ctx, reg, 0u))
                return Q1_EIO;
        }
    }
    drv->submits_since_flush = 0u;
    return Q1_OK;
}

Q1_Status Q1_DrvOpen(uint32_t device_index, Q1_Driver* out_drv) {
    if (!out_drv)
        return Q1_EINVAL;
    *out_drv = NULL;

    const Q1_TransportOps* tx = q1_transport_default();
    if (!tx)
        return Q1_ENOTSUP;

    Q1_TransportCtx tx_ctx = NULL;
    Q1_Status st = tx->open(device_index, &tx_ctx);
    if (st != Q1_OK)
        return st;

    uint32_t core_id = 0;
    if (!tx->mmio_read32(tx_ctx, REG_CORE_ID, &core_id)) {
        tx->close(tx_ctx);
        return Q1_EIO;
    }

    Q1_DrvInfo info;
    info.hw_id     = core_id;
    info.dma_align = tx->dma_align;
    info.addr_bits = tx->addr_bits;

    const DrvCounterDesc* counter_descs = NULL;
    size_t counter_count = 0u;

    if (core_id == Q1_HW_ID_V2) {
        info.insn_bytes = 8u;
        info.tile_m     = 32u;
        info.tile_n     = 128u;
        info.tile_k     = 128u;
        counter_descs   = g_v2_counters;
        counter_count   = sizeof(g_v2_counters) / sizeof(g_v2_counters[0]);
    } else if (core_id == Q1_HW_ID_V3) {
        info.insn_bytes = 16u;
        info.tile_m     = 32u;
        info.tile_n     = 128u;
        info.tile_k     = 128u;
        counter_descs   = g_v3_counters;
        counter_count   = sizeof(g_v3_counters) / sizeof(g_v3_counters[0]);
    } else if (core_id == Q1_HW_ID_V4) {
        info.insn_bytes = 16u;
        if (info.dma_align < 16u)
            info.dma_align = 16u;
        info.tile_m     = 32u;
        info.tile_n     = 128u;
        info.tile_k     = 128u;
        counter_descs   = g_v4_counters;
        counter_count   = sizeof(g_v4_counters) / sizeof(g_v4_counters[0]);
    } else {
        tx->close(tx_ctx);
        return Q1_ENOTSUP;
    }

    if (!tx->mmio_write32(tx_ctx, REG_CTRL_STATUS, CTRL_SOFT_RESET)) {
        tx->close(tx_ctx);
        return Q1_EIO;
    }
    if (core_id == Q1_HW_ID_V3 || core_id == Q1_HW_ID_V4) {
        for (;;) {
            uint32_t st = 0u;
            if (!tx->mmio_read32(tx_ctx, REG_CTRL_STATUS, &st)) {
                tx->close(tx_ctx);
                return Q1_EIO;
            }
            if (!(st & CTRL_BUSY))
                break;
        }
    }
    q1_phy_addr_t data_base = tx->data_base ? tx->data_base(tx_ctx) : 0u;
    if ((data_base & (q1_phy_addr_t)(info.dma_align - 1u)) != 0u) {
        tx->close(tx_ctx);
        return Q1_EINVAL;
    }
    if (!tx->mmio_write32(tx_ctx, REG_DATA_BASE_LO, (uint32_t)(data_base & 0xFFFFFFFFu)) ||
        !tx->mmio_write32(tx_ctx, REG_DATA_BASE_HI, (uint32_t)(data_base >> 32))) {
        tx->close(tx_ctx);
        return Q1_EIO;
    }

    Q1_Driver drv = calloc(1, sizeof *drv);
    uint64_t* perf_accum = counter_count ? calloc(counter_count, sizeof(uint64_t)) : NULL;
    if (!drv || (counter_count && !perf_accum)) {
        free(perf_accum);
        free(drv);
        tx->close(tx_ctx);
        return Q1_ENOMEM;
    }
    drv->tx            = tx;
    drv->tx_ctx        = tx_ctx;
    drv->info          = info;
    drv->data_base     = data_base;
    drv->counter_descs = counter_descs;
    drv->counter_count = counter_count;
    drv->perf_accum    = perf_accum;

    if (drv_perf_clear_hw(drv) != Q1_OK) {
        free(perf_accum);
        free(drv);
        tx->close(tx_ctx);
        return Q1_EIO;
    }

    *out_drv = drv;
    return Q1_OK;
}

Q1_Status Q1_DrvClose(Q1_Driver drv) {
    if (!drv)
        return Q1_EINVAL;
    if (drv->alloc_count != 0)
        return Q1_EBUSY;

    Q1_Status st = drv->tx->close(drv->tx_ctx);
    free(drv->perf_accum);
    free(drv);
    return st;
}

Q1_Status Q1_DrvGetInfo(Q1_Driver drv, Q1_DrvInfo* out_info) {
    if (!drv || !out_info)
        return Q1_EINVAL;
    *out_info = drv->info;
    return Q1_OK;
}

Q1_Status Q1_DrvMemAlloc(Q1_Driver drv, size_t bytes, Q1_DrvMem* out_mem) {
    if (!out_mem)
        return Q1_EINVAL;
    *out_mem = NULL;
    if (!drv || bytes == 0)
        return Q1_EINVAL;

    Q1_TransportMem tx_mem = NULL;
    Q1_Status st = drv->tx->mem_alloc(drv->tx_ctx, bytes, &tx_mem);
    if (st != Q1_OK)
        return st;

    Q1_DrvMem mem = calloc(1, sizeof *mem);
    if (!mem) {
        drv->tx->mem_free(drv->tx_ctx, tx_mem);
        return Q1_ENOMEM;
    }
    mem->owner  = drv;
    mem->tx_mem = tx_mem;
    drv->alloc_count++;
    *out_mem = mem;
    return Q1_OK;
}

void Q1_DrvMemFree(Q1_DrvMem mem) {
    if (!mem)
        return;
    Q1_Driver drv = mem->owner;
    drv->tx->mem_free(drv->tx_ctx, mem->tx_mem);
    drv->alloc_count--;
    free(mem);
}

void* Q1_DrvMemPtr(Q1_DrvMem mem) {
    return mem ? mem->owner->tx->mem_ptr(mem->tx_mem) : NULL;
}

q1_phy_addr_t Q1_DrvMemPhyAddr(Q1_DrvMem mem) {
    if (!mem)
        return 0u;
    q1_phy_addr_t raw = mem->owner->tx->mem_phy_addr(mem->tx_mem);
    return raw >= mem->owner->data_base ? (raw - mem->owner->data_base) : raw;
}

size_t Q1_DrvMemSize(Q1_DrvMem mem) {
    return mem ? mem->owner->tx->mem_size(mem->tx_mem) : 0u;
}

Q1_Status Q1_DrvMemSync(Q1_DrvMem mem, size_t offset, size_t bytes, Q1_SyncDir dir) {
    if (!mem)
        return Q1_EINVAL;
    return mem->owner->tx->mem_sync(mem->owner->tx_ctx, mem->tx_mem, offset, bytes, dir);
}

static Q1_Status submit_v2(Q1_Driver drv, Q1_DrvMem insn_mem,
                           size_t byte_offset, uint32_t insn_count) {
    const uint8_t* dev_base = drv->tx->mem_dev_ptr(insn_mem->tx_mem);
    if (!dev_base)
        return Q1_EIO;
    const uint8_t* p = dev_base + byte_offset;

    for (uint32_t i = 0; i < insn_count; i++) {
        uint32_t lo = load_u32_le(p + (size_t)i * 8u);
        uint32_t hi = load_u32_le(p + (size_t)i * 8u + 4u);
        if (!drv->tx->mmio_write32(drv->tx_ctx, REG_CMD_LO, lo) ||
            !drv->tx->mmio_write32(drv->tx_ctx, REG_CMD_HI, hi) ||
            !drv->tx->mmio_write32(drv->tx_ctx, REG_CTRL_STATUS, CTRL_LAUNCH))
            return Q1_EIO;

        for (;;) {
            uint32_t st = 0;
            if (!drv->tx->mmio_read32(drv->tx_ctx, REG_CTRL_STATUS, &st))
                return Q1_EIO;
            if (st & CTRL_ERROR)
                return Q1_EIO;
            if (st & CTRL_DONE)
                break;
        }
    }
    return Q1_OK;
}

static Q1_Status submit_dma_fetch(Q1_Driver drv, Q1_DrvMem insn_mem,
                                  size_t byte_offset, uint32_t insn_count) {
    q1_phy_addr_t insn_addr = Q1_DrvMemPhyAddr(insn_mem) + byte_offset;
    if ((insn_addr & 15u) != 0 || insn_addr > UINT32_MAX)
        return Q1_EINVAL;

    if (!drv->tx->mmio_write32(drv->tx_ctx, REG_CMD_LO, (uint32_t)insn_addr) ||
        !drv->tx->mmio_write32(drv->tx_ctx, REG_CMD_HI, insn_count) ||
        !drv->tx->mmio_write32(drv->tx_ctx, REG_CTRL_STATUS, CTRL_LAUNCH))
        return Q1_EIO;

    for (;;) {
        uint32_t st = 0;
        if (!drv->tx->mmio_read32(drv->tx_ctx, REG_CTRL_STATUS, &st))
            return Q1_EIO;
        if (st & CTRL_ERROR) {
            while (st & CTRL_BUSY) {
                if (!drv->tx->mmio_read32(drv->tx_ctx, REG_CTRL_STATUS, &st))
                    return Q1_EIO;
            }
            uint32_t err = 0u;
            if (drv->tx->mmio_read32(drv->tx_ctx, REG_ERR_CODE, &err))
                drv->last_hw_error = err;
            (void)drv->tx->mmio_write32(drv->tx_ctx, REG_CTRL_STATUS, CTRL_ERROR | CTRL_DONE);
            return Q1_EIO;
        }
        if (st & CTRL_DONE) {
            (void)drv->tx->mmio_write32(drv->tx_ctx, REG_CTRL_STATUS, CTRL_DONE);
            break;
        }
    }
    return Q1_OK;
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

    size_t insn_bytes = drv->info.insn_bytes;
    size_t mem_bytes  = drv->tx->mem_size(insn_mem->tx_mem);
    if ((byte_offset % insn_bytes) != 0 ||
        (size_t)insn_count > SIZE_MAX / insn_bytes)
        return Q1_EINVAL;

    size_t total_bytes = (size_t)insn_count * insn_bytes;
    if (byte_offset > mem_bytes || total_bytes > mem_bytes - byte_offset)
        return Q1_EINVAL;

    uint64_t cycles_before = 0u;
    if (out_cycles) {
        Q1_Status fl = drv_perf_flush(drv);
        if (fl != Q1_OK)
            return fl;
        if (drv->counter_count > 0u)
            cycles_before = drv->perf_accum[0];
    }

    drv->last_hw_error = 0u;
    uint64_t t0 = drv_now_ns();
    Q1_Status st;
    if (drv->info.hw_id == Q1_HW_ID_V2)
        st = submit_v2(drv, insn_mem, byte_offset, insn_count);
    else if (drv->info.hw_id == Q1_HW_ID_V3 || drv->info.hw_id == Q1_HW_ID_V4)
        st = submit_dma_fetch(drv, insn_mem, byte_offset, insn_count);
    else
        return Q1_ENOTSUP;

    if (st != Q1_OK)
        return st;
    drv->submit_ns += drv_now_ns() - t0;

    if (out_cycles) {
        Q1_Status fl = drv_perf_flush(drv);
        if (fl != Q1_OK)
            return fl;
        if (drv->counter_count > 0u)
            *out_cycles = drv->perf_accum[0] - cycles_before;
    } else {
        drv->submits_since_flush++;
        if (drv->submits_since_flush >= DRV_PERF_FLUSH_INTERVAL) {
            Q1_Status fl = drv_perf_flush(drv);
            if (fl != Q1_OK)
                return fl;
        }
    }
    return Q1_OK;
}

Q1_Status Q1_DrvPerfRead(Q1_Driver drv,
                         Q1_PerfCounter* out_counters,
                         size_t capacity,
                         size_t* out_count) {
    if (!drv)
        return Q1_EINVAL;
    if (!out_counters && capacity != 0u)
        return Q1_EINVAL;

    if (!out_counters) {
        if (out_count)
            *out_count = drv->counter_count;
        return Q1_OK;
    }

    Q1_Status st = drv_perf_flush(drv);
    if (st != Q1_OK)
        return st;

    size_t n = drv->counter_count < capacity ? drv->counter_count : capacity;
    for (size_t i = 0; i < n; i++) {
        out_counters[i].name  = drv->counter_descs[i].name;
        out_counters[i].value = drv->perf_accum[i];
        out_counters[i].unit  = drv->counter_descs[i].unit;
    }
    if (out_count)
        *out_count = drv->counter_count;
    return Q1_OK;
}

Q1_Status Q1_DrvPerfReset(Q1_Driver drv) {
    if (!drv)
        return Q1_EINVAL;
    if (drv->perf_accum && drv->counter_count > 0u)
        memset(drv->perf_accum, 0, drv->counter_count * sizeof(uint64_t));
    drv->submit_ns           = 0u;
    drv->submits_since_flush = 0u;
    return drv_perf_clear_hw(drv);
}

uint64_t Q1_DrvSubmitNs(Q1_Driver drv) {
    return drv ? drv->submit_ns : 0u;
}

uint32_t Q1_DrvLastError(Q1_Driver drv) {
    return drv ? drv->last_hw_error : 0u;
}

static const Q1_DrvOps g_drv_ops = {
    .get_info     = Q1_DrvGetInfo,
    .mem_alloc    = Q1_DrvMemAlloc,
    .mem_free     = Q1_DrvMemFree,
    .mem_ptr      = Q1_DrvMemPtr,
    .mem_phy_addr = Q1_DrvMemPhyAddr,
    .mem_size     = Q1_DrvMemSize,
    .mem_sync     = Q1_DrvMemSync,
    .submit       = Q1_DrvSubmit,
    .perf_read    = Q1_DrvPerfRead,
    .perf_reset   = Q1_DrvPerfReset,
    .submit_ns    = Q1_DrvSubmitNs,
    .last_error   = Q1_DrvLastError
};

const Q1_DrvOps* Q1_DrvGetOps(void) {
    return &g_drv_ops;
}
