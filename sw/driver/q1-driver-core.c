/*
 * q1-driver-core.c —— 传输无关的 Q1-NPU 硬件驱动控制核心。
 *
 * 职责：
 * 1. 通过 q1-transport.h 访问底层物理通道与 DMA 内存；
 * 2. 在 Q1_DrvOpen 时读取 REG_CORE_ID (0x20)，自动识别 hw/v2 ("BNN2") 或 hw/v3 ("Q1V3")；
 * 3. 在 Q1_DrvSubmit 中按设备代际执行对应的硬件提交流程（v2 逐条 MMIO 发射 / v3 DMA Fetch）；
 * 4. 通过 Q1_DrvGetOps() 导出函数表供模型推理包 (.so) 依赖倒置使用。
 */

#include "q1-transport.h"

#include <stdlib.h>

/* 通用 AXI4-Lite 控制寄存器偏移（v2 / v3 兼容基线） */
#define REG_CTRL_STATUS   0x00u
#define REG_CYCLE_CNT     0x04u
#define REG_CMD_LO        0x08u /* v2: 64-bit 指令低 32 位；v3: INSN_ADDR */
#define REG_CMD_HI        0x0Cu /* v2: 64-bit 指令高 32 位；v3: INSN_COUNT */
#define REG_DATA_BASE_LO  0x10u
#define REG_DATA_BASE_HI  0x14u
#define REG_CORE_ID       0x20u

#define CTRL_LAUNCH       (1u << 0)
#define CTRL_DONE         (1u << 1)
#define CTRL_BUSY         (1u << 2)
#define CTRL_ERROR        (1u << 3)
#define CTRL_SOFT_RESET   (1u << 4)

struct q1_driver {
    const Q1_TransportOps* tx;
    Q1_TransportCtx tx_ctx;
    Q1_DrvInfo info;
    size_t alloc_count;
};

struct q1_drv_mem {
    Q1_Driver owner;
    Q1_TransportMem tx_mem;
};

static uint32_t load_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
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

    if (core_id == Q1_HW_ID_V2) {
        info.insn_bytes = 8u;
        info.tile_m     = 32u;
        info.tile_n     = 128u;
        info.tile_k     = 128u;
    } else if (core_id == Q1_HW_ID_V3) {
        info.insn_bytes = 16u;
        info.tile_m     = 32u;
        info.tile_n     = 128u;
        info.tile_k     = 128u;
    } else {
        tx->close(tx_ctx);
        return Q1_ENOTSUP;
    }

    if (!tx->mmio_write32(tx_ctx, REG_CTRL_STATUS, CTRL_SOFT_RESET) ||
        !tx->mmio_write32(tx_ctx, REG_DATA_BASE_LO, 0u) ||
        !tx->mmio_write32(tx_ctx, REG_DATA_BASE_HI, 0u)) {
        tx->close(tx_ctx);
        return Q1_EIO;
    }

    Q1_Driver drv = calloc(1, sizeof *drv);
    if (!drv) {
        tx->close(tx_ctx);
        return Q1_ENOMEM;
    }
    drv->tx     = tx;
    drv->tx_ctx = tx_ctx;
    drv->info   = info;
    *out_drv    = drv;
    return Q1_OK;
}

Q1_Status Q1_DrvClose(Q1_Driver drv) {
    if (!drv)
        return Q1_EINVAL;
    if (drv->alloc_count != 0)
        return Q1_EBUSY;

    Q1_Status st = drv->tx->close(drv->tx_ctx);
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
    return mem ? mem->owner->tx->mem_phy_addr(mem->tx_mem) : 0u;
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

static Q1_Status submit_v3(Q1_Driver drv, Q1_DrvMem insn_mem,
                           size_t byte_offset, uint32_t insn_count) {
    q1_phy_addr_t insn_addr = drv->tx->mem_phy_addr(insn_mem->tx_mem) + byte_offset;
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

    if (out_cycles && !drv->tx->mmio_write32(drv->tx_ctx, REG_CYCLE_CNT, 0u))
        return Q1_EIO;

    Q1_Status st;
    if (drv->info.hw_id == Q1_HW_ID_V2)
        st = submit_v2(drv, insn_mem, byte_offset, insn_count);
    else if (drv->info.hw_id == Q1_HW_ID_V3)
        st = submit_v3(drv, insn_mem, byte_offset, insn_count);
    else
        return Q1_ENOTSUP;

    if (st != Q1_OK)
        return st;

    if (out_cycles) {
        uint32_t cyc = 0;
        if (!drv->tx->mmio_read32(drv->tx_ctx, REG_CYCLE_CNT, &cyc))
            return Q1_EIO;
        *out_cycles = cyc;
    }
    return Q1_OK;
}

static const Q1_DrvOps g_drv_ops = {
    .get_info     = Q1_DrvGetInfo,
    .mem_alloc    = Q1_DrvMemAlloc,
    .mem_free     = Q1_DrvMemFree,
    .mem_ptr      = Q1_DrvMemPtr,
    .mem_phy_addr = Q1_DrvMemPhyAddr,
    .mem_size     = Q1_DrvMemSize,
    .mem_sync     = Q1_DrvMemSync,
    .submit       = Q1_DrvSubmit
};

const Q1_DrvOps* Q1_DrvGetOps(void) {
    return &g_drv_ops;
}
