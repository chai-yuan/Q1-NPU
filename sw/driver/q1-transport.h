#ifndef Q1_TRANSPORT_H
#define Q1_TRANSPORT_H

/*
 * q1-transport.h —— driver 内部物理传输与 DMA 内存抽象（不对外暴露）。
 *
 * 将“如何访问控制寄存器与 DMA 内存”（TCP 仿真 / Linux UIO / 裸机 MMIO）
 * 与“硬件控制寄存器协议”（q1-driver-core.c 中的 v2 / v3 提交流程）彻底解耦。
 */

#include "q1-driver.h"

typedef struct q1_transport_ctx* Q1_TransportCtx;
typedef struct q1_transport_mem* Q1_TransportMem;

typedef struct {
    const char* name;
    uint32_t dma_align;
    uint32_t addr_bits;

    Q1_Status       (*open)(uint32_t device_index, Q1_TransportCtx* out_ctx);
    Q1_Status       (*close)(Q1_TransportCtx ctx);
    /* DMA 物理内存池基址（供 core 写入 REG_DATA_BASE_LO/HI；未实现或 0 表示直通绝对物理地址）。 */
    q1_phy_addr_t   (*data_base)(Q1_TransportCtx ctx);

    int             (*mmio_read32)(Q1_TransportCtx ctx, uint32_t reg_offset, uint32_t* out_val);
    int             (*mmio_write32)(Q1_TransportCtx ctx, uint32_t reg_offset, uint32_t val);

    Q1_Status       (*mem_alloc)(Q1_TransportCtx ctx, size_t bytes, Q1_TransportMem* out_mem);
    void            (*mem_free)(Q1_TransportCtx ctx, Q1_TransportMem mem);
    void*           (*mem_ptr)(Q1_TransportMem mem);
    /* 设备侧可见内存镜像指针（供 v2 MMIO 逐条读指令发射使用，v3 DMA Fetch 无需使用）。 */
    const uint8_t*  (*mem_dev_ptr)(Q1_TransportMem mem);
    q1_phy_addr_t   (*mem_phy_addr)(Q1_TransportMem mem);
    size_t          (*mem_size)(Q1_TransportMem mem);
    Q1_Status       (*mem_sync)(Q1_TransportCtx ctx, Q1_TransportMem mem,
                                size_t offset, size_t bytes, Q1_SyncDir dir);
} Q1_TransportOps;

/* 当前编译链接的默认物理传输实现（如 q1-transport-remote.c）。 */
const Q1_TransportOps* q1_transport_default(void);

#endif /* Q1_TRANSPORT_H */
