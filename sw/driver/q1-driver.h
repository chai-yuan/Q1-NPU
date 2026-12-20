#ifndef Q1_DRIVER_H
#define Q1_DRIVER_H

/*
 * q1-driver.h —— Q1-NPU 最底层的裸设备与指令流端口。
 *
 * 设计定位：
 * 1. 只负责三件事：设备打开/查询、DMA 物理连续内存管理、提交一段二进制指令流并等待完成。
 * 2. 屏蔽底层物理传输差异（TCP 仿真 / Linux UIO / 裸机 MMIO），并依据 CORE_ID 自动适配
 *    不同代际的控制寄存器协议（如 v2 64-bit MMIO 发射 / v3 128-bit DMA Fetch）。
 * 3. 提供 Q1_DrvOps 函数表用于依赖倒置注入：模型推理包 (.so) 仅依赖本头文件，
 *    由宿主运行时在初始化时注入 (Q1_Driver, const Q1_DrvOps*)，不绑定具体传输实现。
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 硬件 DMA 首地址与多行步长的默认字节对齐基准（统一 64-bit 总线拍宽 = 8 Bytes）。 */
#define Q1_ALIGN 8u
#define Q1_ALIGN_UP(x, a) (((size_t)(x) + ((size_t)(a) - 1u)) & ~((size_t)(a) - 1u))

/* 已知硬件架构 CORE_ID 魔数。 */
#define Q1_HW_ID_SOFT 0x00000000u /* 纯 C 软件平台，不依赖硬件驱动 */
#define Q1_HW_ID_V2   0x424E4E32u /* "BNN2" —— hw/v2 64-bit 原子指令架构 */
#define Q1_HW_ID_V3   0x51315633u /* "Q1V3" —— hw/v3 128-bit 解耦指令流架构 */
#define Q1_HW_ID_V4   0x51315634u /* "Q1V4" —— hw/v4 128-bit 四队列 + VPU 架构 */

/* 设备物理/DMA 地址类型（兼容 32-bit Zynq SoC 与未来 64-bit 总线空间）。 */
typedef uint64_t q1_phy_addr_t;

typedef struct q1_driver* Q1_Driver;
typedef struct q1_drv_mem* Q1_DrvMem;

typedef enum {
    Q1_OK       =  0,
    Q1_EINVAL   = -1, /* 参数非法、未对齐、越界或非法状态转换 */
    Q1_ENOMEM   = -2, /* 主机或设备 DMA 内存不足 */
    Q1_ENOTSUP  = -3, /* 当前设备或后端不支持的能力 */
    Q1_EBUSY    = -4, /* 关闭时仍有未释放的资源句柄 */
    Q1_EIO      = -5, /* 硬件执行报错（如 CTRL_ERROR）或总线/通信故障 */
    Q1_ETIMEOUT = -6  /* 等待硬件完成超时 */
} Q1_Status;

typedef enum {
    Q1_SYNC_TO_DEVICE   = 0, /* CPU 写入完毕，刷写 Cache / 同步给设备 DMA 读取 */
    Q1_SYNC_FROM_DEVICE = 1  /* 设备 DMA 写回完毕，失效 Cache / 同步给 CPU 读取 */
} Q1_SyncDir;

/* 底层硬件物理特征描述。 */
typedef struct {
    uint32_t hw_id;       /* 硬件标识魔数（如 Q1_HW_ID_V2 / Q1_HW_ID_V3） */
    uint32_t insn_bytes;  /* 单条硬件指令字节宽度（v2=8，v3=16） */
    uint32_t dma_align;   /* DMA 首地址与步长字节对齐要求（如 8） */
    uint32_t addr_bits;   /* 硬件有效物理地址位宽（如 32 或 64） */
    uint32_t tile_m;      /* 片上结果缓存最大行数（如 32） */
    uint32_t tile_n;      /* 片上权重缓存最大输出通道数（如 128） */
    uint32_t tile_k;      /* 硬件单次点积特征组宽（如 128） */
} Q1_DrvInfo;

/* 硬件性能计数器单位语义（用于上层版本无关格式化与分析）。 */
typedef enum {
    Q1_COUNTER_COUNT  = 0, /* 纯事件/指令计数 */
    Q1_COUNTER_CYCLES = 1, /* 硬件时钟周期数 */
    Q1_COUNTER_BYTES  = 2  /* 传输字节数 */
} Q1_CounterUnit;

/* 自描述硬件性能计数器条目（由 driver 按具体硬件版本动态表驱动填充）。 */
typedef struct {
    const char*    name;  /* 稳定键名（如 "cycles", "comp_active"），静态只读生命周期 */
    uint64_t       value; /* 64-bit 累计值（driver 负责从硬件 32-bit 寄存器按需汇聚防溢出） */
    Q1_CounterUnit unit;  /* 单位语义 */
} Q1_PerfCounter;

static inline const Q1_PerfCounter* Q1_PerfFindCounter(const Q1_PerfCounter* counters,
                                                       size_t count,
                                                       const char* name) {
    if (!counters || !name)
        return NULL;
    for (size_t i = 0; i < count; i++) {
        if (counters[i].name && strcmp(counters[i].name, name) == 0)
            return &counters[i];
    }
    return NULL;
}

/*
 * 面向插件/推理包注入的驱动操作函数表（依赖倒置）。
 * 宿主打开设备后，通过 Q1_DrvGetOps() 获取本表并与 Q1_Driver 句柄一同传入推理包，
 * 推理包本身无需链接任何具体传输层实现。
 */
typedef struct {
    Q1_Status     (*get_info)(Q1_Driver drv, Q1_DrvInfo* out_info);
    Q1_Status     (*mem_alloc)(Q1_Driver drv, size_t bytes, Q1_DrvMem* out_mem);
    void          (*mem_free)(Q1_DrvMem mem);
    void*         (*mem_ptr)(Q1_DrvMem mem);
    q1_phy_addr_t (*mem_phy_addr)(Q1_DrvMem mem);
    size_t        (*mem_size)(Q1_DrvMem mem);
    Q1_Status     (*mem_sync)(Q1_DrvMem mem, size_t offset, size_t bytes, Q1_SyncDir dir);
    Q1_Status     (*submit)(Q1_Driver drv,
                            Q1_DrvMem insn_mem,
                            size_t byte_offset,
                            uint32_t insn_count,
                            uint64_t* out_cycles);
    Q1_Status     (*perf_read)(Q1_Driver drv,
                               Q1_PerfCounter* out_counters,
                               size_t capacity,
                               size_t* out_count);
    Q1_Status     (*perf_reset)(Q1_Driver drv);
    uint64_t      (*submit_ns)(Q1_Driver drv);
    uint32_t      (*last_error)(Q1_Driver drv);
} Q1_DrvOps;

/* ---------------- 设备生命周期 ---------------- */

Q1_Status Q1_DrvOpen(uint32_t device_index, Q1_Driver* out_drv);
/* 仍存在未释放的 Q1_DrvMem 时返回 Q1_EBUSY。 */
Q1_Status Q1_DrvClose(Q1_Driver drv);
Q1_Status Q1_DrvGetInfo(Q1_Driver drv, Q1_DrvInfo* out_info);

/* 返回指向当前链接的驱动操作函数表的静态常量指针（永不为 NULL）。 */
const Q1_DrvOps* Q1_DrvGetOps(void);

/* ---------------- DMA 连续物理内存 ---------------- */

Q1_Status Q1_DrvMemAlloc(Q1_Driver drv, size_t bytes, Q1_DrvMem* out_mem);
void Q1_DrvMemFree(Q1_DrvMem mem);

void* Q1_DrvMemPtr(Q1_DrvMem mem);
q1_phy_addr_t Q1_DrvMemPhyAddr(Q1_DrvMem mem);
size_t Q1_DrvMemSize(Q1_DrvMem mem);

Q1_Status Q1_DrvMemSync(Q1_DrvMem mem, size_t offset, size_t bytes, Q1_SyncDir dir);

/* ---------------- 指令流提交端口 ---------------- */

Q1_Status Q1_DrvSubmit(Q1_Driver drv,
                       Q1_DrvMem insn_mem,
                       size_t byte_offset,
                       uint32_t insn_count,
                       uint64_t* out_cycles);

/*
 * 读取硬件性能计数器（按需触发一次硬件读清并汇入 64-bit 累加器）：
 * - out_counters == NULL 时仅通过 out_count 返回计数器总数（不触发 MMIO）；
 * - 否则写入 min(total, capacity) 条，并通过 out_count（若非 NULL）返回总数。
 */
Q1_Status Q1_DrvPerfRead(Q1_Driver drv,
                         Q1_PerfCounter* out_counters,
                         size_t capacity,
                         size_t* out_count);

/* 清零驱动 64-bit 累加器、submit 累计耗时及全部硬件性能计数器寄存器。 */
Q1_Status Q1_DrvPerfReset(Q1_Driver drv);

/* 返回自上次打开或 perf_reset 以来，Q1_DrvSubmit 阻塞等待硬件执行的累计墙钟时间（ns）。 */
uint64_t Q1_DrvSubmitNs(Q1_Driver drv);

/* 返回最近一次 Q1_DrvSubmit 硬件报错时锁存的 REG_ERR_CODE (0x1C) 位掩码（无错返回 0）。 */
uint32_t Q1_DrvLastError(Q1_Driver drv);

const char* Q1_StatusString(Q1_Status status);

#ifdef __cplusplus
}
#endif

#endif /* Q1_DRIVER_H */
