#ifndef Q1_DRIVER_H
#define Q1_DRIVER_H

/*
 * q1-driver.h —— Q1-NPU 最底层的裸设备与指令流端口（对标 TVM-VTA 的 vta/driver.h）。
 *
 * 设计定位：
 * 1. 只负责三件事：设备打开/查询、DMA 物理连续内存管理、提交一段二进制指令流并等待完成。
 * 2. 不感知具体模型、算子、分块策略或指令集内部位域编码（具体 ISA 位域定义独立存放，
 *    当硬件从 64-bit 原子指令演进为 128-bit VTA 式解耦指令流时，本头文件保持不变）。
 * 3. 供两类调用者使用：
 *    - q1-accel 硬件后端（将算子或 Q1_Cmd 编译为指令流后通过本接口提交）；
 *    - 追求极致性能的底层开发者 / 离线指令编译器（直接构造裸指令流压榨硬件极限）。
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 硬件 DMA 首地址与多行步长的默认字节对齐基准（统一 64-bit 总线拍宽 = 8 Bytes）。 */
#define Q1_ALIGN 8u
#define Q1_ALIGN_UP(x, a) (((size_t)(x) + ((size_t)(a) - 1u)) & ~((size_t)(a) - 1u))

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
    uint32_t hw_id;       /* 硬件标识魔数（如 REG_CORE_ID） */
    uint32_t insn_bytes;  /* 单条硬件指令字节宽度（如 8 表示 64-bit 指令，16 表示 128-bit 指令） */
    uint32_t dma_align;   /* DMA 首地址与步长字节对齐要求（如 16） */
    uint32_t addr_bits;   /* 硬件有效物理地址位宽（如 32 或 64） */
    uint32_t tile_m;      /* 片上结果缓存最大行数（如 128） */
    uint32_t tile_n;      /* 片上权重缓存最大输出通道数（如 128） */
    uint32_t tile_k;      /* 硬件单次点积特征组宽（如 128） */
} Q1_DrvInfo;

/* ---------------- 设备生命周期 ---------------- */

Q1_Status Q1_DrvOpen(uint32_t device_index, Q1_Driver* out_drv);
/* 仍存在未释放的 Q1_DrvMem 时返回 Q1_EBUSY。 */
Q1_Status Q1_DrvClose(Q1_Driver drv);
Q1_Status Q1_DrvGetInfo(Q1_Driver drv, Q1_DrvInfo* out_info);

/* ---------------- DMA 连续物理内存 ---------------- */

/*
 * 分配一块设备 DMA 可直接寻址、主机可直接指针读写的连续内存（首地址按 dma_align 对齐）。
 * 可同时用于存放权重块、激活张量、以及待硬件 Fetch 单元拉取的二进制指令流本身。
 */
Q1_Status Q1_DrvMemAlloc(Q1_Driver drv, size_t bytes, Q1_DrvMem* out_mem);
void Q1_DrvMemFree(Q1_DrvMem mem);

void* Q1_DrvMemPtr(Q1_DrvMem mem);
q1_phy_addr_t Q1_DrvMemPhyAddr(Q1_DrvMem mem);
size_t Q1_DrvMemSize(Q1_DrvMem mem);

Q1_Status Q1_DrvMemSync(Q1_DrvMem mem, size_t offset, size_t bytes, Q1_SyncDir dir);

/* ---------------- 指令流提交端口 ---------------- */

/*
 * 向硬件提交一段连续的二进制指令流并同步等待执行完成（对标 VTADeviceRun）。
 *
 * 参数：
 *   insn_mem    : 存放指令流的 DMA 内存块（调用方在修改指令字后须先完成 Q1_SYNC_TO_DEVICE）
 *   byte_offset : 指令流在 insn_mem 内的起始字节偏移（须按 insn_bytes 及硬件取指要求对齐）
 *   insn_count  : 指令条数（> 0，总字节数 = insn_count * info.insn_bytes）
 *   out_cycles  : 可选（允许为 NULL），返回本次提交期间硬件周期计数器的增量
 *
 * 演进兼容：
 *   - 在当前 v2 硬件（MMIO 单指令寄存器）下，驱动在内部遍历指令字逐条发射；
 *   - 在下一代 VTA 式硬件（带 Fetch DMA 队列）下，驱动仅写一次物理首地址与条数并触发 LAUNCH。
 */
Q1_Status Q1_DrvSubmit(Q1_Driver drv,
                       Q1_DrvMem insn_mem,
                       size_t byte_offset,
                       uint32_t insn_count,
                       uint64_t* out_cycles);

const char* Q1_StatusString(Q1_Status status);

#ifdef __cplusplus
}
#endif

#endif /* Q1_DRIVER_H */
