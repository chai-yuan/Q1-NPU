#ifndef Q1_ACCEL_H
#define Q1_ACCEL_H

/*
 * q1-accel.h —— 面向模型与运行时开发者的算子与命令录制抽象层。
 *
 * 设计定位：
 * 1. 日常模型开发只需包含本头文件，面向干净的张量视图与 MatMul + Epilogue 语义编程，
 *    完全屏蔽分块循环、片上 SRAM 槽位分配、双缓冲与硬件信号量（pop/push）细节。
 * 2. 同时提供两种执行模式：
 *    - 命令录制重放（Q1_Cmd）：初始化时录制连续算子并一次性编译固化为底层指令流，
 *      推理循环中直接零开销重放，消除 CPU 动态拼装指令耗时并打通跨算子硬件流水线；
 *    - 即时同步执行（Q1_MatMul）：一行调用完成计算，适合变长 Prefill、测试与快速原型。
 * 3. 保留向底层 q1-driver.h 下沉的逃生通道（Q1_DeviceGetDriver / Q1_BufferDrvMem 等），
 *    允许对个别热点层混用手工定制的极致裸指令流，无需拷贝内存。
 */

#include "../driver/q1-driver.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q1_ACCEL_API_VERSION 1u

typedef struct q1_device* Q1_Device;
typedef struct q1_weight* Q1_Weight;
typedef struct q1_buffer* Q1_Buffer;
typedef struct q1_cmd*    Q1_Cmd;

/*
 * 激活、偏置与输出张量的元素数据类型。
 * 当前硬件原生支持 BF16 / I8 / Q8_G128 输入与 BF16 输出。
 */
typedef enum {
    Q1_DTYPE_I8      = 0, /* 有符号 INT8，对称量化范围 [-127, 127]（无外部 scale） */
    Q1_DTYPE_F16     = 1, /* IEEE-754 binary16 (uint16_t 位模式) */
    Q1_DTYPE_BF16    = 2, /* bfloat16 (uint16_t 位模式) */
    Q1_DTYPE_F32     = 3, /* IEEE-754 binary32 (float) */
    Q1_DTYPE_Q8_G128 = 4  /* 136B 定长块：8B 头(低 2B BF16 scale + 6B 预留) + 128×INT8 */
} Q1_DType;

#define Q1_Q8_G128_GROUP       128u
#define Q1_Q8_G128_BLOCK_BYTES 136u

typedef struct {
    uint16_t scale_bf16;
    uint16_t reserved[3];
    int8_t   qs[128];
} Q1_BlockQ8G128;

#define Q1_DTYPE_BIT(dt) (1u << (unsigned)(dt))

static inline size_t Q1_DTypeSize(Q1_DType dt) {
    switch (dt) {
    case Q1_DTYPE_I8:   return 1u;
    case Q1_DTYPE_F16:
    case Q1_DTYPE_BF16: return 2u;
    case Q1_DTYPE_F32:  return 4u;
    default:            return 0u;
    }
}

/* 计算单行逻辑数据占用的紧凑字节数（兼容分组块类型 Q8_G128）。 */
static inline size_t Q1_RowBytes(uint32_t cols, Q1_DType dt) {
    if (dt == Q1_DTYPE_Q8_G128)
        return (cols % Q1_Q8_G128_GROUP == 0u)
             ? ((size_t)(cols / Q1_Q8_G128_GROUP) * Q1_Q8_G128_BLOCK_BYTES)
             : 0u;
    return (size_t)cols * Q1_DTypeSize(dt);
}

/* 计算满足硬件 DMA 对齐要求的默认行步长（字节）。 */
static inline size_t Q1_DefaultStride(uint32_t cols, Q1_DType dt) {
    return Q1_ALIGN_UP(Q1_RowBytes(cols, dt), Q1_ALIGN);
}

/*
 * 静态分组缩放 1-bit 权重块格式。
 * 直接对接 GGUF 等磁盘原始块流（如流式读入的临时缓冲），由后端一次性完成硬件 Tile 排布。
 */
typedef enum {
    /*
     * GGUF Q1_0 原生块格式（group_size = 128，18 字节/块）：
     *   bytes[0..1]  : 小端 IEEE-754 FP16 缩放因子 w_scale
     *   bytes[2..17] : 128 个二值符号位，bit=1 表示 +1，bit=0 表示 -1
     * 逻辑形状 [out_features][in_features] 按行优先连续存放
     * out_features * (in_features / 128) 个 18 字节块。
     */
    Q1_WEIGHT_Q1_0_G128 = 0,

    /* 预留：细粒度分组 Q1_0 变体（group_size = 64，10 字节/块：2B FP16 + 8B bits）。 */
    Q1_WEIGHT_Q1_0_G64  = 1
} Q1_WeightFormat;

#define Q1_WEIGHT_FMT_BIT(fmt) (1u << (unsigned)(fmt))

/* 流式后处理（Epilogue）逐元素激活类型。 */
typedef enum {
    Q1_ACT_NONE = 0,
    Q1_ACT_RELU = 1, /* max(0, x) */
    Q1_ACT_SILU = 2, /* x / (1 + exp(-x)) */
    Q1_ACT_GELU = 3  /* 0.5 * x * (1 + erf(x / sqrt(2))) */
} Q1_ActType;

/* 流式后处理（Epilogue）逐元素二元融合操作。 */
typedef enum {
    Q1_FUSE_NONE = 0,
    Q1_FUSE_ADD  = 1, /* y = y + aux（如 Transformer 残差连接 x += wo * attn） */
    Q1_FUSE_MUL  = 2  /* y = y * aux（如 SwiGLU 门控融合 gate = (norm * W_up^T) * silu_gate） */
} Q1_FuseOp;

/* 标识哪些后处理阶段已由底层硬件原生加速（未置位的阶段由后端内部用软件透明兜底）。 */
typedef enum {
    Q1_HW_EPI_SCALE = 1u << 0,
    Q1_HW_EPI_BIAS  = 1u << 1,
    Q1_HW_EPI_RELU  = 1u << 2,
    Q1_HW_EPI_SILU  = 1u << 3,
    Q1_HW_EPI_GELU  = 1u << 4,
    Q1_HW_EPI_ADD   = 1u << 5,
    Q1_HW_EPI_MUL   = 1u << 6
} Q1_HwEpilogueBits;

typedef struct {
    uint32_t api_version;
    uint32_t align_bytes;    /* DMA 地址与多行步长对齐字节数（通常为 Q1_ALIGN = 16） */

    uint32_t weight_formats; /* Q1_WEIGHT_FMT_BIT 位掩码 */
    uint32_t in_dtypes;      /* Q1_DTYPE_BIT 位掩码 */
    uint32_t out_dtypes;     /* Q1_DTYPE_BIT 位掩码 */
    uint32_t hw_epilogues;   /* Q1_HwEpilogueBits 位掩码（查询硬件原生卸载覆盖率） */

    uint32_t tile_m;         /* 单次硬件计算最大行数（后端自动处理超出的逻辑尺寸） */
    uint32_t tile_n;         /* 单次硬件加载最大输出通道数 */
    uint32_t tile_k;         /* 单次硬件点积特征组宽 */
} Q1_Caps;

#define Q1_MAX_HW_COUNTERS 16u

typedef struct {
    uint64_t submit_calls;    /* 硬件指令流提交次数（反映跨算子合并度） */
    uint64_t matmul_ops;      /* 累计执行的逻辑 MatMul 算子个数 */
    uint64_t epilogue_sw_ops; /* 触发后端软件后处理兜底的算子个数 */
    uint64_t logical_macs;    /* 累计逻辑乘加数 sum(M * N * K) */
    uint64_t hw_insns;        /* 累计提交给硬件执行的指令条数（纯软件后端为 0） */
    uint64_t hw_cycles;       /* 硬件周期计数器累计值（纯软件后端为 0） */

    uint32_t       hw_counter_count;                /* 硬件自描述计数器有效条数（纯软件后端为 0） */
    Q1_PerfCounter hw_counters[Q1_MAX_HW_COUNTERS]; /* 底层硬件性能计数器快照（版本无关） */
} Q1_Perf;

/* 权重创建描述。Create 返回后，后端已完成设备侧重排/上传，data 可立即释放或解除映射。 */
typedef struct {
    Q1_WeightFormat format;
    uint32_t out_features;   /* N > 0 */
    uint32_t in_features;    /* K > 0，须为对应格式 group_size 的整数倍 */
    const void* data;        /* 原始紧密权重块首地址 */
    size_t bytes;            /* 必须严格等于逻辑块总数 * 每块字节数 */
} Q1_WeightDesc;

/*
 * 缓冲区上的轻量二维张量视图（按值传递，不拥有底层生命周期；buffer == NULL 表示空视图）。
 * - offset 必须按 align_bytes 对齐。
 * - row_stride 为 0 时，等价于 Q1_DefaultStride(cols, dtype)；
 *   非 0 时，不得小于单行有效字节数，且在 rows > 1 时必须按 align_bytes 对齐。
 * - 允许同一 Q1_Buffer 内的不同不重叠偏移区间分别充当输入与输出（支持单工作区 Arena）。
 */
typedef struct {
    Q1_Buffer buffer;
    Q1_DType dtype;
    size_t offset;
    size_t row_stride;
} Q1_View;

static inline Q1_View Q1_MakeView(Q1_Buffer buffer, Q1_DType dtype,
                                  size_t offset, size_t row_stride) {
    Q1_View v = { buffer, dtype, offset, row_stride };
    return v;
}

/*
 * 矩阵乘流式后处理描述（可选，传 NULL 表示纯矩阵乘）。
 * 严格限定为沿输出通道 N 独立的流式局部操作，固定执行顺序：
 *   1. scale (可选 [1][N]) -> 2. bias (可选 [1][N]) -> 3. act -> 4. fuse(aux [M][N])
 * 所有输入与附加视图（input / scale / bias / aux）与 output 的字节区间均不得重叠，
 * 以保证无论硬件片上融合还是写回后软件兜底均不存在覆盖冒险（模型层通过双缓冲乒乓视图实现零拷贝残差/门控）。
 */
typedef struct {
    Q1_View scale;
    Q1_View bias;
    Q1_ActType act;
    Q1_FuseOp fuse;
    Q1_View aux;
} Q1_Epilogue;

/* ---------------- 设备管理 ---------------- */

/*
 * 便捷宿主入口：根据环境变量 Q1_BACKEND ("soft" / "remote"，默认 "soft") 打开设备；
 * 若使用硬件驱动，由本设备拥有并在 Q1_DeviceClose 时自动关闭底层驱动。
 */
Q1_Status Q1_DeviceOpen(uint32_t device_index, Q1_Device* out_device);

/*
 * 依赖倒置入口（推荐供模型推理包 .so 使用）：
 * - drv == NULL：自动选择纯软件参考后端 (soft)；
 * - drv != NULL：自动读取 drv_ops->get_info(drv) 的 hw_id 路由至对应硬件后端 (v2 / v3)；
 * 本设备不拥有 drv 的生命周期，Q1_DeviceClose 不会关闭 drv。
 */
Q1_Status Q1_DeviceWrapDriver(Q1_Driver drv, const Q1_DrvOps* drv_ops, Q1_Device* out_device);

/* 仍存在未销毁的 Weight、Buffer 或 Cmd 时返回 Q1_EBUSY。 */
Q1_Status Q1_DeviceClose(Q1_Device device);
Q1_Status Q1_DeviceGetCaps(Q1_Device device, Q1_Caps* out_caps);

Q1_Status Q1_DeviceGetPerf(Q1_Device device, Q1_Perf* out_perf);
Q1_Status Q1_DeviceResetPerf(Q1_Device device);

/* ---------------- 静态权重 ---------------- */

Q1_Status Q1_WeightCreate(Q1_Device device, const Q1_WeightDesc* desc, Q1_Weight* out_weight);
void Q1_WeightDestroy(Q1_Weight weight);
void Q1_WeightShape(Q1_Weight weight, uint32_t* out_n, uint32_t* out_k);

/* ---------------- 零拷贝共享缓冲区 ---------------- */

Q1_Status Q1_BufferAlloc(Q1_Device device, size_t bytes, Q1_Buffer* out_buffer);
void Q1_BufferFree(Q1_Buffer buffer);
void* Q1_BufferPtr(Q1_Buffer buffer);
size_t Q1_BufferSize(Q1_Buffer buffer);
Q1_Status Q1_BufferSync(Q1_Buffer buffer, size_t offset, size_t bytes, Q1_SyncDir dir);

static inline Q1_Status Q1_BufferWrite(Q1_Buffer buffer, size_t offset,
                                       const void* src, size_t bytes) {
    size_t cap = Q1_BufferSize(buffer);
    uint8_t* ptr = (uint8_t*)Q1_BufferPtr(buffer);
    if (!ptr || (bytes != 0 && !src) || offset > cap || bytes > cap - offset)
        return Q1_EINVAL;
    if (bytes != 0)
        memcpy(ptr + offset, src, bytes);
    return Q1_BufferSync(buffer, offset, bytes, Q1_SYNC_TO_DEVICE);
}

static inline Q1_Status Q1_BufferRead(Q1_Buffer buffer, size_t offset,
                                      void* dst, size_t bytes) {
    size_t cap = Q1_BufferSize(buffer);
    const uint8_t* ptr = (const uint8_t*)Q1_BufferPtr(buffer);
    if (!ptr || (bytes != 0 && !dst) || offset > cap || bytes > cap - offset)
        return Q1_EINVAL;
    Q1_Status st = Q1_BufferSync(buffer, offset, bytes, Q1_SYNC_FROM_DEVICE);
    if (st != Q1_OK)
        return st;
    if (bytes != 0)
        memcpy(dst, ptr + offset, bytes);
    return Q1_OK;
}

/* ---------------- 命令流录制与重放（面向零开销指令流流水线） ---------------- */

/*
 * 生命周期：
 *   Q1_CmdCreate -> 多次 Q1_CmdMatMul -> Q1_CmdCompile -> 任意次 Q1_CmdRun
 *   （如需重新录制，调用 Q1_CmdReset 后再次录制并 Compile；最后 Q1_CmdDestroy）。
 *
 * 被录制的 Weight 与 Buffer 由调用方保持有效，直至 Cmd 被 Reset 或 Destroy。
 *
 * 算术契约（设权重组宽为 G，groups = K / G）：
 *   - I8 直通模式：Z[m][n] = sum_g (dot(X[m, g], W[n, g]) * w_scale[n][g])
 *   - 浮点动态分组量化模式（Per-G-Group，如 G=128）：
 *     每组独立计算 a = max |X[m, g]|，s_act = a / 127，量化至 [-127, 127]，
 *     Z[m][n] = sum_g ((dot(Q[m, g], W[n, g]) * w_scale[n][g]) * s_act)
 *   - Epilogue：若非 NULL，依次应用 scale -> bias -> act -> fuse 写入 Y[m][n]。
 */
Q1_Status Q1_CmdCreate(Q1_Device device, Q1_Cmd* out_cmd);
void Q1_CmdDestroy(Q1_Cmd cmd);
Q1_Status Q1_CmdReset(Q1_Cmd cmd);

Q1_Status Q1_CmdMatMul(Q1_Cmd cmd,
                       Q1_Weight weight,
                       const Q1_View* input,
                       const Q1_View* output,
                       uint32_t rows,
                       const Q1_Epilogue* epilogue);

/* 将已录制的算子序列一次性规划并固化为底层硬件指令流。 */
Q1_Status Q1_CmdCompile(Q1_Cmd cmd);

/* 同步提交并执行已固化的命令流（推理热路径零指令生成开销）。 */
Q1_Status Q1_CmdRun(Q1_Cmd cmd);

/* ---------------- 即时同步算子（便捷入口） ---------------- */

/* 单算子即时执行，适合变长 Prefill、单算子测试或无需手动管理 Q1_Cmd 的极简场景。 */
Q1_Status Q1_MatMul(Q1_Device device,
                    Q1_Weight weight,
                    const Q1_View* input,
                    const Q1_View* output,
                    uint32_t rows,
                    const Q1_Epilogue* epilogue);

/* ---------------- 底层逃生通道（与 q1-driver.h 零拷贝互通） ---------------- */

/* 获取底层硬件驱动句柄（纯软件 soft 后端返回 NULL）。 */
Q1_Driver Q1_DeviceGetDriver(Q1_Device device);

/* 获取缓冲区底层 DMA 内存句柄（纯软件 soft 后端返回 NULL）。 */
Q1_DrvMem Q1_BufferGetDrvMem(Q1_Buffer buffer);

/*
 * 当已编译的 Q1_Cmd 完全固化为单段纯硬件指令流时，返回其指令缓冲区及偏移/条数；
 * 若包含主机软件兜底分段或处于纯软件后端，则返回 NULL。便于反汇编检视或导出仿真激励。
 */
Q1_DrvMem Q1_CmdGetInsnMem(Q1_Cmd cmd, size_t* out_byte_offset, uint32_t* out_insn_count);

#ifdef __cplusplus
}
#endif

#endif /* Q1_ACCEL_H */
