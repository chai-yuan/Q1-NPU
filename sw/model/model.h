#ifndef Q1_MODEL_H
#define Q1_MODEL_H

/*
 * model.h —— Q1-NPU 通用推理包（.so 插件 / 静态链接包）统一入口契约。
 *
 * 设计原则：
 * 1. 保持极薄、与具体任务无关：承载基础数值类型、统一性能统计、ABI 版本、
 *    任务类型、目标平台标识（Q1_HW_ID_SOFT / Q1_HW_ID_V3 / Q1_HW_ID_V4）与任务虚表；
 * 2. 具体任务接口按领域拆分为独立头文件（如 model/llm.h、model/img2img.h 等）；
 * 3. 每个推理包导出唯一入口符号 q1_model_pkg_get()：
 *    - Linux/Host 上通过 dlopen + dlsym("q1_model_pkg_get") 动态加载；
 *    - 嵌入式裸机上直接静态链接并调用 q1_model_pkg_get()，推理包代码零修改。
 */

#include "../driver/q1-driver.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q1_MODEL_ABI_VERSION 4u
#define Q1_MODEL_PKG_SYMBOL  "q1_model_pkg_get"

/* 激活与输出张量的标量元素数据类型（用于残差流、Norm、RoPE、Attention、KV-Cache）。 */
typedef enum {
    Q1_DTYPE_I8   = 0, /* 有符号 INT8，对称量化范围 [-127, 127] */
    Q1_DTYPE_F16  = 1, /* IEEE-754 binary16 (uint16_t 位模式) */
    Q1_DTYPE_BF16 = 2, /* bfloat16 (uint16_t 位模式) */
    Q1_DTYPE_F32  = 3  /* IEEE-754 binary32 (float) */
} Q1_DType;

/*
 * 线性层输入激活的量化格式与分组粒度（跨软/硬件平台共享）。
 * 模型推理包内可按层、按算子自由混用不同激活格式，不被全局单一格式绑定。
 */
typedef enum {
    Q1_ACT_QUANT_AUTO    = 0, /* 由算子/平台按对应权重格式自动选择推荐激活格式 */
    Q1_ACT_QUANT_NONE    = 1, /* 仅纯软件核有效：不量化激活，权重反量化后纯浮点计算 */
    Q1_ACT_QUANT_I8      = 2, /* 裸 INT8 [-127, 127]，无 scale（隐含 1.0） */
    Q1_ACT_QUANT_Q8_G128 = 3, /* 每 128 元素动态对称量化至 [-127, 127] + BF16 scale */
    Q1_ACT_QUANT_Q8_G64  = 4  /* 每 64  元素动态对称量化至 [-127, 127] + BF16 scale */
} Q1_ActQuant;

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

static inline size_t Q1_RowBytes(uint32_t cols, Q1_DType dt) {
    return (size_t)cols * Q1_DTypeSize(dt);
}

static inline size_t Q1_AlignedStride(uint32_t cols, Q1_DType dt, size_t align) {
    return Q1_ALIGN_UP(Q1_RowBytes(cols, dt), align ? align : Q1_ALIGN);
}

static inline size_t Q1_DefaultStride(uint32_t cols, Q1_DType dt) {
    return Q1_AlignedStride(cols, dt, Q1_ALIGN);
}

/* 平台无关的执行统计与底层硬件性能计数器快照（纯软件平台 hw_* 字段为 0）。 */
#define Q1_MAX_HW_COUNTERS 16u

typedef struct {
    uint64_t submit_calls; /* 硬件指令流提交次数（纯软件平台为 0） */
    uint64_t matmul_ops;   /* 累计执行的逻辑线性层/MatMul 总算子个数 */
    uint64_t logical_macs; /* 累计逻辑总乘加数 sum(M * N * K) */

    uint64_t hw_submit_ns; /* 驱动层 Q1_DrvSubmit 累计阻塞执行耗时（ns，纯软件平台为 0） */
    uint64_t hw_insns;     /* 累计提交给硬件执行的指令条数（纯软件平台为 0） */
    uint64_t hw_cycles;    /* 硬件周期计数器累计值（纯软件平台为 0） */

    uint32_t       hw_counter_count;                /* 硬件自描述计数器有效条数（纯软件平台为 0） */
    Q1_PerfCounter hw_counters[Q1_MAX_HW_COUNTERS]; /* 底层硬件性能计数器快照（版本无关） */
} Q1_Perf;

typedef enum {
    Q1_TASK_UNKNOWN = 0,
    Q1_TASK_LLM     = 1, /* ops 指向 const Q1_LlmOps*（定义于 model/llm.h） */
    Q1_TASK_IMG2IMG = 2  /* ops 指向 const Q1_Img2ImgOps*（定义于 model/img2img.h） */
} Q1_TaskKind;

typedef struct {
    uint32_t    abi_version;    /* 须等于 Q1_MODEL_ABI_VERSION */
    Q1_TaskKind task_kind;      /* 决定 ops 指向的任务虚表类型 */
    const char* pkg_name;       /* 推理包名称，如 "qwen3_soft" / "qwen3_q1v3" / "qwen3_q1v4" */
    const char* model_family;   /* 适用模型家族，如 "qwen3" / "mae" */
    uint32_t    required_hw_id; /* Q1_HW_ID_SOFT(0) 表示纯软件平台；否则须匹配 driver.hw_id */
    const void* ops;            /* 对应 task_kind 的只读操作虚表 */
} Q1_ModelPkg;

typedef const Q1_ModelPkg* (*Q1_ModelPkgGetFn)(void);

/*
 * 推理包导出入口：
 * - 默认构建（动态 .so 插件或单包静态链接）：同时导出包专属符号与通用入口 q1_model_pkg_get()；
 * - 定义 Q1_MODEL_STATIC_ONLY（多包静态合编入单一可执行文件，如 q1-infer-soft）：
 *   仅导出包专属符号（如 q1_pkg_qwen3_soft_get），避免多包符号冲突。
 */
#ifndef Q1_MODEL_STATIC_ONLY
const Q1_ModelPkg* q1_model_pkg_get(void);
#define Q1_MODEL_PKG_EXPORT(unique_fn, pkg_var) \
    const Q1_ModelPkg* unique_fn(void);         \
    const Q1_ModelPkg* unique_fn(void) {        \
        return &(pkg_var);                      \
    }                                           \
    const Q1_ModelPkg* q1_model_pkg_get(void) { \
        return &(pkg_var);                      \
    }
#else
#define Q1_MODEL_PKG_EXPORT(unique_fn, pkg_var) \
    const Q1_ModelPkg* unique_fn(void);         \
    const Q1_ModelPkg* unique_fn(void) {        \
        return &(pkg_var);                      \
    }
#endif

#ifdef __cplusplus
}
#endif

#endif /* Q1_MODEL_H */
