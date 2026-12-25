#ifndef Q1_GGUF_H
#define Q1_GGUF_H

/*
 * q1-gguf.h —— 通用、零模型耦合的只读 GGUF v3 流式读取器积木。
 *
 * 设计原则：
 * 1. 绝不硬编码任何具体模型（如 qwen3.* / mlp.*）的超参数字段；模型层按 key 按需查询。
 * 2. 采用流式文件读取（无 mmap）：Q1_GgufOpen 仅顺序解析元数据与张量索引表，
 *    张量数据通过 Q1_GgufReadTensor / Q1_GgufReadTensorRange 按需读入调用方缓冲区。
 */

#include "../driver/q1-driver.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q1_GGUF_MAX_DIMS 4u

typedef struct q1_gguf Q1_Gguf;

/*
 * GGUF 张量元素编码编号（全栈权重类型的单一事实来源）。
 * - 与上游 GGML / PrismML 布局一致的格式沿用其标准编号；
 * - Q1-NPU 自研非标准分组格式统一使用 >= Q1_GGUF_TYPE_CUSTOM_BASE (200) 私有号段，
 *   避免与上游 GGML 及社区扩展（如 PrismML PTQ1_0 = 143）冲突。
 */
typedef enum {
    Q1_GGUF_TYPE_F32         = 0,
    Q1_GGUF_TYPE_F16         = 1,
    Q1_GGUF_TYPE_Q4_0        = 2,   /* 32 elems,  18 B (FP16 scale + 16 B split nibbles) */
    Q1_GGUF_TYPE_Q8_0        = 8,   /* 32 elems,  34 B (FP16 scale + 32 B int8) */
    Q1_GGUF_TYPE_BF16        = 30,
    Q1_GGUF_TYPE_TQ1_0       = 34,  /* 256 elems, 54 B (Base-3 trits + FP16 scale) */
    Q1_GGUF_TYPE_MXFP4       = 39,  /* 32 elems,  17 B (E8M0 scale + 16 B nibbles) */
    Q1_GGUF_TYPE_Q1_0        = 41,  /* 128 elems, 18 B (FP16 scale + 16 B sign bits) */
    Q1_GGUF_TYPE_PTQ1_0      = 143, /* 128 elems, 28 B (PrismML Base-3 qs[24]+qh[2]+FP16 d) */
    Q1_GGUF_TYPE_CUSTOM_BASE = 200
} Q1_GgufType;

/* 指向 Q1_Gguf 内部自持字符串池的原始字节串（不保证 NUL 结尾，生命周期与 Q1_Gguf 绑定）。 */
typedef struct {
    const char* data;
    uint32_t len;
} Q1_GgufStr;

typedef struct {
    const char* name;                  /* NUL 结尾张量名（归 Q1_Gguf 所有） */
    uint32_t type;                     /* Q1_GgufType 枚举值 */
    uint32_t rank;                     /* 维度数 1..Q1_GGUF_MAX_DIMS */
    uint64_t dims[Q1_GGUF_MAX_DIMS];   /* GGUF 约定：dims[0] 为最快变化维（如 [in, out]） */
    uint64_t offset;                   /* 张量数据在文件内的绝对字节偏移（打开时已完成越界校验） */
    size_t bytes;                      /* 已注册格式的张量字节长度；未注册格式在打开时记为 0，读取时返回 Q1_ENOTSUP */
} Q1_GgufTensor;

/* ---------------- 生命周期 ---------------- */

Q1_Status Q1_GgufOpen(const char* path, Q1_Gguf** out_gguf);
void Q1_GgufClose(Q1_Gguf* gguf);

/* ---------------- 元数据按需查询 ---------------- */

int Q1_GgufHasKey(const Q1_Gguf* gguf, const char* key);

/* 读取整数型元数据（自动兼容 GGUF 内的 U8/I8/U16/I16/U32/I32/U64/I64/BOOL）。 */
Q1_Status Q1_GgufGetU32(const Q1_Gguf* gguf, const char* key, uint32_t* out_val);
Q1_Status Q1_GgufGetU64(const Q1_Gguf* gguf, const char* key, uint64_t* out_val);

/* 读取浮点型元数据（自动兼容 F32/F64）。 */
Q1_Status Q1_GgufGetF32(const Q1_Gguf* gguf, const char* key, float* out_val);

/* 读取单个字符串元数据（返回归 Q1_Gguf 所有的 NUL 结尾字符串指针）。 */
Q1_Status Q1_GgufGetStr(const Q1_Gguf* gguf, const char* key, const char** out_cstr);

/* 读取数组型元数据（供分词器词表、merges、token_type 等批量读取）。 */
Q1_Status Q1_GgufGetStrArray(const Q1_Gguf* gguf, const char* key,
                             const Q1_GgufStr** out_items, size_t* out_count);
Q1_Status Q1_GgufGetU32Array(const Q1_Gguf* gguf, const char* key,
                             const uint32_t** out_items, size_t* out_count);

/* ---------------- 张量定位与流式读取 ---------------- */

size_t Q1_GgufTensorCount(const Q1_Gguf* gguf);
const Q1_GgufTensor* Q1_GgufTensorAt(const Q1_Gguf* gguf, size_t index);
const Q1_GgufTensor* Q1_GgufFindTensor(const Q1_Gguf* gguf, const char* name);

/*
 * 将完整张量原始字节流式读入调用方提供的缓冲区（buf_bytes 必须 >= tensor->bytes）。
 * 底层使用无状态定址读取（pread），适合复用临时 scratch 缓冲逐张量加载。
 */
Q1_Status Q1_GgufReadTensor(const Q1_Gguf* gguf, const Q1_GgufTensor* tensor,
                            void* dst, size_t buf_bytes);

/*
 * 按字节区间流式读取张量切片（byte_offset + bytes 不得超过 tensor->bytes）。
 * 适合大张量按行或按 Tile 分块读取。
 */
Q1_Status Q1_GgufReadTensorRange(const Q1_Gguf* gguf, const Q1_GgufTensor* tensor,
                                 uint64_t byte_offset, void* dst, size_t bytes);

/*
 * 流式读取一维/多维浮点权重张量（自动支持 F32 / F16 / BF16 源格式并转为连续 FP32 数组）。
 * 校验元素总数严格等于 expected_elems；返回的数组由调用者负责 free()。
 * 常用于加载 RMSNorm 权重或偏置向量。
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 4, 5)))
#endif
Q1_Status Q1_GgufReadF32Tensor(const Q1_Gguf* gguf, float** out_values,
                               size_t expected_elems, const char* name_fmt, ...);

#ifdef __cplusplus
}
#endif

#endif /* Q1_GGUF_H */
