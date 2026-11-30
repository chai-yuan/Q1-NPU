#ifndef Q1_GGUF_H
#define Q1_GGUF_H

/*
 * q1-gguf.h —— 通用、零模型耦合的只读 GGUF v3 映射读取器积木。
 *
 * 设计原则：
 * 1. 绝不硬编码任何具体模型（如 qwen3.* / mlp.*）的超参数字段；模型层按 key 按需查询。
 * 2. 基于 mmap 只读映射，Q1_GgufTensor.data 直接指向映射内存首地址（天然对齐，零拷贝），
 *    可直接传给 Q1_WeightCreate 或在主机侧按行读取（如词表 Embedding 按需查表）。
 */

#include "../accel/q1-driver.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q1_GGUF_MAX_DIMS 4u

typedef struct q1_gguf Q1_Gguf;

/* 常用 GGML 张量元素编码编号。 */
typedef enum {
    Q1_GGUF_TYPE_F32  = 0,
    Q1_GGUF_TYPE_F16  = 1,
    Q1_GGUF_TYPE_BF16 = 30,
    Q1_GGUF_TYPE_Q1_0 = 41
} Q1_GgufType;

/* 指向 mmap 区域内的原始字节串（不保证 NUL 结尾，供分词器词表等大数组零拷贝读取）。 */
typedef struct {
    const char* data;
    uint32_t len;
} Q1_GgufStr;

typedef struct {
    const char* name;                  /* NUL 结尾张量名（归 Q1_Gguf 所有） */
    uint32_t type;                     /* Q1_GgufType 枚举值 */
    uint32_t rank;                     /* 维度数 1..Q1_GGUF_MAX_DIMS */
    uint64_t dims[Q1_GGUF_MAX_DIMS];   /* GGUF 约定：dims[0] 为最快变化维（如 [in, out]） */
    const void* data;                  /* 直接指向 mmap 区域内的张量数据首地址 */
    size_t bytes;                      /* 张量字节长度（打开时已完成越界校验） */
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

/* 读取数组型元数据（供分词器词表、merges、token_type 等批量零拷贝提取）。 */
Q1_Status Q1_GgufGetStrArray(const Q1_Gguf* gguf, const char* key,
                             const Q1_GgufStr** out_items, size_t* out_count);
Q1_Status Q1_GgufGetU32Array(const Q1_Gguf* gguf, const char* key,
                             const uint32_t** out_items, size_t* out_count);

/* ---------------- 张量定位与辅助读取 ---------------- */

const Q1_GgufTensor* Q1_GgufFindTensor(const Q1_Gguf* gguf, const char* name);

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
const Q1_GgufTensor* Q1_GgufFindTensorFmt(const Q1_Gguf* gguf, const char* fmt, ...);

/*
 * 读取一维/多维浮点权重张量（自动支持 F32 / F16 / BF16 源格式并转为连续 FP32 数组）。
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
