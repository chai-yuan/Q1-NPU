#ifndef Q1_FORMAT_H
#define Q1_FORMAT_H

/*
 * q1-format.h —— 全栈共享的 GGUF 张量格式 Trait 表与行反量化工具。
 *
 * 设计定位：
 * 1. 单一事实来源：集中登记 Q1-NPU 识别的所有 GGUF 张量格式（浮点与分组量化），
 *    供 util/q1-gguf 计算张量字节数、各软/硬件推理包校验白名单及反量化 Embedding/控制张量；
 * 2. 极轻、全平台共享：不包含任何软件 MatMul 算子或硬件指令/寄存器细节，
 *    硬件推理包（*_q1v3.so / *_q1v4.so）可直接链接而零软件算子冗余。
 */

#include "q1-gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 单个 GGUF 张量格式的静态规格描述。 */
typedef struct {
    uint32_t    type;        /* Q1_GgufType 枚举值 */
    const char* name;        /* 稳定格式名称，如 "F32" / "BF16" / "Q1_0" / "Q4_0" / "PTQ1_0" */
    uint32_t    group_size;  /* 每组元素数（标量浮点为 1，Q4_0/MXFP4/Q8_0 为 32，Q1_0/PTQ1_0 为 128，TQ1_0 为 256） */
    uint32_t    block_bytes; /* 单组/单元素占用字节数 */
    int         is_quant;    /* 0=标量浮点，1=分组量化 */
} Q1_FormatInfo;

/* 按 GGUF 类型编号查询格式规格；未登记返回 NULL。 */
const Q1_FormatInfo* Q1_FormatFind(uint32_t gguf_type);

/* 返回格式稳定名称；未登记返回 "UNKNOWN"。 */
const char* Q1_FormatName(uint32_t gguf_type);

/* 计算单行 cols 个元素在该格式下占用的原始字节数（校验 group_size 对齐与溢出）。 */
Q1_Status Q1_FormatRowBytes(uint32_t gguf_type, uint64_t cols, size_t* out_bytes);

/* 计算多维张量在该格式下占用的总字节数（GGUF 约定 dims[0] 为最快变化维）。 */
Q1_Status Q1_FormatTensorBytes(uint32_t gguf_type, const uint64_t* dims, uint32_t rank, size_t* out_bytes);

/* 将单行原始数据反量化为连续 FP32（用于 Embedding 查表、精度对拍与通用解码）。 */
Q1_Status Q1_FormatDequantRow(uint32_t gguf_type, const void* src, float* dst, uint32_t cols);

#ifdef __cplusplus
}
#endif

#endif /* Q1_FORMAT_H */
