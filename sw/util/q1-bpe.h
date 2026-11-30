#ifndef Q1_BPE_H
#define Q1_BPE_H

/*
 * q1-bpe.h —— 独立的 Byte-Level BPE 分词器积木。
 *
 * 从 Q1_Gguf 的 tokenizer.ggml.* 元数据构建，内部自持紧凑词表拷贝，
 * 创建完成后不依赖 Q1_Gguf 的存活期。
 */

#include "q1-gguf.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q1_bpe Q1_Bpe;

Q1_Status Q1_BpeCreate(const Q1_Gguf* gguf, Q1_Bpe** out_bpe);
void Q1_BpeDestroy(Q1_Bpe* bpe);

uint32_t Q1_BpeVocabSize(const Q1_Bpe* bpe);
int32_t Q1_BpeBosId(const Q1_Bpe* bpe); /* 未声明时返回 -1 */
int32_t Q1_BpeEosId(const Q1_Bpe* bpe); /* 未声明时返回 -1 */
int Q1_BpeIsEog(const Q1_Bpe* bpe, int32_t token_id);

/*
 * 将 UTF-8 文本编码为 token ID 序列。
 * - parse_special != 0 时识别 <|im_start|>、<|im_end|> 等特殊控制 token 字面量。
 * - 无论容量是否足够，*out_count 均写入实际所需的 token 总数；
 *   若 capacity < *out_count（允许 ids == NULL 且 capacity == 0 做长度探测），返回 Q1_EINVAL。
 */
Q1_Status Q1_BpeEncode(const Q1_Bpe* bpe, const char* text, int parse_special,
                       int32_t* out_ids, uint32_t capacity, uint32_t* out_count);

/*
 * 获取单个 token 解码后的原始 UTF-8 字节片段（归 Q1_Bpe 所有，无需释放）。
 * 注意：多字节字符可能跨多个 token，流式打印时直接按字节写出即可。
 */
Q1_Status Q1_BpeDecodeToken(const Q1_Bpe* bpe, int32_t token_id,
                            const char** out_bytes, size_t* out_len);

#ifdef __cplusplus
}
#endif

#endif /* Q1_BPE_H */
