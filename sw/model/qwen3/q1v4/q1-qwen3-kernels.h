#ifndef Q1_QWEN3_V4_KERNELS_H
#define Q1_QWEN3_V4_KERNELS_H

#include "../../../isa/v4/q1-v4-linear.h"
#include "../../llm.h"

/* 专用流：HD=128，每头一个 G128 块。每一段由 LOAD 启动，最后的 STORE
 * （或仅输出 Act 时的 VPU）传递依赖到下一段的 LOAD。 */
void qwen3_v4_after_store(Q1_V4CmdBuf* cb);
void qwen3_v4_after_vpu(Q1_V4CmdBuf* cb);
Q1_Status qwen3_v4_program(Q1_V4LinearCtx* lin);

void qwen3_v4_norm(Q1_V4CmdBuf* cb, uint32_t x, uint32_t weight, uint32_t cols, uint32_t rows, float eps, int resident,
                   uint32_t out, uint32_t stride);
void qwen3_v4_qk(Q1_V4CmdBuf* cb, uint32_t x, uint32_t weight, uint32_t rope, uint32_t heads, uint32_t rows, float eps);

typedef struct {
    Q1_DrvMem kv;
    Q1_DrvMem scratch;
    size_t group_bytes;
    size_t layer_bytes;
    uint32_t capacity;
    uint32_t first_len;
    Q1_V4CmdBuf cmd;
} Qwen3V4Attention;

Q1_Status qwen3_v4_attn_init(Qwen3V4Attention* a, Q1_V4LinearCtx* lin, const Q1_LlmConfig* cfg,
                             uint32_t first_len, char* error, size_t error_size);
void qwen3_v4_attn_free(Qwen3V4Attention* a, Q1_V4LinearCtx* lin);

/* K/V 指向新增 BF16 行。仅在 pos+1==first_len 时指向从 0 开始的前缀和新增行。 */
Q1_Status qwen3_v4_attn_run(Qwen3V4Attention* a, Q1_V4LinearCtx* lin, const Q1_LlmConfig* cfg, uint32_t layer,
                            uint32_t pos, uint32_t rows, const uint16_t* q, const uint16_t* k, const uint16_t* v,
                            Q1_DrvMem ws, size_t out, size_t stride, Q1_Perf* perf);

#endif
