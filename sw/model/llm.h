#ifndef Q1_LLM_H
#define Q1_LLM_H

/*
 * llm.h —— 面向自回归大语言模型推理包的统一任务接口（对应 Q1_TASK_LLM）。
 *
 * 适用于 Qwen3 / Llama / Gemma 等所有自回归 LLM 推理包：
 * - 纯软件平台包（required_hw_id == Q1_HW_ID_SOFT）允许 drv == NULL；
 *   硬件平台包由宿主注入打开后的 (Q1_Driver, const Q1_DrvOps*)，推理包不绑定具体传输层；
 * - 同时提供高层流式生成 generate() 与底层步进 forward(tokens -> logits)，
 *   既方便 CLI 一键运行，也方便对拍不同平台推理包（如 soft vs q1v3 / q1v4）的原始 logits 精度。
 */

#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q1_llm_ctx* Q1_LlmCtx;

typedef struct {
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t ffn_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t train_ctx_len;
    uint32_t max_seq_len;
    uint32_t max_batch_len;
    Q1_DType compute_dtype;
} Q1_LlmConfig;

typedef struct {
    uint32_t max_seq_len;
    uint32_t max_batch_len;
    Q1_DType compute_dtype;
    int      enable_stats;
} Q1_LlmOptions;

static inline void Q1_LlmOptionsInit(Q1_LlmOptions* opts) {
    if (!opts)
        return;
    opts->max_seq_len   = 1024u;
    opts->max_batch_len = 0u;
    opts->compute_dtype = Q1_DTYPE_BF16;
    opts->enable_stats  = 1;
}

typedef struct {
    uint32_t max_new_tokens;
    int      use_chat_template;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    float    repeat_penalty;
    uint32_t repeat_last_n;
    uint64_t seed;
} Q1_LlmGenParams;

static inline void Q1_LlmGenParamsInit(Q1_LlmGenParams* params) {
    if (!params)
        return;
    params->max_new_tokens    = 64u;
    params->use_chat_template = 0;
    params->temperature       = 0.0f;
    params->top_p             = 0.9f;
    params->top_k             = 40u;
    params->repeat_penalty    = 1.1f;
    params->repeat_last_n     = 64u;
    params->seed              = 42ull;
}

/* 平台中性的 LLM 阶段耗时与执行统计。 */
typedef struct {
    uint64_t load_ns;
    uint64_t prefill_tokens;
    uint64_t decode_tokens;
    uint64_t prefill_ns;
    uint64_t decode_ns;

    uint64_t linear_ns;    /* 线性投影 / MatMul（含融合后处理）耗时 */
    uint64_t norm_rope_ns; /* RMSNorm + QK-Norm + RoPE 耗时 */
    uint64_t attn_ns;      /* KV-Cache 与 GQA Attention 耗时 */
    uint64_t embed_ns;     /* Token Embedding 查表耗时 */

    Q1_Perf  perf;
} Q1_LlmStats;

typedef int (*Q1_LlmTokenCallback)(int32_t token_id,
                                   const char* piece_bytes,
                                   size_t piece_len,
                                   void* user_data);

typedef struct {
    /* 打开模型；纯软件平台包忽略 drv/drv_ops，硬件平台包须传入有效句柄与虚表。 */
    Q1_Status   (*open)(Q1_Driver drv, const Q1_DrvOps* drv_ops,
                        const char* model_path, const Q1_LlmOptions* opts,
                        Q1_LlmCtx* out_ctx);
    void        (*close)(Q1_LlmCtx ctx);

    void        (*get_config)(const Q1_LlmCtx ctx, Q1_LlmConfig* out_cfg);
    uint32_t    (*pos)(const Q1_LlmCtx ctx);
    void        (*reset)(Q1_LlmCtx ctx);
    Q1_Status   (*truncate)(Q1_LlmCtx ctx, uint32_t pos);

    /* 底层数值步进：追加入 tokens[0..n_tokens-1]，可选写出末位 token 的 float[vocab_size] logits。 */
    Q1_Status   (*forward)(Q1_LlmCtx ctx, const int32_t* tokens, uint32_t n_tokens, float* out_logits);

    /* 分词与高层流式生成。 */
    Q1_Status   (*tokenize)(const Q1_LlmCtx ctx, const char* text, int parse_special,
                            int32_t* out_ids, uint32_t capacity, uint32_t* out_count);
    Q1_Status   (*token_bytes)(const Q1_LlmCtx ctx, int32_t token_id,
                               const char** out_bytes, size_t* out_len);
    int         (*is_eog)(const Q1_LlmCtx ctx, int32_t token_id);
    Q1_Status   (*generate)(Q1_LlmCtx ctx, const char* prompt, const Q1_LlmGenParams* params,
                            Q1_LlmTokenCallback on_token, void* user_data, uint32_t* out_generated);

    /* 性能剖析与错误信息。 */
    Q1_Status   (*get_stats)(const Q1_LlmCtx ctx, Q1_LlmStats* out_stats);
    void        (*reset_stats)(Q1_LlmCtx ctx);
    const char* (*last_error)(void);
} Q1_LlmOps;

#ifdef __cplusplus
}
#endif

#endif /* Q1_LLM_H */
