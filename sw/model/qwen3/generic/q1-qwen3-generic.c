/*
 * q1-qwen3-generic.c —— 基于 accel/ 自动路由层的 Qwen3 通用推理包 (.so / .a)。
 *
 * 特点：
 * - required_hw_id = Q1_HW_ID_ANY，同一份 .so 兼容 soft、hw/v2（以及未来 hw/v3）；
 * - 通过宿主注入的 (drv, drv_ops) 调用 Q1_DeviceOpen，不绑定任何底层传输实现；
 * - 既适合首次上手快速跑通，也作为后续手调专属推理包 (q1v2 / q1v3) 的精度参考基线。
 */

#include "../../llm.h"
#include "../common/q1-qwen3.h"

#include <stdlib.h>

struct q1_llm_ctx {
    Q1_Device dev;
    Q1_Qwen3* model;
};

static Q1_Status generic_open(Q1_Driver drv, const Q1_DrvOps* drv_ops,
                              const char* model_path, const Q1_LlmOptions* opts,
                              Q1_LlmCtx* out_ctx) {
    if (!out_ctx)
        return Q1_EINVAL;
    *out_ctx = NULL;

    Q1_Device dev = NULL;
    Q1_Status st = Q1_DeviceOpen(drv, drv_ops, &dev);
    if (st != Q1_OK)
        return st;

    Q1_Qwen3Options qopts;
    Q1_Qwen3OptionsInit(&qopts);
    if (opts) {
        qopts.max_seq_len   = opts->max_seq_len;
        qopts.max_batch_len = opts->max_batch_len;
        qopts.compute_dtype = opts->compute_dtype;
        qopts.enable_stats  = opts->enable_stats;
    }

    Q1_Qwen3* model = NULL;
    st = Q1_Qwen3Open(dev, model_path, &qopts, &model);
    if (st != Q1_OK) {
        Q1_DeviceClose(dev);
        return st;
    }

    struct q1_llm_ctx* ctx = calloc(1, sizeof *ctx);
    if (!ctx) {
        Q1_Qwen3Close(model);
        Q1_DeviceClose(dev);
        return Q1_ENOMEM;
    }
    ctx->dev   = dev;
    ctx->model = model;
    *out_ctx   = ctx;
    return Q1_OK;
}

static void generic_close(Q1_LlmCtx ctx) {
    if (!ctx)
        return;
    Q1_Qwen3Close(ctx->model);
    Q1_DeviceClose(ctx->dev);
    free(ctx);
}

static void generic_get_config(const Q1_LlmCtx ctx, Q1_LlmConfig* out_cfg) {
    if (!ctx || !out_cfg)
        return;
    Q1_Qwen3Config c;
    Q1_Qwen3GetConfig(ctx->model, &c);
    out_cfg->n_layers      = c.n_layers;
    out_cfg->hidden_size   = c.hidden_size;
    out_cfg->ffn_size      = c.ffn_size;
    out_cfg->n_heads       = c.n_heads;
    out_cfg->n_kv_heads    = c.n_kv_heads;
    out_cfg->head_dim      = c.head_dim;
    out_cfg->vocab_size    = c.vocab_size;
    out_cfg->train_ctx_len = c.train_ctx_len;
    out_cfg->max_seq_len   = c.max_seq_len;
    out_cfg->max_batch_len = c.max_batch_len;
    out_cfg->compute_dtype = c.compute_dtype;
}

static uint32_t generic_pos(const Q1_LlmCtx ctx) {
    return ctx ? Q1_Qwen3Pos(ctx->model) : 0u;
}

static void generic_reset(Q1_LlmCtx ctx) {
    if (ctx)
        Q1_Qwen3Reset(ctx->model);
}

static Q1_Status generic_truncate(Q1_LlmCtx ctx, uint32_t pos) {
    return ctx ? Q1_Qwen3Truncate(ctx->model, pos) : Q1_EINVAL;
}

static Q1_Status generic_forward(Q1_LlmCtx ctx, const int32_t* tokens,
                                 uint32_t n_tokens, float* out_logits) {
    return ctx ? Q1_Qwen3Forward(ctx->model, tokens, n_tokens, out_logits) : Q1_EINVAL;
}

static Q1_Status generic_tokenize(const Q1_LlmCtx ctx, const char* text, int parse_special,
                                  int32_t* out_ids, uint32_t capacity, uint32_t* out_count) {
    return ctx ? Q1_Qwen3Tokenize(ctx->model, text, parse_special, out_ids, capacity, out_count)
               : Q1_EINVAL;
}

static Q1_Status generic_token_bytes(const Q1_LlmCtx ctx, int32_t token_id,
                                     const char** out_bytes, size_t* out_len) {
    return ctx ? Q1_Qwen3TokenBytes(ctx->model, token_id, out_bytes, out_len) : Q1_EINVAL;
}

static int generic_is_eog(const Q1_LlmCtx ctx, int32_t token_id) {
    return ctx ? Q1_Qwen3IsEog(ctx->model, token_id) : 0;
}

static Q1_Status generic_generate(Q1_LlmCtx ctx, const char* prompt, const Q1_LlmGenParams* params,
                                  Q1_LlmTokenCallback on_token, void* user_data,
                                  uint32_t* out_generated) {
    if (!ctx)
        return Q1_EINVAL;
    Q1_Qwen3GenParams gp;
    Q1_Qwen3GenParamsInit(&gp);
    if (params) {
        gp.max_new_tokens    = params->max_new_tokens;
        gp.use_chat_template = params->use_chat_template;
        gp.temperature       = params->temperature;
        gp.top_p             = params->top_p;
        gp.top_k             = params->top_k;
        gp.repeat_penalty    = params->repeat_penalty;
        gp.repeat_last_n     = params->repeat_last_n;
        gp.seed              = params->seed;
    }
    return Q1_Qwen3Generate(ctx->model, prompt, &gp, on_token, user_data, out_generated);
}

static Q1_Status generic_get_stats(const Q1_LlmCtx ctx, Q1_LlmStats* out_stats) {
    if (!ctx || !out_stats)
        return Q1_EINVAL;
    Q1_Qwen3Stats s;
    Q1_Status st = Q1_Qwen3GetStats(ctx->model, &s);
    if (st != Q1_OK)
        return st;
    out_stats->load_ns          = s.load_ns;
    out_stats->prefill_tokens   = s.prefill_tokens;
    out_stats->decode_tokens    = s.decode_tokens;
    out_stats->prefill_ns       = s.prefill_ns;
    out_stats->decode_ns        = s.decode_ns;
    out_stats->npu_matmul_ns    = s.npu_matmul_ns;
    out_stats->cpu_norm_rope_ns = s.cpu_norm_rope_ns;
    out_stats->cpu_attn_ns      = s.cpu_attn_ns;
    out_stats->cpu_embed_ns     = s.cpu_embed_ns;
    out_stats->accel            = s.accel;
    return Q1_OK;
}

static void generic_reset_stats(Q1_LlmCtx ctx) {
    if (ctx)
        Q1_Qwen3ResetStats(ctx->model);
}

static const char* generic_last_error(void) {
    return Q1_Qwen3LastError();
}

static const Q1_LlmOps g_qwen3_generic_llm_ops = {
    .open        = generic_open,
    .close       = generic_close,
    .get_config  = generic_get_config,
    .pos         = generic_pos,
    .reset       = generic_reset,
    .truncate    = generic_truncate,
    .forward     = generic_forward,
    .tokenize    = generic_tokenize,
    .token_bytes = generic_token_bytes,
    .is_eog      = generic_is_eog,
    .generate    = generic_generate,
    .get_stats   = generic_get_stats,
    .reset_stats = generic_reset_stats,
    .last_error  = generic_last_error
};

static const Q1_ModelPkg g_qwen3_generic_pkg = {
    .abi_version    = Q1_MODEL_ABI_VERSION,
    .task_kind      = Q1_TASK_LLM,
    .pkg_name       = "qwen3_generic",
    .model_family   = "qwen3",
    .required_hw_id = Q1_HW_ID_ANY,
    .ops            = &g_qwen3_generic_llm_ops
};

const Q1_ModelPkg* q1_model_pkg_get(void) {
    return &g_qwen3_generic_pkg;
}
