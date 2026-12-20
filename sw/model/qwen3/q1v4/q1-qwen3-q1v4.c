/*
 * q1-qwen3-q1v4.c —— 面向 Q1-NPU hw/v4 的 Qwen3 硬件推理包 (q1_qwen3_q1v4.so)。
 *
 * 设计特点：
 * 1. 所有线性层（权重上传/自动 CPU 回退、常驻 SiLU PWL + VPU 微码、四队列流式发射、
 *    Decode 预编译 Plan、NPU/CPU 性能归因）完全复用共用件 isa/v4/q1-v4-linear.h；
 * 2. Q1_0 / HD128 使用组合指令流、专用 VPU 微码与增量 KV8；不满足条件时
 *    仍支持按投影回退、CPU BF16 KV 与 FP32 Attention。
 */

#define _POSIX_C_SOURCE 200809L

#include "../../llm.h"
#include "../../../isa/v4/q1-v4-linear.h"
#include "../../../util/q1-bpe.h"
#include "../../../util/q1-format.h"
#include "../../../util/q1-fp.h"
#include "../../../util/q1-gguf.h"
#include "q1-qwen3-kernels.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define QWEN3_MAX_LAYERS 128u
#define QWEN3_MAX_HEADS  256u
#define QWEN3_MAX_VOCAB  (1u << 20)
#define QWEN3_PI         3.14159265358979323846

static _Thread_local char g_v4_err[256];

static Q1_Status set_err(Q1_Status st, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_v4_err, sizeof g_v4_err, fmt, ap);
    va_end(ap);
    return st;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0u;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

typedef struct {
    float* attn_norm;
    float* ffn_norm;
    float* q_norm;
    float* k_norm;

    Q1_V4LinearWeight wq, wk, wv, wo;
    Q1_V4LinearWeight w_gate, w_up, w_down;

    /* Decode (M=1) 预编译指令流（回退 CPU 的权重自动为空对象） */
    Q1_V4LinearPlan plan_q;
    Q1_V4LinearPlan plan_k;
    Q1_V4LinearPlan plan_v;
    Q1_V4LinearPlan plan_wo;
    Q1_V4LinearPlan plan_gate;
    Q1_V4LinearPlan plan_up;
    Q1_V4LinearPlan plan_down;
    Q1_V4LinearPlan qkv_stream[2]; /* Decode / 满 Prefill 块 */
    Q1_V4LinearPlan ffn_stream[2];
    Q1_V4LinearPlan batch_wo, batch_down;
    size_t          off_weights;
    size_t          kv_offset; /* 主机 BF16 缓存起点（元素） */
} Qwen3V4Layer;

struct q1_llm_ctx {
    Q1_V4LinearCtx   lin;
    Q1_Driver        drv;
    const Q1_DrvOps* dops;
    Q1_Bpe*          bpe;

    Q1_LlmConfig cfg;
    int          enable_stats;
    uint32_t     kv_dim;
    uint32_t     vocab_padded;
    uint32_t     ws_rows; /* 偶数对齐，供 Prefill dual_row 安全补齐 */
    float        eps;
    float        rope_base;
    float        rope_freq_scale;
    float        rope_mscale;
    int32_t      rope_corr0;
    int32_t      rope_corr1;
    int          rope_yarn;

    /* Token Embedding + Final Norm + lm_head */
    uint32_t          emb_type;
    size_t            emb_row_bytes;
    uint8_t*          emb_raw;
    float*            final_norm;
    Q1_V4LinearWeight lm_head;
    Q1_V4LinearPlan   plan_lm_head;
    Qwen3V4Layer*     layers;
    int               fused;
    int               vpu_norm;
    Qwen3V4Attention  attn;
    Q1_V4CmdBuf       stream;

    /* 单一零拷贝设备工作区 Arena（16 B 行步长、64 B 分区对齐） */
    Q1_DrvMem ws;
    uint32_t  ws_phy;
    size_t    stride_c_bf16;
    size_t    stride_kv_bf16;
    size_t    stride_ff_bf16;
    size_t    stride_v_bf16;
    size_t    stride_c_act;
    size_t    stride_ff_act;

    size_t off_x;
    size_t off_tmp;
    size_t off_norm_bf16; /* CPU 回退或多格式混用时缓存 BF16 Norm / Attention 输出 */
    size_t off_norm_act;
    size_t off_q;
    size_t off_k;
    size_t off_v;
    size_t off_attn_act;
    size_t off_gate;
    size_t off_up_bf16;
    size_t off_up_act;
    size_t off_logits;
    size_t off_rope;

    /* CPU 侧临时缓冲、BF16 KV Cache 与 RoPE 表 */
    float*    row_f32_scratch;
    uint16_t* k_cache;
    uint16_t* v_cache;
    float*    rope_cos;
    float*    rope_sin;
    float*    attn_scores;
    float*    sample_logits;

    uint32_t    pos;
    Q1_LlmStats stats;
};

/* ---------------- 线性层调用描述符构造与加载辅助 ---------------- */

static Q1_Status load_layer_weight(struct q1_llm_ctx* ctx, const Q1_Gguf* gguf,
                                   Q1_V4LinearWeight* out_w, uint32_t in_k, uint32_t out_n,
                                   const char* fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);

    Q1_Status st = q1_v4_linear_load_gguf(&ctx->lin, gguf, name, in_k, out_n, NULL, out_w);
    if (st != Q1_OK)
        return set_err(st, "load weight '%s' (%u->%u) failed: %s", name, in_k, out_n, Q1_StatusString(st));
    return Q1_OK;
}

static Q1_V4LinearCall make_call(struct q1_llm_ctx* ctx, uint32_t rows, Q1_V4PostOp post,
                                 size_t in_act_off, size_t in_act_stride,
                                 const void* in_cpu, Q1_DType in_dt, size_t in_cpu_stride,
                                 size_t out_bf16_off, size_t out_bf16_stride,
                                 void* out_cpu, Q1_DType out_dt, size_t out_cpu_stride,
                                 size_t aux_off, size_t aux_stride) {
    uint8_t* ws_cpu = (uint8_t*)ctx->dops->mem_ptr(ctx->ws);
    Q1_V4LinearCall c;
    memset(&c, 0, sizeof c);
    c.rows            = rows;
    c.post_op         = post;
    c.in_act_phy      = ctx->ws_phy + (uint32_t)in_act_off;
    c.in_act_stride   = (uint32_t)in_act_stride;
    c.out_bf16_phy    = ctx->ws_phy + (uint32_t)out_bf16_off;
    c.out_bf16_stride = (uint32_t)out_bf16_stride;
    c.in_cpu          = in_cpu;
    c.in_dt           = in_dt;
    c.in_cpu_stride   = in_cpu_stride;
    c.out_cpu         = out_cpu;
    c.out_dt          = out_dt;
    c.out_cpu_stride  = out_cpu_stride;
    if (post == Q1_V4_POST_ADD || post == Q1_V4_POST_MUL) {
        c.aux_bf16_phy    = ctx->ws_phy + (uint32_t)aux_off;
        c.aux_bf16_stride = (uint32_t)aux_stride;
        c.aux_cpu         = ws_cpu + aux_off;
        c.aux_cpu_stride  = aux_stride;
    }
    return c;
}

static Q1_Status run_linear(struct q1_llm_ctx* ctx, const Q1_V4LinearWeight* w,
                            const Q1_V4LinearPlan* plan, const Q1_V4LinearCall* call,
                            const char* tag) {
    Q1_Status st = q1_v4_linear_run(&ctx->lin, w, plan, call,
                                    ctx->enable_stats ? &ctx->stats.perf : NULL);
    if (st != Q1_OK) {
        return set_err(st, "linear '%s' failed (%s, hw_err=0x%x)",
                       tag, Q1_StatusString(st), ctx->dops->last_error(ctx->drv));
    }
    return Q1_OK;
}

/* ---------------- CPU 侧算子（Embedding / Norm / RoPE / Attention） ---------------- */

static void embed_tokens(struct q1_llm_ctx* ctx, const int32_t* tokens, uint32_t rows, uint8_t* dst_base) {
    uint32_t C = ctx->cfg.hidden_size;
    float* tmp = ctx->row_f32_scratch;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint8_t* src_row = ctx->emb_raw + (size_t)(uint32_t)tokens[r] * ctx->emb_row_bytes;
        (void)Q1_FormatDequantRow(ctx->emb_type, src_row, tmp, C);
        uint16_t* dst = (uint16_t*)(dst_base + (size_t)r * ctx->stride_c_bf16);
        for (uint32_t i = 0u; i < C; i++)
            dst[i] = q1_f32_to_bf16(tmp[i]);
    }
    if (rows > 1u && (rows & 1u) != 0u)
        memset(dst_base + (size_t)rows * ctx->stride_c_bf16, 0, ctx->stride_c_bf16);
}

/* BF16 逐元素转换内联，便于编译器向量化 CPU 短序列路径。 */
static inline float expand_bf16(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static void rmsnorm_prepare_inputs(struct q1_llm_ctx* ctx,
                                   const uint8_t* src_bf16_base, size_t src_stride,
                                   uint8_t* dst_bf16_base, size_t dst_bf16_stride,
                                   uint8_t* dst_act_base, size_t dst_act_stride,
                                   const float* weight, const Q1_V4ActSpec* act_spec,
                                   uint32_t rows, uint32_t cols) {
    float* tmp = ctx->row_f32_scratch;
    for (uint32_t r = 0u; r < rows; r++) {
        const uint16_t* x = (const uint16_t*)(src_bf16_base + (size_t)r * src_stride);
        float sum = 0.0f;
        for (uint32_t i = 0u; i < cols; i++) {
            float v = expand_bf16(x[i]);
            tmp[i] = v;
            sum += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sum / (float)cols + ctx->eps);
        for (uint32_t i = 0u; i < cols; i++)
            tmp[i] = tmp[i] * inv_rms * weight[i];
        if (dst_bf16_base) {
            uint16_t* dst = (uint16_t*)(dst_bf16_base + (size_t)r * dst_bf16_stride);
            for (uint32_t i = 0u; i < cols; i++)
                dst[i] = q1_f32_to_bf16(tmp[i]);
        }
        if (dst_act_base && act_spec) {
            (void)q1_v4_pack_act_rows(act_spec, tmp, Q1_DTYPE_F32, 0u,
                                      dst_act_base + (size_t)r * dst_act_stride,
                                      dst_act_stride, 1u, cols);
        }
    }
    if (rows > 1u && (rows & 1u) != 0u && dst_act_base && act_spec)
        memset(dst_act_base + (size_t)rows * dst_act_stride, 0, dst_act_stride);
}

static Q1_Status ensure_v4_act_packed(struct q1_llm_ctx* ctx,
                                      const Q1_V4ActSpec* want_spec,
                                      const Q1_V4ActSpec** cur_spec,
                                      const uint8_t* src_bf16_base, size_t src_bf16_stride,
                                      size_t dst_act_off, size_t dst_act_stride,
                                      uint32_t rows, uint32_t m_hw, uint32_t cols) {
    if (*cur_spec == want_spec)
        return Q1_OK;
    uint8_t* dst_act = (uint8_t*)ctx->dops->mem_ptr(ctx->ws) + dst_act_off;
    Q1_Status st = q1_v4_pack_act_rows(want_spec, src_bf16_base, Q1_DTYPE_BF16, src_bf16_stride,
                                       dst_act, dst_act_stride, rows, cols);
    if (st != Q1_OK)
        return set_err(st, "q1_v4_pack_act_rows failed: %s", Q1_StatusString(st));
    if (rows > 1u && (rows & 1u) != 0u)
        memset(dst_act + (size_t)rows * dst_act_stride, 0, dst_act_stride);
    st = ctx->dops->mem_sync(ctx->ws, dst_act_off, (size_t)m_hw * dst_act_stride, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) return set_err(st, "activation sync failed");
    *cur_spec = want_spec;
    return Q1_OK;
}

static void qk_norm_and_rope_bf16(uint8_t* vec_base, size_t row_stride,
                                  uint32_t rows, uint32_t n_heads, uint32_t head_dim,
                                  const float* head_norm, float eps,
                                  const float* rope_cos_tbl, const float* rope_sin_tbl,
                                  uint32_t start_pos) {
    uint32_t half = head_dim >> 1;
    for (uint32_t r = 0u; r < rows; r++) {
        uint16_t* row = (uint16_t*)(vec_base + (size_t)r * row_stride);
        const float* cos_p = rope_cos_tbl + (size_t)(start_pos + r) * half;
        const float* sin_p = rope_sin_tbl + (size_t)(start_pos + r) * half;

        for (uint32_t h = 0u; h < n_heads; h++) {
            uint16_t* hd = row + (size_t)h * head_dim;
            float sum = 0.0f;
            for (uint32_t i = 0u; i < head_dim; i++) {
                float v = expand_bf16(hd[i]);
                sum += v * v;
            }
            float inv_rms = 1.0f / sqrtf(sum / (float)head_dim + eps);
            for (uint32_t j = 0u; j < half; j++) {
                float a = expand_bf16(hd[j]) * inv_rms * head_norm[j];
                float b = expand_bf16(hd[j + half]) * inv_rms * head_norm[j + half];
                hd[j]        = q1_f32_to_bf16(a * cos_p[j] - b * sin_p[j]);
                hd[j + half] = q1_f32_to_bf16(a * sin_p[j] + b * cos_p[j]);
            }
        }
    }
}

static void append_bf16_cache(struct q1_llm_ctx* ctx, uint32_t layer_idx, uint32_t start_pos, uint32_t rows,
                              const uint8_t* k_base, const uint8_t* v_base) {
    size_t offset = ctx->layers[layer_idx].kv_offset + (size_t)start_pos * ctx->kv_dim;
    for (uint32_t r = 0; r < rows; r++, offset += ctx->kv_dim) {
        memcpy(ctx->k_cache + offset, k_base + r * ctx->stride_kv_bf16, ctx->kv_dim * 2);
        memcpy(ctx->v_cache + offset, v_base + r * ctx->stride_kv_bf16, ctx->kv_dim * 2);
    }
}

static void causal_gqa_attention_out(struct q1_llm_ctx* ctx, uint32_t layer_idx,
                                     uint32_t start_pos, uint32_t rows,
                                     const uint8_t* q_base,
                                     const uint8_t* k_base,
                                     const uint8_t* v_base,
                                     uint8_t* dst_bf16_base,
                                     uint8_t* dst_act_base,
                                     const Q1_V4ActSpec* act_spec) {
    uint32_t H      = ctx->cfg.n_heads;
    uint32_t Hk     = ctx->cfg.n_kv_heads;
    uint32_t HD     = ctx->cfg.head_dim;
    uint32_t kv_dim = ctx->kv_dim;
    uint32_t kv_mul = H / Hk;
    float scale     = 1.0f / sqrtf((float)HD);

    uint16_t* layer_k = ctx->k_cache + ctx->layers[layer_idx].kv_offset;
    uint16_t* layer_v = ctx->v_cache + ctx->layers[layer_idx].kv_offset;

    append_bf16_cache(ctx, layer_idx, start_pos, rows, k_base, v_base);

    float* scores  = ctx->attn_scores;
    float* tmp_row = ctx->row_f32_scratch;
    for (uint32_t r = 0u; r < rows; r++) {
        uint32_t cur_pos = start_pos + r;
        const uint16_t* q_row = (const uint16_t*)(q_base + (size_t)r * ctx->stride_c_bf16);

        for (uint32_t h = 0u; h < H; h++) {
            uint32_t kvh = h / kv_mul;
            float q_local[256];
            for (uint32_t i = 0u; i < HD; i++)
                q_local[i] = expand_bf16(q_row[(size_t)h * HD + i]);

            float max_score = -INFINITY;
            for (uint32_t t = 0u; t <= cur_pos; t++) {
                const uint16_t* k_vec = layer_k + (size_t)t * kv_dim + (size_t)kvh * HD;
                float dot = 0.0f;
                for (uint32_t i = 0u; i < HD; i++)
                    dot += q_local[i] * expand_bf16(k_vec[i]);
                float s = dot * scale;
                scores[t] = s;
                if (s > max_score)
                    max_score = s;
            }

            float sum_exp = 0.0f;
            for (uint32_t t = 0u; t <= cur_pos; t++) {
                float p = expf(scores[t] - max_score);
                scores[t] = p;
                sum_exp += p;
            }
            float inv_sum = 1.0f / sum_exp;

            float* out_h = tmp_row + (size_t)h * HD;
            memset(out_h, 0, (size_t)HD * sizeof(float));
            for (uint32_t t = 0u; t <= cur_pos; t++) {
                float prob = scores[t] * inv_sum;
                const uint16_t* v_vec = layer_v + (size_t)t * kv_dim + (size_t)kvh * HD;
                for (uint32_t i = 0u; i < HD; i++)
                    out_h[i] += prob * expand_bf16(v_vec[i]);
            }
        }

        if (dst_bf16_base) {
            uint16_t* dst = (uint16_t*)(dst_bf16_base + (size_t)r * ctx->stride_c_bf16);
            for (uint32_t i = 0u; i < ctx->cfg.hidden_size; i++)
                dst[i] = q1_f32_to_bf16(tmp_row[i]);
        }
        if (dst_act_base && act_spec) {
            (void)q1_v4_pack_act_rows(act_spec, tmp_row, Q1_DTYPE_F32, 0u,
                                      dst_act_base + (size_t)r * ctx->stride_c_act,
                                      ctx->stride_c_act, 1u, ctx->cfg.hidden_size);
        }
    }
    if (rows > 1u && (rows & 1u) != 0u && dst_act_base && act_spec)
        memset(dst_act_base + (size_t)rows * ctx->stride_c_act, 0, ctx->stride_c_act);
}

/* ---------------- RoPE 表初始化与 Decode 预编译 ---------------- */

static Q1_Status init_rope_tables(struct q1_llm_ctx* ctx) {
    uint32_t half    = ctx->cfg.head_dim >> 1;
    uint32_t max_seq = ctx->cfg.max_seq_len;
    ctx->rope_cos = malloc((size_t)max_seq * half * sizeof(float));
    ctx->rope_sin = malloc((size_t)max_seq * half * sizeof(float));
    if (!ctx->rope_cos || !ctx->rope_sin)
        return set_err(Q1_ENOMEM, "OOM for RoPE tables");

    for (uint32_t pos = 0u; pos < max_seq; pos++) {
        for (uint32_t j = 0u; j < half; j++) {
            float theta_extrap = (float)pos *
                                 powf(ctx->rope_base, -2.0f * (float)j / (float)ctx->cfg.head_dim);
            float theta = ctx->rope_freq_scale * theta_extrap;
            if (ctx->rope_yarn) {
                float span  = (float)(ctx->rope_corr1 - ctx->rope_corr0);
                float denom = span > 0.001f ? span : 0.001f;
                float y     = ((float)j - (float)ctx->rope_corr0) / denom;
                float ramp  = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
                theta = (ctx->rope_freq_scale * theta_extrap) * (1.0f - ramp) + theta_extrap * ramp;
            }
            ctx->rope_cos[(size_t)pos * half + j] = cosf(theta) * ctx->rope_mscale;
            ctx->rope_sin[(size_t)pos * half + j] = sinf(theta) * ctx->rope_mscale;
        }
    }
    return Q1_OK;
}

/* Norm 输入和 FFN 量化输出分别占用 Act0、Act1。 */
static int direct_down(const struct q1_llm_ctx* ctx, uint32_t rows) {
    uint32_t m = rows == 1 ? 1 : (rows + 1) & ~1u;
    return ctx->cfg.hidden_size / 128 <= Q1_V4_ACT_BLOCKS / m && ctx->cfg.ffn_size / 128 <= Q1_V4_ACT_BLOCKS / m;
}

/* 混合模式下，若 Act1 放不下整个 FFN，避免在 8 路 VPU 上逐块串行等待量化。 */
static int cpu_bridge(const struct q1_llm_ctx* ctx, uint32_t rows) {
    return !ctx->vpu_norm && !direct_down(ctx, rows);
}

static Q1_Status emit_projection(struct q1_llm_ctx* ctx, const Q1_V4LinearWeight* weight, uint32_t rows,
                                 Q1_V4PostOp post, Q1_V4LinearInput input, size_t in_off, size_t in_stride,
                                 Q1_V4LinearOutput output, size_t out_off, size_t out_stride, size_t aux,
                                 size_t aux_stride) {
    Q1_V4LinearCall c = make_call(ctx, rows, post, in_off, in_stride, NULL, Q1_DTYPE_BF16, 0, out_off, out_stride, NULL,
                                  Q1_DTYPE_BF16, 0, aux, aux_stride);
    return q1_v4_linear_emit(&ctx->lin, weight, &c, &ctx->stream, input, output);
}

static Q1_Status layer_stream(struct q1_llm_ctx* ctx, Qwen3V4Layer* b, uint32_t rows, int ffn,
                              Q1_V4LinearPlan* compile) {
    Q1_Perf* perf = ctx->enable_stats ? &ctx->stats.perf : NULL;
    const Q1_V4LinearPlan* plan = ffn ? b->ffn_stream : b->qkv_stream;
    if (!compile && (rows == 1 || rows == ctx->cfg.max_batch_len) && plan[rows != 1].valid) {
        Q1_V4LinearCall call = {.rows = rows};
        return q1_v4_linear_run(&ctx->lin, ffn ? &b->wo : &b->wq, &plan[rows != 1], &call, perf);
    }
    Q1_V4CmdBuf* cb = &ctx->stream;
    q1_v4_cmd_reset(cb);
    uint32_t m = rows == 1 ? 1 : (rows + 1) & ~1u;
    uint32_t c = ctx->cfg.hidden_size, f = ctx->cfg.ffn_size;
    uint32_t weights = ctx->ws_phy + (uint32_t)b->off_weights;
    int resident = m * (c / 128) <= Q1_V4_ACT_BLOCKS;
    Q1_V4LinearInput input = resident ? Q1_V4_IN_ACT0 : Q1_V4_IN_DDR;
    Q1_Status st;
    if (ffn && ctx->vpu_norm) {
        st = emit_projection(ctx, &b->wo, rows, Q1_V4_POST_ADD, Q1_V4_IN_DDR, ctx->off_attn_act, ctx->stride_c_act,
                             Q1_V4_OUT_BF16, ctx->off_tmp, ctx->stride_c_bf16, ctx->off_x, ctx->stride_c_bf16);
        if (st != Q1_OK)
            return st;
        qwen3_v4_after_store(cb);
    }
    if (ctx->vpu_norm)
        qwen3_v4_norm(cb, ctx->ws_phy + (uint32_t)(ffn ? ctx->off_tmp : ctx->off_x), weights + (ffn ? c * 2 : 0), c, m,
                      ctx->eps, resident, ctx->ws_phy + (uint32_t)ctx->off_norm_act, (uint32_t)ctx->stride_c_act);
    Q1_V4LinearInput first = ctx->vpu_norm ? input : Q1_V4_IN_DDR;
    uint64_t macs;
    if (!ffn) {
        const Q1_V4LinearWeight* proj[] = {&b->wq, &b->wk, &b->wv};
        const size_t dst[] = {ctx->off_q, ctx->off_k, ctx->off_v};
        for (unsigned i = 0; i < 3; i++) {
            st = emit_projection(ctx, proj[i], rows, Q1_V4_POST_NONE, i ? input : first, ctx->off_norm_act,
                                 ctx->stride_c_act, Q1_V4_OUT_BF16, dst[i],
                                 i ? ctx->stride_kv_bf16 : ctx->stride_c_bf16, 0, 0);
            if (st != Q1_OK)
                return st;
            if (i < 2 || ctx->vpu_norm)
                qwen3_v4_after_store(cb);
        }
        if (ctx->vpu_norm) {
            uint32_t rope = ctx->ws_phy + (uint32_t)ctx->off_rope;
            qwen3_v4_qk(cb, ctx->ws_phy + (uint32_t)ctx->off_q, weights + 4 * c, rope, ctx->cfg.n_heads, rows,
                        ctx->eps);
            qwen3_v4_qk(cb, ctx->ws_phy + (uint32_t)ctx->off_k, weights + 4 * c + 256, rope, ctx->cfg.n_kv_heads, rows,
                        ctx->eps);
        }
        macs = (uint64_t)rows * c * (c + 2 * ctx->kv_dim);
    } else {
        st = emit_projection(ctx, &b->w_gate, rows, Q1_V4_POST_SILU, first, ctx->off_norm_act, ctx->stride_c_act,
                             Q1_V4_OUT_BF16, ctx->off_gate, ctx->stride_ff_bf16, 0, 0);
        if (st != Q1_OK)
            return st;
        qwen3_v4_after_store(cb);
        /* 输入占 Act0，up 输出直接进 Act1。大 M 下可以使用打包 DDR，或 CPU 桥接。 */
        int direct = direct_down(ctx, rows), bridge = cpu_bridge(ctx, rows);
        st = emit_projection(ctx, &b->w_up, rows, Q1_V4_POST_MUL, input, ctx->off_norm_act, ctx->stride_c_act,
                             direct   ? Q1_V4_OUT_Q8_ACT1
                             : bridge ? Q1_V4_OUT_BF16
                                      : Q1_V4_OUT_Q8_DDR,
                             bridge ? ctx->off_up_bf16 : ctx->off_up_act,
                             bridge ? ctx->stride_ff_bf16 : ctx->stride_ff_act, ctx->off_gate, ctx->stride_ff_bf16);
        if (st != Q1_OK)
            return st;
        if (!bridge) {
            if (direct)
                qwen3_v4_after_vpu(cb);
            else
                qwen3_v4_after_store(cb);
            st = emit_projection(ctx, &b->w_down, rows, Q1_V4_POST_ADD, direct ? Q1_V4_IN_ACT1 : Q1_V4_IN_DDR,
                                 ctx->off_up_act, ctx->stride_ff_act, Q1_V4_OUT_BF16, ctx->off_x, ctx->stride_c_bf16,
                                 ctx->off_tmp, ctx->stride_c_bf16);
            if (st != Q1_OK)
                return st;
        }
        macs = (uint64_t)rows * c * ((ctx->vpu_norm ? c : 0) + (bridge ? 2 : 3) * f);
    }
    q1_v4_cmd_finish(cb);
    uint32_t ops = ffn ? 3 + ctx->vpu_norm - cpu_bridge(ctx, rows) : 3;
    if (compile)
        return q1_v4_linear_plan_from_cmd(&ctx->lin, cb, ops, macs, compile);
    return q1_v4_linear_submit_cmd(&ctx->lin, cb, ops, macs, perf);
}

static Q1_V4LinearCall residual_call(struct q1_llm_ctx* ctx, uint32_t rows, int down) {
    return make_call(ctx, rows, Q1_V4_POST_ADD, down ? ctx->off_up_act : ctx->off_attn_act,
                     down ? ctx->stride_ff_act : ctx->stride_c_act, NULL, Q1_DTYPE_BF16, 0,
                     down ? ctx->off_x : ctx->off_tmp, ctx->stride_c_bf16, NULL, Q1_DTYPE_BF16, 0,
                     down ? ctx->off_tmp : ctx->off_x, ctx->stride_c_bf16);
}

static Q1_Status compile_streams(struct q1_llm_ctx* ctx, Qwen3V4Layer* b, uint32_t rows) {
    unsigned idx = rows != 1;
    Q1_Status st = layer_stream(ctx, b, rows, 0, &b->qkv_stream[idx]);
    if (st == Q1_OK)
        st = layer_stream(ctx, b, rows, 1, &b->ffn_stream[idx]);
    if (st == Q1_OK && !ctx->vpu_norm) {
        Q1_V4LinearCall c = residual_call(ctx, rows, 0);
        st = q1_v4_linear_compile(&ctx->lin, &b->wo, &c, idx ? &b->batch_wo : &b->plan_wo);
    }
    if (st == Q1_OK && cpu_bridge(ctx, rows)) {
        Q1_V4LinearCall c = residual_call(ctx, rows, 1);
        st = q1_v4_linear_compile(&ctx->lin, &b->w_down, &c, idx ? &b->batch_down : &b->plan_down);
    }
    return st;
}

static Q1_Status compile_decode_plans(struct q1_llm_ctx* ctx) {
    Q1_V4LinearCall c;
    Q1_Status st;

    for (uint32_t l = 0u; l < ctx->cfg.n_layers; l++) {
        Qwen3V4Layer* blk = &ctx->layers[l];

        if (ctx->fused) {
            st = compile_streams(ctx, blk, 1);
            if (st != Q1_OK) return set_err(st, "compile fused decode failed at layer %u", l);
            continue;
        }
        c = make_call(ctx, 1u, Q1_V4_POST_NONE, ctx->off_norm_act, ctx->stride_c_act, NULL, Q1_DTYPE_BF16, 0u,
                      ctx->off_q, ctx->stride_c_bf16, NULL, Q1_DTYPE_BF16, 0u, 0u, 0u);
        if ((st = q1_v4_linear_compile(&ctx->lin, &blk->wq, &c, &blk->plan_q)) != Q1_OK)
            return set_err(st, "compile plan_q failed at layer %u", l);

        c = make_call(ctx, 1u, Q1_V4_POST_NONE, ctx->off_norm_act, ctx->stride_c_act, NULL, Q1_DTYPE_BF16, 0u,
                      ctx->off_k, ctx->stride_kv_bf16, NULL, Q1_DTYPE_BF16, 0u, 0u, 0u);
        if ((st = q1_v4_linear_compile(&ctx->lin, &blk->wk, &c, &blk->plan_k)) != Q1_OK)
            return set_err(st, "compile plan_k failed at layer %u", l);

        c = make_call(ctx, 1u, Q1_V4_POST_NONE, ctx->off_norm_act, ctx->stride_c_act, NULL, Q1_DTYPE_BF16, 0u,
                      ctx->off_v, ctx->stride_kv_bf16, NULL, Q1_DTYPE_BF16, 0u, 0u, 0u);
        if ((st = q1_v4_linear_compile(&ctx->lin, &blk->wv, &c, &blk->plan_v)) != Q1_OK)
            return set_err(st, "compile plan_v failed at layer %u", l);

        c = make_call(ctx, 1u, Q1_V4_POST_ADD, ctx->off_attn_act, ctx->stride_c_act, NULL, Q1_DTYPE_BF16, 0u,
                      ctx->off_tmp, ctx->stride_c_bf16, NULL, Q1_DTYPE_BF16, 0u, ctx->off_x, ctx->stride_c_bf16);
        if ((st = q1_v4_linear_compile(&ctx->lin, &blk->wo, &c, &blk->plan_wo)) != Q1_OK)
            return set_err(st, "compile plan_wo failed at layer %u", l);

        c = make_call(ctx, 1u, Q1_V4_POST_SILU, ctx->off_norm_act, ctx->stride_c_act, NULL, Q1_DTYPE_BF16, 0u,
                      ctx->off_gate, ctx->stride_ff_bf16, NULL, Q1_DTYPE_BF16, 0u, 0u, 0u);
        if ((st = q1_v4_linear_compile(&ctx->lin, &blk->w_gate, &c, &blk->plan_gate)) != Q1_OK)
            return set_err(st, "compile plan_gate failed at layer %u", l);

        c = make_call(ctx, 1u, Q1_V4_POST_MUL, ctx->off_norm_act, ctx->stride_c_act, NULL, Q1_DTYPE_BF16, 0u,
                      ctx->off_up_bf16, ctx->stride_ff_bf16, NULL, Q1_DTYPE_BF16, 0u, ctx->off_gate, ctx->stride_ff_bf16);
        if ((st = q1_v4_linear_compile(&ctx->lin, &blk->w_up, &c, &blk->plan_up)) != Q1_OK)
            return set_err(st, "compile plan_up failed at layer %u", l);

        c = make_call(ctx, 1u, Q1_V4_POST_ADD, ctx->off_up_act, ctx->stride_ff_act, NULL, Q1_DTYPE_BF16, 0u,
                      ctx->off_x, ctx->stride_c_bf16, NULL, Q1_DTYPE_BF16, 0u, ctx->off_tmp, ctx->stride_c_bf16);
        if ((st = q1_v4_linear_compile(&ctx->lin, &blk->w_down, &c, &blk->plan_down)) != Q1_OK)
            return set_err(st, "compile plan_down failed at layer %u", l);
    }

    c = make_call(ctx, 1u, Q1_V4_POST_NONE, ctx->off_norm_act, ctx->stride_c_act, NULL, Q1_DTYPE_BF16, 0u,
                  ctx->off_logits, ctx->stride_v_bf16, NULL, Q1_DTYPE_BF16, 0u, 0u, 0u);
    if ((st = q1_v4_linear_compile(&ctx->lin, &ctx->lm_head, &c, &ctx->plan_lm_head)) != Q1_OK)
        return set_err(st, "compile plan_lm_head failed");
    if (ctx->fused && ctx->cfg.max_batch_len > 1) {
        for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
            Qwen3V4Layer* blk = &ctx->layers[l];
            st = compile_streams(ctx, blk, ctx->cfg.max_batch_len);
            if (st != Q1_OK) return set_err(st, "compile fused prefill failed at layer %u", l);
            if (l == 0) {
                /* 尾块可能从 CPU 桥接变成直连，给下投影预留同一条流内的空间。 */
                size_t slots = (size_t)ctx->stream.cap + blk->batch_down.insn_count;
                st = q1_v4_linear_reserve_cmd(&ctx->lin, slots * Q1_V4_INSN_BYTES);
                if (st != Q1_OK) return set_err(st, "reserve dynamic prefill buffer failed");
            }
        }
    }
    return Q1_OK;
}

/* ---------------- Q1_LlmOps 生命周期 ---------------- */

static void v4_close(Q1_LlmCtx ctx) {
    if (!ctx)
        return;
    if (ctx->layers) {
        for (uint32_t l = 0u; l < ctx->cfg.n_layers; l++) {
            Qwen3V4Layer* blk = &ctx->layers[l];
            for (unsigned i = 0; i < 2; i++) {
                q1_v4_linear_plan_free(&ctx->lin, &blk->qkv_stream[i]);
                q1_v4_linear_plan_free(&ctx->lin, &blk->ffn_stream[i]);
            }
            q1_v4_linear_plan_free(&ctx->lin, &blk->batch_wo);
            q1_v4_linear_plan_free(&ctx->lin, &blk->batch_down);
            q1_v4_linear_plan_free(&ctx->lin, &blk->plan_q);
            q1_v4_linear_plan_free(&ctx->lin, &blk->plan_k);
            q1_v4_linear_plan_free(&ctx->lin, &blk->plan_v);
            q1_v4_linear_plan_free(&ctx->lin, &blk->plan_wo);
            q1_v4_linear_plan_free(&ctx->lin, &blk->plan_gate);
            q1_v4_linear_plan_free(&ctx->lin, &blk->plan_up);
            q1_v4_linear_plan_free(&ctx->lin, &blk->plan_down);
            q1_v4_linear_weight_free(&ctx->lin, &blk->wq);
            q1_v4_linear_weight_free(&ctx->lin, &blk->wk);
            q1_v4_linear_weight_free(&ctx->lin, &blk->wv);
            q1_v4_linear_weight_free(&ctx->lin, &blk->wo);
            q1_v4_linear_weight_free(&ctx->lin, &blk->w_gate);
            q1_v4_linear_weight_free(&ctx->lin, &blk->w_up);
            q1_v4_linear_weight_free(&ctx->lin, &blk->w_down);
            free(blk->attn_norm);
            free(blk->ffn_norm);
            free(blk->q_norm);
            free(blk->k_norm);
        }
        free(ctx->layers);
    }
    q1_v4_linear_plan_free(&ctx->lin, &ctx->plan_lm_head);
    q1_v4_linear_weight_free(&ctx->lin, &ctx->lm_head);
    if (ctx->ws)
        ctx->dops->mem_free(ctx->ws);
    q1_v4_cmd_free(&ctx->stream);
    qwen3_v4_attn_free(&ctx->attn, &ctx->lin);
    q1_v4_linear_ctx_free(&ctx->lin);

    free(ctx->emb_raw);
    free(ctx->final_norm);
    free(ctx->row_f32_scratch);
    free(ctx->k_cache);
    free(ctx->v_cache);
    free(ctx->rope_cos);
    free(ctx->rope_sin);
    free(ctx->attn_scores);
    free(ctx->sample_logits);
    Q1_BpeDestroy(ctx->bpe);
    free(ctx);
}

static Q1_Status v4_open(Q1_Driver drv, const Q1_DrvOps* drv_ops,
                         const char* model_path, const Q1_LlmOptions* opts,
                         Q1_LlmCtx* out_ctx) {
    g_v4_err[0] = '\0';
    if (out_ctx)
        *out_ctx = NULL;
    if (!drv || !drv_ops || !model_path || !out_ctx)
        return set_err(Q1_EINVAL, "invalid open arguments (v4 package requires valid driver)");

    uint64_t t_start = now_ns();

    Q1_LlmOptions eff;
    Q1_LlmOptionsInit(&eff);
    if (opts)
        eff = *opts;
    if (eff.compute_dtype != Q1_DTYPE_BF16)
        return set_err(Q1_ENOTSUP, "qwen3_q1v4 only supports BF16 compute_dtype");

    struct q1_llm_ctx* ctx = calloc(1, sizeof *ctx);
    if (!ctx)
        return set_err(Q1_ENOMEM, "out of memory");
    ctx->drv               = drv;
    ctx->dops              = drv_ops;
    ctx->cfg.compute_dtype = Q1_DTYPE_BF16;
    ctx->enable_stats      = eff.enable_stats;

    Q1_Status st = q1_v4_linear_ctx_init(&ctx->lin, drv, drv_ops, Q1_V4_PWL_SILU, NULL, NULL);
    if (st != Q1_OK) {
        set_err(st, "q1_v4_linear_ctx_init failed: %s", Q1_StatusString(st));
        free(ctx);
        return st;
    }

    Q1_Gguf* gguf = NULL;
    st = Q1_GgufOpen(model_path, &gguf);
    if (st != Q1_OK) {
        set_err(st, "failed to open GGUF '%s'", model_path);
        goto fail;
    }

    const char* arch = NULL;
    if (Q1_GgufGetStr(gguf, "general.architecture", &arch) != Q1_OK ||
        strcmp(arch, "qwen3") != 0) {
        st = set_err(Q1_ENOTSUP, "expected general.architecture=='qwen3', got '%s'",
                     arch ? arch : "(missing)");
        goto fail;
    }

    uint32_t val_len = 0u;
    if (Q1_GgufGetU32(gguf, "qwen3.block_count", &ctx->cfg.n_layers) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.embedding_length", &ctx->cfg.hidden_size) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.feed_forward_length", &ctx->cfg.ffn_size) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.head_count", &ctx->cfg.n_heads) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.head_count_kv", &ctx->cfg.n_kv_heads) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.key_length", &ctx->cfg.head_dim) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.value_length", &val_len) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.context_length", &ctx->cfg.train_ctx_len) != Q1_OK ||
        Q1_GgufGetF32(gguf, "qwen3.attention.layer_norm_rms_epsilon", &ctx->eps) != Q1_OK ||
        Q1_GgufGetF32(gguf, "qwen3.rope.freq_base", &ctx->rope_base) != Q1_OK) {
        st = set_err(Q1_EINVAL, "missing required Qwen3 GGUF metadata keys");
        goto fail;
    }

    const Q1_GgufTensor* emb = Q1_GgufFindTensor(gguf, "token_embd.weight");
    if (!emb || emb->rank != 2u || !Q1_FormatFind(emb->type) ||
        emb->dims[0] != ctx->cfg.hidden_size || emb->dims[1] == 0u || emb->dims[1] > QWEN3_MAX_VOCAB) {
        st = set_err(Q1_EINVAL, "missing or invalid token_embd.weight");
        goto fail;
    }
    ctx->cfg.vocab_size = (uint32_t)emb->dims[1];
    ctx->vocab_padded   = (uint32_t)Q1_ALIGN_UP(ctx->cfg.vocab_size, 8u);
    ctx->emb_type       = emb->type;
    st = Q1_FormatRowBytes(emb->type, ctx->cfg.hidden_size, &ctx->emb_row_bytes);
    if (st != Q1_OK) {
        set_err(st, "invalid token_embd.weight geometry");
        goto fail;
    }

    if (ctx->cfg.n_layers == 0u || ctx->cfg.n_layers > QWEN3_MAX_LAYERS ||
        ctx->cfg.n_heads == 0u || ctx->cfg.n_heads > QWEN3_MAX_HEADS ||
        ctx->cfg.n_kv_heads == 0u || (ctx->cfg.n_heads % ctx->cfg.n_kv_heads) != 0u ||
        ctx->cfg.head_dim == 0u || ctx->cfg.head_dim > 256u || (ctx->cfg.head_dim % 2u) != 0u ||
        val_len != ctx->cfg.head_dim ||
        (uint64_t)ctx->cfg.n_heads * ctx->cfg.head_dim != ctx->cfg.hidden_size ||
        (ctx->cfg.hidden_size % 128u) != 0u || (ctx->cfg.ffn_size % 128u) != 0u ||
        ctx->eps <= 0.0f || ctx->rope_base <= 0.0f) {
        st = set_err(Q1_EINVAL, "unsupported Qwen3 dimensions for hw/v4");
        goto fail;
    }
    ctx->kv_dim = ctx->cfg.n_kv_heads * ctx->cfg.head_dim;
    if ((ctx->kv_dim % 8u) != 0u) {
        st = set_err(Q1_EINVAL, "kv_dim (%u) must be multiple of 8 for hw/v4", ctx->kv_dim);
        goto fail;
    }

    /* 可选 YaRN / 线性 RoPE 缩放参数 */
    float rope_factor = 1.0f;
    (void)Q1_GgufGetF32(gguf, "qwen3.rope.scaling.factor", &rope_factor);
    if (rope_factor <= 0.0f)
        rope_factor = 1.0f;
    ctx->rope_freq_scale = 1.0f / rope_factor;
    ctx->rope_mscale     = 1.0f;
    ctx->rope_corr0      = 0;
    ctx->rope_corr1      = (int32_t)ctx->cfg.head_dim - 1;

    const char* rope_type = NULL;
    if (Q1_GgufGetStr(gguf, "qwen3.rope.scaling.type", &rope_type) == Q1_OK &&
        strcmp(rope_type, "yarn") == 0) {
        uint32_t orig_ctx = ctx->cfg.train_ctx_len;
        (void)Q1_GgufGetU32(gguf, "qwen3.rope.scaling.original_context_length", &orig_ctx);
        if (orig_ctx > 0u) {
            ctx->rope_yarn = 1;
            double hd   = (double)ctx->cfg.head_dim;
            double base = (double)ctx->rope_base;
            double s0   = floor(hd * log((double)orig_ctx / (64.0 * QWEN3_PI)) / (2.0 * log(base)));
            double s1   = ceil(hd * log((double)orig_ctx / (2.0 * QWEN3_PI)) / (2.0 * log(base)));
            ctx->rope_corr0  = s0 < 0.0 ? 0 : (s0 >= hd ? (int32_t)hd - 1 : (int32_t)s0);
            ctx->rope_corr1  = s1 < 0.0 ? 0 : (s1 >= hd ? (int32_t)hd - 1 : (int32_t)s1);
            ctx->rope_mscale = 1.0f + 0.1f * logf(rope_factor);
        }
    }

    uint32_t seq_len = eff.max_seq_len;
    if (seq_len == 0u)
        seq_len = ctx->cfg.train_ctx_len < 1024u ? ctx->cfg.train_ctx_len : 1024u;
    if (seq_len > ctx->cfg.train_ctx_len) {
        st = set_err(Q1_EINVAL, "max_seq_len (%u) exceeds train_ctx_len (%u)", seq_len, ctx->cfg.train_ctx_len);
        goto fail;
    }
    ctx->cfg.max_seq_len = seq_len;

    /* 优先让 QKV 和 gate/up 的公共输入常驻，而不是用最大的 FFN K 限制全模型。
     * 下投影可按 K 流式装载；M 按 4 行阵列对齐。 */
    uint32_t auto_batch = (Q1_V4_ACT_BLOCKS / (ctx->cfg.hidden_size / 128u)) & ~3u;
    if (auto_batch < 4u) auto_batch = 4u;
    if (auto_batch > 16u) auto_batch = 16u;

    uint32_t batch_len = eff.max_batch_len ? eff.max_batch_len : auto_batch;
    if (batch_len > 32u)
        batch_len = 32u;
    if (batch_len > seq_len)
        batch_len = seq_len;
    ctx->cfg.max_batch_len = batch_len;
    ctx->ws_rows = (batch_len <= 1u) ? 1u : ((batch_len + 1u) & ~1u);
    if (ctx->ws_rows > 32u) {
        ctx->cfg.max_batch_len = 32u;
        ctx->ws_rows = 32u;
    }

    st = Q1_BpeCreate(gguf, &ctx->bpe);
    if (st != Q1_OK) {
        set_err(st, "failed to initialize BPE tokenizer");
        goto fail;
    }

    st = Q1_GgufReadF32Tensor(gguf, &ctx->final_norm, ctx->cfg.hidden_size, "output_norm.weight");
    if (st != Q1_OK) {
        set_err(st, "failed to read output_norm.weight");
        goto fail;
    }

    ctx->emb_raw = malloc(emb->bytes);
    if (!ctx->emb_raw) {
        st = set_err(Q1_ENOMEM, "OOM allocating token_embd.weight");
        goto fail;
    }
    st = Q1_GgufReadTensor(gguf, emb, ctx->emb_raw, emb->bytes);
    if (st != Q1_OK) {
        set_err(st, "Q1_GgufReadTensor('token_embd.weight'): %s", Q1_StatusString(st));
        goto fail;
    }

    if (Q1_GgufFindTensor(gguf, "output.weight")) {
        st = load_layer_weight(ctx, gguf, &ctx->lm_head,
                               ctx->cfg.hidden_size, ctx->cfg.vocab_size, "output.weight");
    } else {
        st = q1_v4_linear_load_raw(&ctx->lin, emb->type, ctx->emb_raw, emb->bytes,
                                   ctx->cfg.hidden_size, ctx->cfg.vocab_size, NULL,
                                   &ctx->lm_head);
        if (st != Q1_OK)
            set_err(st, "load tied token_embd.weight (%s) failed: %s",
                    Q1_FormatName(emb->type), Q1_StatusString(st));
    }
    if (st != Q1_OK)
        goto fail;

    ctx->layers = calloc(ctx->cfg.n_layers, sizeof *ctx->layers);
    if (!ctx->layers) {
        st = set_err(Q1_ENOMEM, "OOM allocating layers");
        goto fail;
    }

    for (uint32_t l = 0u; l < ctx->cfg.n_layers; l++) {
        Qwen3V4Layer* blk = &ctx->layers[l];
        if (Q1_GgufReadF32Tensor(gguf, &blk->attn_norm, ctx->cfg.hidden_size, "blk.%u.attn_norm.weight", l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->ffn_norm,  ctx->cfg.hidden_size, "blk.%u.ffn_norm.weight",  l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->q_norm,    ctx->cfg.head_dim,    "blk.%u.attn_q_norm.weight", l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->k_norm,    ctx->cfg.head_dim,    "blk.%u.attn_k_norm.weight", l) != Q1_OK) {
            st = set_err(Q1_EINVAL, "failed reading norm weights for layer %u", l);
            goto fail;
        }
        if ((st = load_layer_weight(ctx, gguf, &blk->wq,     ctx->cfg.hidden_size, ctx->cfg.hidden_size, "blk.%u.attn_q.weight", l)) != Q1_OK ||
            (st = load_layer_weight(ctx, gguf, &blk->wk,     ctx->cfg.hidden_size, ctx->kv_dim,          "blk.%u.attn_k.weight", l)) != Q1_OK ||
            (st = load_layer_weight(ctx, gguf, &blk->wv,     ctx->cfg.hidden_size, ctx->kv_dim,          "blk.%u.attn_v.weight", l)) != Q1_OK ||
            (st = load_layer_weight(ctx, gguf, &blk->wo,     ctx->cfg.hidden_size, ctx->cfg.hidden_size, "blk.%u.attn_output.weight", l)) != Q1_OK ||
            (st = load_layer_weight(ctx, gguf, &blk->w_gate, ctx->cfg.hidden_size, ctx->cfg.ffn_size,    "blk.%u.ffn_gate.weight", l)) != Q1_OK ||
            (st = load_layer_weight(ctx, gguf, &blk->w_up,   ctx->cfg.hidden_size, ctx->cfg.ffn_size,    "blk.%u.ffn_up.weight", l)) != Q1_OK ||
            (st = load_layer_weight(ctx, gguf, &blk->w_down, ctx->cfg.ffn_size,    ctx->cfg.hidden_size, "blk.%u.ffn_down.weight", l)) != Q1_OK) {
            goto fail;
        }
    }

    q1_v4_linear_trim_scratch(&ctx->lin);
    Q1_GgufClose(gguf);
    gguf = NULL;

    /* 仅当存在硬件权重时下发常驻 PWL / VPU 微码（全回退场景硬件零提交） */
    if (ctx->lin.hw_weight_count > 0u) {
        st = q1_v4_linear_ensure_hw_ready(&ctx->lin);
        if (st != Q1_OK) {
            set_err(st, "q1_v4_linear_ensure_hw_ready failed (%s, hw_err=0x%x)",
                    Q1_StatusString(st), drv_ops->last_error(drv));
            goto fail;
        }
    }
    q1_v4_linear_log_fallback(&ctx->lin);

    /* 规划设备工作区 Arena（16 B 行步长、64 B 分区对齐） */
    const Q1_V4ActSpec* max_act = q1_v4_act_spec(Q1_ACT_QUANT_Q8_G128);
    size_t align     = ctx->lin.drv_info.dma_align >= Q1_V4_DMA_ALIGN ? ctx->lin.drv_info.dma_align : Q1_V4_DMA_ALIGN;
    size_t sub_align = align < 64u ? 64u : align;

    ctx->stride_c_bf16  = Q1_AlignedStride(ctx->cfg.hidden_size, Q1_DTYPE_BF16, align);
    ctx->stride_kv_bf16 = Q1_AlignedStride(ctx->kv_dim,          Q1_DTYPE_BF16, align);
    ctx->stride_ff_bf16 = Q1_AlignedStride(ctx->cfg.ffn_size,    Q1_DTYPE_BF16, align);
    ctx->stride_v_bf16  = Q1_AlignedStride(ctx->vocab_padded,    Q1_DTYPE_BF16, align);
    ctx->stride_c_act   = Q1_ALIGN_UP(q1_v4_act_row_bytes(max_act, ctx->cfg.hidden_size), align);
    ctx->stride_ff_act  = Q1_ALIGN_UP(q1_v4_act_row_bytes(max_act, ctx->cfg.ffn_size),    align);

    const char* fused = getenv("Q1_V4_FUSED");
    if (fused && *fused && strcmp(fused, "0") && strcmp(fused, "1") &&
        strcmp(fused, "auto") && strcmp(fused, "hybrid")) {
        st = set_err(Q1_EINVAL, "Q1_V4_FUSED must be auto, 0, 1, or hybrid");
        goto fail;
    }
    ctx->fused = (!fused || strcmp(fused, "0") != 0) && ctx->lin.cpu_weight_count == 0 &&
                 ctx->cfg.head_dim == 128 && ctx->cfg.hidden_size <= Q1_V4_VSP_DEPTH * 8 &&
                 ctx->stride_c_bf16 == ctx->cfg.hidden_size * 2 && ctx->stride_kv_bf16 == ctx->kv_dim * 2;
    /* 小模型 VPU 归约串行时间占比过高，默认让 CPU 参与；可强制全 VPU 对拍。 */
    ctx->vpu_norm = ctx->fused && ctx->cfg.hidden_size >= 2048;
    if (fused && strcmp(fused, "1") == 0) ctx->vpu_norm = ctx->fused;
    if (fused && strcmp(fused, "hybrid") == 0) ctx->vpu_norm = 0;
    if (ctx->fused) {
        st = qwen3_v4_program(&ctx->lin);
        if (st != Q1_OK) {
            set_err(st, "failed to install Qwen3 VPU programs");
            goto fail;
        }
    }
    size_t ws_bytes = 0u;
    size_t r = ctx->ws_rows;
    ctx->off_x         = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_c_bf16,  sub_align);
    ctx->off_tmp       = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_c_bf16,  sub_align);
    ctx->off_norm_bf16 = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_c_bf16,  sub_align);
    ctx->off_norm_act  = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_c_act,   sub_align);
    ctx->off_q         = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_c_bf16,  sub_align);
    ctx->off_k         = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_kv_bf16, sub_align);
    ctx->off_v         = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_kv_bf16, sub_align);
    ctx->off_attn_act  = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_c_act,   sub_align);
    ctx->off_gate      = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_ff_bf16, sub_align);
    ctx->off_up_bf16   = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_ff_bf16, sub_align);
    ctx->off_up_act    = ws_bytes; ws_bytes += Q1_ALIGN_UP(r * ctx->stride_ff_act,  sub_align);
    ctx->off_logits    = ws_bytes; ws_bytes += Q1_ALIGN_UP(ctx->stride_v_bf16,      sub_align);
    if (ctx->vpu_norm) {
        ctx->off_rope = ws_bytes;
        ws_bytes += Q1_ALIGN_UP(r * 256, sub_align);
        for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
            ctx->layers[l].off_weights = ws_bytes;
            ws_bytes += Q1_ALIGN_UP(4 * ctx->cfg.hidden_size + 512, sub_align);
        }
    }

    st = ctx->dops->mem_alloc(ctx->drv, ws_bytes, &ctx->ws);
    if (st != Q1_OK) {
        set_err(st, "OOM allocating v4 workspace (%zu bytes)", ws_bytes);
        goto fail;
    }
    uint8_t* arena = ctx->dops->mem_ptr(ctx->ws);
    memset(arena, 0, ws_bytes);
    if (ctx->vpu_norm) {
        for (uint32_t l = 0; l < ctx->cfg.n_layers; l++) {
            Qwen3V4Layer* b = &ctx->layers[l];
            uint16_t* dst = (uint16_t*)(arena + b->off_weights);
            const float* src[] = {b->attn_norm, b->ffn_norm, b->q_norm, b->k_norm};
            for (unsigned i = 0; i < 4; i++)
                for (uint32_t j = 0; j < (i < 2 ? ctx->cfg.hidden_size : 128); j++)
                    *dst++ = q1_f32_to_bf16(src[i][j]);
        }
    }
    st = ctx->dops->mem_sync(ctx->ws, 0u, ws_bytes, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) {
        set_err(st, "failed to initialize workspace");
        goto fail;
    }
    ctx->ws_phy = (uint32_t)ctx->dops->mem_phy_addr(ctx->ws);

    uint32_t max_dim = ctx->cfg.ffn_size > ctx->cfg.hidden_size ? ctx->cfg.ffn_size : ctx->cfg.hidden_size;
    ctx->row_f32_scratch = malloc((size_t)max_dim * sizeof(float));
    ctx->attn_scores     = malloc((size_t)seq_len * sizeof(float));
    if (!ctx->row_f32_scratch || !ctx->attn_scores) {
        st = set_err(Q1_ENOMEM, "OOM allocating CPU runtime buffers");
        goto fail;
    }

    st = init_rope_tables(ctx);
    if (st != Q1_OK)
        goto fail;
    st = compile_decode_plans(ctx);
    if (st != Q1_OK)
        goto fail;
    if (ctx->fused) {
        /* K128 尾部补齐对很短的历史不划算。0 禁用 KV8，1 从首 token 开始。 */
        uint32_t first = 65;
        const char* env = getenv("Q1_V4_ATTN_MIN");
        if (env && *env) {
            char* tail;
            unsigned long value = strtoul(env, &tail, 10);
            if (*env < '0' || *env > '9' || *tail || value > UINT32_MAX) {
                st = set_err(Q1_EINVAL, "invalid Q1_V4_ATTN_MIN");
                goto fail;
            }
            first = (uint32_t)value;
        }
        st = qwen3_v4_attn_init(&ctx->attn, &ctx->lin, &ctx->cfg, first, g_v4_err, sizeof g_v4_err);
        if (st != Q1_OK)
            goto fail;
    }

    /* KV8 层只保留短序列前缀和切换时的一个 chunk。其后直接从 QKV 输出增量打包。 */
    size_t count = ctx->attn.first_len ? (size_t)ctx->attn.first_len - 1 + batch_len : seq_len;
    if (count > seq_len) count = seq_len;
    if (count > SIZE_MAX / sizeof(uint16_t) / ctx->kv_dim / ctx->cfg.n_layers) {
        st = set_err(Q1_ENOMEM, "KV cache exceeds address space");
        goto fail;
    }
    size_t kv_elems = count * ctx->kv_dim * ctx->cfg.n_layers;
    for (uint32_t l = 0; l < ctx->cfg.n_layers; l++)
        ctx->layers[l].kv_offset = l * count * ctx->kv_dim;
    ctx->k_cache = calloc(kv_elems, sizeof(uint16_t));
    ctx->v_cache = calloc(kv_elems, sizeof(uint16_t));
    if (!ctx->k_cache || !ctx->v_cache) {
        st = set_err(Q1_ENOMEM, "OOM allocating BF16 KV cache");
        goto fail;
    }
    ctx->stats.load_ns = now_ns() - t_start;
    *out_ctx = ctx;
    return Q1_OK;

fail:
    Q1_GgufClose(gguf);
    v4_close(ctx);
    return st;
}

static void v4_get_config(const Q1_LlmCtx ctx, Q1_LlmConfig* out_cfg) {
    if (ctx && out_cfg)
        *out_cfg = ctx->cfg;
}

static uint32_t v4_pos(const Q1_LlmCtx ctx) {
    return ctx ? ctx->pos : 0u;
}

static void v4_reset(Q1_LlmCtx ctx) {
    if (ctx)
        ctx->pos = 0u;
}

static Q1_Status v4_truncate(Q1_LlmCtx ctx, uint32_t pos) {
    g_v4_err[0] = '\0';
    if (!ctx || pos > ctx->pos)
        return set_err(Q1_EINVAL, "invalid truncate position %u (current %u)", pos, ctx ? ctx->pos : 0u);
    ctx->pos = pos;
    return Q1_OK;
}

/* ---------------- 前向推理（Prefill + Decode） ---------------- */

static Q1_Status prepare_cpu_norm(struct q1_llm_ctx* ctx, uint32_t rows, size_t offset, const float* weight) {
    uint8_t* ws = ctx->dops->mem_ptr(ctx->ws);
    uint32_t m = rows == 1 ? 1 : (rows + 1) & ~1u;
    rmsnorm_prepare_inputs(ctx, ws + offset, ctx->stride_c_bf16, NULL, 0, ws + ctx->off_norm_act, ctx->stride_c_act,
                           weight, q1_v4_act_spec(Q1_ACT_QUANT_Q8_G128), rows, ctx->cfg.hidden_size);
    return ctx->dops->mem_sync(ctx->ws, ctx->off_norm_act, m * ctx->stride_c_act, Q1_SYNC_TO_DEVICE);
}

static Q1_Status fused_block(struct q1_llm_ctx* ctx, uint32_t l, uint32_t pos, uint32_t rows) {
    uint8_t* ws = ctx->dops->mem_ptr(ctx->ws);
    Qwen3V4Layer* b = &ctx->layers[l];
    uint64_t t = ctx->enable_stats ? now_ns() : 0;
    Q1_Status st;
    if (!ctx->vpu_norm) {
        st = prepare_cpu_norm(ctx, rows, ctx->off_x, b->attn_norm);
        if (st != Q1_OK)
            return st;
        if (ctx->enable_stats) {
            ctx->stats.norm_rope_ns += now_ns() - t;
            t = now_ns();
        }
    }
    st = layer_stream(ctx, b, rows, 0, NULL);
    if (st != Q1_OK)
        return st;
    /* 满块合并同步；Decode 不拷贝整个 Prefill Arena 的空行。 */
    if (rows == ctx->ws_rows) {
        st = ctx->dops->mem_sync(ctx->ws, ctx->off_q, ctx->off_v + rows * ctx->stride_kv_bf16 - ctx->off_q,
                                 Q1_SYNC_FROM_DEVICE);
    } else {
        st = ctx->dops->mem_sync(ctx->ws, ctx->off_q, rows * ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
        if (st == Q1_OK)
            st = ctx->dops->mem_sync(ctx->ws, ctx->off_k, rows * ctx->stride_kv_bf16, Q1_SYNC_FROM_DEVICE);
        if (st == Q1_OK)
            st = ctx->dops->mem_sync(ctx->ws, ctx->off_v, rows * ctx->stride_kv_bf16, Q1_SYNC_FROM_DEVICE);
    }
    if (st != Q1_OK)
        return st;
    if (ctx->enable_stats) {
        ctx->stats.linear_ns += now_ns() - t;
        t = now_ns();
    }
    uint8_t *q = ws + ctx->off_q, *k = ws + ctx->off_k, *v = ws + ctx->off_v;
    if (!ctx->vpu_norm) {
        qk_norm_and_rope_bf16(q, ctx->stride_c_bf16, rows, ctx->cfg.n_heads, 128, b->q_norm, ctx->eps, ctx->rope_cos,
                              ctx->rope_sin, pos);
        qk_norm_and_rope_bf16(k, ctx->stride_kv_bf16, rows, ctx->cfg.n_kv_heads, 128, b->k_norm, ctx->eps,
                              ctx->rope_cos, ctx->rope_sin, pos);
        if (ctx->enable_stats) {
            ctx->stats.norm_rope_ns += now_ns() - t;
            t = now_ns();
        }
    }
    if (ctx->attn.first_len && pos + 1 >= ctx->attn.first_len) {
        const uint16_t* keys = (const uint16_t*)k;
        const uint16_t* values = (const uint16_t*)v;
        if (pos && pos + 1 == ctx->attn.first_len) {
            append_bf16_cache(ctx, l, pos, rows, k, v);
            keys = ctx->k_cache + b->kv_offset;
            values = ctx->v_cache + b->kv_offset;
        }
        st =
            qwen3_v4_attn_run(&ctx->attn, &ctx->lin, &ctx->cfg, l, pos, rows, (const uint16_t*)q, keys, values, ctx->ws,
                              ctx->off_attn_act, ctx->stride_c_act, ctx->enable_stats ? &ctx->stats.perf : NULL);
    } else {
        causal_gqa_attention_out(ctx, l, pos, rows, q, k, v, NULL, ws + ctx->off_attn_act, ctx->layers[l].wo.act_spec);
        uint32_t m = rows == 1 ? 1 : (rows + 1) & ~1u;
        st = ctx->dops->mem_sync(ctx->ws, ctx->off_attn_act, m * ctx->stride_c_act, Q1_SYNC_TO_DEVICE);
    }
    if (st != Q1_OK)
        return st;
    if (ctx->enable_stats) {
        ctx->stats.attn_ns += now_ns() - t;
        t = now_ns();
    }
    if (!ctx->vpu_norm) {
        Q1_V4LinearCall c = residual_call(ctx, rows, 0);
        const Q1_V4LinearPlan* plan = rows == 1 ? &b->plan_wo : rows == ctx->cfg.max_batch_len ? &b->batch_wo : NULL;
        st = run_linear(ctx, &b->wo, plan, &c, "attn_o");
        if (st != Q1_OK)
            return st;
        st = ctx->dops->mem_sync(ctx->ws, ctx->off_tmp, rows * ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
        if (st != Q1_OK)
            return st;
        if (ctx->enable_stats) {
            ctx->stats.linear_ns += now_ns() - t;
            t = now_ns();
        }
        st = prepare_cpu_norm(ctx, rows, ctx->off_tmp, b->ffn_norm);
        if (st != Q1_OK)
            return st;
        if (ctx->enable_stats) {
            ctx->stats.norm_rope_ns += now_ns() - t;
            t = now_ns();
        }
    }
    st = layer_stream(ctx, b, rows, 1, NULL);
    if (st == Q1_OK && cpu_bridge(ctx, rows)) {
        st = ctx->dops->mem_sync(ctx->ws, ctx->off_up_bf16, rows * ctx->stride_ff_bf16, Q1_SYNC_FROM_DEVICE);
        if (st != Q1_OK)
            return st;
        uint32_t m = rows == 1 ? 1 : (rows + 1) & ~1u;
        const Q1_V4ActSpec* packed = NULL;
        st = ensure_v4_act_packed(ctx, b->w_down.act_spec, &packed, ws + ctx->off_up_bf16, ctx->stride_ff_bf16,
                                  ctx->off_up_act, ctx->stride_ff_act, rows, m, ctx->cfg.ffn_size);
        if (st != Q1_OK)
            return st;
        Q1_V4LinearCall c = residual_call(ctx, rows, 1);
        const Q1_V4LinearPlan* plan = rows == 1                        ? &b->plan_down
                                      : rows == ctx->cfg.max_batch_len ? &b->batch_down
                                                                       : NULL;
        st = run_linear(ctx, &b->w_down, plan, &c, "ffn_down");
    }
    if (st == Q1_OK && !ctx->vpu_norm)
        st = ctx->dops->mem_sync(ctx->ws, ctx->off_x, rows * ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
    if (ctx->enable_stats)
        ctx->stats.linear_ns += now_ns() - t;
    return st;
}

static Q1_Status forward_chunk(struct q1_llm_ctx* ctx,
                               const int32_t* tokens,
                               uint32_t rows,
                               uint32_t start_pos,
                               float* out_logits) {
    uint8_t* ws_cpu = (uint8_t*)ctx->dops->mem_ptr(ctx->ws);
    int      st_en  = ctx->enable_stats;
    int      decode = (rows == 1u);
    uint32_t m_hw   = decode ? 1u : ((rows + 1u) & ~1u);
    uint64_t t0     = 0u;

    uint8_t* px         = ws_cpu + ctx->off_x;
    uint8_t* ptmp       = ws_cpu + ctx->off_tmp;
    uint8_t* pnorm_bf16 = ws_cpu + ctx->off_norm_bf16;
    uint8_t* pnorm      = ws_cpu + ctx->off_norm_act;
    uint8_t* pq         = ws_cpu + ctx->off_q;
    uint8_t* pk         = ws_cpu + ctx->off_k;
    uint8_t* pv         = ws_cpu + ctx->off_v;
    uint8_t* pattn      = ws_cpu + ctx->off_attn_act;
    uint8_t* pgate      = ws_cpu + ctx->off_gate;
    uint8_t* pup_bf16   = ws_cpu + ctx->off_up_bf16;
    uint8_t* pup_act    = ws_cpu + ctx->off_up_act;
    uint8_t* plogits    = ws_cpu + ctx->off_logits;

    /* 1. Token Embedding */
    if (st_en) t0 = now_ns();
    embed_tokens(ctx, tokens, rows, px);
    if (!q1_v4_linear_is_cpu(&ctx->layers[0].wo)) {
        Q1_Status st = ctx->dops->mem_sync(ctx->ws, ctx->off_x, (size_t)m_hw * ctx->stride_c_bf16, Q1_SYNC_TO_DEVICE);
        if (st != Q1_OK) return set_err(st, "embedding sync failed");
    }
    if (ctx->vpu_norm) {
        uint16_t* p = (uint16_t*)(ws_cpu + ctx->off_rope);
        for (uint32_t r = 0; r < rows; r++) {
            size_t base = (size_t)(start_pos+r)*64;
            for (unsigned i = 0; i < 64; i++) {
                p[r*128 + i] = q1_f32_to_bf16(ctx->rope_cos[base+i]);
                p[r*128 + 64+i] = q1_f32_to_bf16(ctx->rope_sin[base+i]);
            }
        }
        Q1_Status st = ctx->dops->mem_sync(ctx->ws, ctx->off_rope, rows*256, Q1_SYNC_TO_DEVICE);
        if (st != Q1_OK) return set_err(st, "RoPE sync failed");
    }
    if (st_en) ctx->stats.embed_ns += now_ns() - t0;

    /* 2. Transformer Block 循环 */
    for (uint32_t l = 0u; l < ctx->cfg.n_layers; l++) {
        const Qwen3V4Layer* blk = &ctx->layers[l];
        Q1_V4LinearCall c;
        Q1_Status st;

        if (ctx->fused) {
            st = fused_block(ctx, l, start_pos, rows);
            if (st != Q1_OK)
                return set_err(st, "fused layer %u failed (%s, hw_err=0x%x)",
                               l, Q1_StatusString(st), ctx->dops->last_error(ctx->drv));
            continue;
        }

        /* Attn RMSNorm -> 按 Q/K/V 硬件或回退需求产出 BF16 和/或 v4 Act */
        const Q1_V4ActSpec* first_qkv_act = q1_v4_linear_act_spec(&blk->wq);
        if (!first_qkv_act) first_qkv_act = q1_v4_linear_act_spec(&blk->wk);
        if (!first_qkv_act) first_qkv_act = q1_v4_linear_act_spec(&blk->wv);
        int any_qkv_fb = q1_v4_linear_is_cpu(&blk->wq) ||
                         q1_v4_linear_is_cpu(&blk->wk) ||
                         q1_v4_linear_is_cpu(&blk->wv);
        int multi_qkv_act =
            (!q1_v4_linear_is_cpu(&blk->wq) && q1_v4_linear_act_spec(&blk->wq) != first_qkv_act) ||
            (!q1_v4_linear_is_cpu(&blk->wk) && q1_v4_linear_act_spec(&blk->wk) != first_qkv_act) ||
            (!q1_v4_linear_is_cpu(&blk->wv) && q1_v4_linear_act_spec(&blk->wv) != first_qkv_act);

        if (st_en) t0 = now_ns();
        rmsnorm_prepare_inputs(ctx, px, ctx->stride_c_bf16,
                               (any_qkv_fb || multi_qkv_act) ? pnorm_bf16 : NULL, ctx->stride_c_bf16,
                               first_qkv_act ? pnorm : NULL, ctx->stride_c_act,
                               blk->attn_norm, first_qkv_act, rows, ctx->cfg.hidden_size);
        if (first_qkv_act)
            ctx->dops->mem_sync(ctx->ws, ctx->off_norm_act, (size_t)m_hw * ctx->stride_c_act, Q1_SYNC_TO_DEVICE);
        if (st_en) ctx->stats.norm_rope_ns += now_ns() - t0;

        /* Q / K / V 线性投影 */
        if (st_en) t0 = now_ns();
        const Q1_V4ActSpec* cur_act = first_qkv_act;

        if (!q1_v4_linear_is_cpu(&blk->wq)) {
            st = ensure_v4_act_packed(ctx, q1_v4_linear_act_spec(&blk->wq), &cur_act,
                                      pnorm_bf16, ctx->stride_c_bf16, ctx->off_norm_act,
                                      ctx->stride_c_act, rows, m_hw, ctx->cfg.hidden_size);
            if (st != Q1_OK) return st;
        }
        c = make_call(ctx, rows, Q1_V4_POST_NONE, ctx->off_norm_act, ctx->stride_c_act,
                      pnorm_bf16, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                      ctx->off_q, ctx->stride_c_bf16, pq, Q1_DTYPE_BF16, ctx->stride_c_bf16, 0u, 0u);
        if ((st = run_linear(ctx, &blk->wq, decode ? &blk->plan_q : NULL, &c, "attn_q")) != Q1_OK) return st;

        if (!q1_v4_linear_is_cpu(&blk->wk)) {
            st = ensure_v4_act_packed(ctx, q1_v4_linear_act_spec(&blk->wk), &cur_act,
                                      pnorm_bf16, ctx->stride_c_bf16, ctx->off_norm_act,
                                      ctx->stride_c_act, rows, m_hw, ctx->cfg.hidden_size);
            if (st != Q1_OK) return st;
        }
        c = make_call(ctx, rows, Q1_V4_POST_NONE, ctx->off_norm_act, ctx->stride_c_act,
                      pnorm_bf16, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                      ctx->off_k, ctx->stride_kv_bf16, pk, Q1_DTYPE_BF16, ctx->stride_kv_bf16, 0u, 0u);
        if ((st = run_linear(ctx, &blk->wk, decode ? &blk->plan_k : NULL, &c, "attn_k")) != Q1_OK) return st;

        if (!q1_v4_linear_is_cpu(&blk->wv)) {
            st = ensure_v4_act_packed(ctx, q1_v4_linear_act_spec(&blk->wv), &cur_act,
                                      pnorm_bf16, ctx->stride_c_bf16, ctx->off_norm_act,
                                      ctx->stride_c_act, rows, m_hw, ctx->cfg.hidden_size);
            if (st != Q1_OK) return st;
        }
        c = make_call(ctx, rows, Q1_V4_POST_NONE, ctx->off_norm_act, ctx->stride_c_act,
                      pnorm_bf16, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                      ctx->off_v, ctx->stride_kv_bf16, pv, Q1_DTYPE_BF16, ctx->stride_kv_bf16, 0u, 0u);
        if ((st = run_linear(ctx, &blk->wv, decode ? &blk->plan_v : NULL, &c, "attn_v")) != Q1_OK) return st;

        if (!q1_v4_linear_is_cpu(&blk->wq))
            ctx->dops->mem_sync(ctx->ws, ctx->off_q, (size_t)rows * ctx->stride_c_bf16,  Q1_SYNC_FROM_DEVICE);
        if (!q1_v4_linear_is_cpu(&blk->wk))
            ctx->dops->mem_sync(ctx->ws, ctx->off_k, (size_t)rows * ctx->stride_kv_bf16, Q1_SYNC_FROM_DEVICE);
        if (!q1_v4_linear_is_cpu(&blk->wv))
            ctx->dops->mem_sync(ctx->ws, ctx->off_v, (size_t)rows * ctx->stride_kv_bf16, Q1_SYNC_FROM_DEVICE);
        if (st_en) ctx->stats.linear_ns += now_ns() - t0;

        /* QK-Norm + RoPE */
        if (st_en) t0 = now_ns();
        qk_norm_and_rope_bf16(pq, ctx->stride_c_bf16, rows, ctx->cfg.n_heads, ctx->cfg.head_dim,
                              blk->q_norm, ctx->eps, ctx->rope_cos, ctx->rope_sin, start_pos);
        qk_norm_and_rope_bf16(pk, ctx->stride_kv_bf16, rows, ctx->cfg.n_kv_heads, ctx->cfg.head_dim,
                              blk->k_norm, ctx->eps, ctx->rope_cos, ctx->rope_sin, start_pos);
        if (st_en) ctx->stats.norm_rope_ns += now_ns() - t0;

        /* Causal GQA Attention -> 按 wo 硬件/回退需求输出 */
        if (st_en) t0 = now_ns();
        if (q1_v4_linear_is_cpu(&blk->wo)) {
            causal_gqa_attention_out(ctx, l, start_pos, rows, pq, pk, pv, pnorm_bf16, NULL, NULL);
        } else {
            causal_gqa_attention_out(ctx, l, start_pos, rows, pq, pk, pv,
                                     NULL, pattn, q1_v4_linear_act_spec(&blk->wo));
            ctx->dops->mem_sync(ctx->ws, ctx->off_attn_act, (size_t)m_hw * ctx->stride_c_act, Q1_SYNC_TO_DEVICE);
        }
        if (st_en) ctx->stats.attn_ns += now_ns() - t0;

        /* WO + Residual ADD(x) -> tmp */
        if (st_en) t0 = now_ns();
        c = make_call(ctx, rows, Q1_V4_POST_ADD, ctx->off_attn_act, ctx->stride_c_act,
                      pnorm_bf16, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                      ctx->off_tmp, ctx->stride_c_bf16, ptmp, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                      ctx->off_x, ctx->stride_c_bf16);
        if ((st = run_linear(ctx, &blk->wo, decode ? &blk->plan_wo : NULL, &c, "attn_o")) != Q1_OK) return st;

        if (q1_v4_linear_is_cpu(&blk->wo)) {
            if (!q1_v4_linear_is_cpu(&blk->w_down)) {
                if (rows > 1u && (rows & 1u) != 0u)
                    memset(ptmp + (size_t)rows * ctx->stride_c_bf16, 0, ctx->stride_c_bf16);
                ctx->dops->mem_sync(ctx->ws, ctx->off_tmp, (size_t)m_hw * ctx->stride_c_bf16, Q1_SYNC_TO_DEVICE);
            }
        } else {
            ctx->dops->mem_sync(ctx->ws, ctx->off_tmp, (size_t)rows * ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
            if (!q1_v4_linear_is_cpu(&blk->w_down) && rows > 1u && (rows & 1u) != 0u) {
                memset(ptmp + (size_t)rows * ctx->stride_c_bf16, 0, ctx->stride_c_bf16);
                ctx->dops->mem_sync(ctx->ws, ctx->off_tmp + (size_t)rows * ctx->stride_c_bf16,
                                    ctx->stride_c_bf16, Q1_SYNC_TO_DEVICE);
            }
        }
        if (st_en) ctx->stats.linear_ns += now_ns() - t0;

        /* FFN RMSNorm -> 按 gate / up 硬件或回退需求产出 BF16 和/或 v4 Act */
        const Q1_V4ActSpec* first_ffn_act = q1_v4_linear_act_spec(&blk->w_gate);
        if (!first_ffn_act) first_ffn_act = q1_v4_linear_act_spec(&blk->w_up);
        int any_ffn_fb = q1_v4_linear_is_cpu(&blk->w_gate) || q1_v4_linear_is_cpu(&blk->w_up);
        int multi_ffn_act =
            (!q1_v4_linear_is_cpu(&blk->w_gate) && q1_v4_linear_act_spec(&blk->w_gate) != first_ffn_act) ||
            (!q1_v4_linear_is_cpu(&blk->w_up)   && q1_v4_linear_act_spec(&blk->w_up)   != first_ffn_act);

        if (st_en) t0 = now_ns();
        rmsnorm_prepare_inputs(ctx, ptmp, ctx->stride_c_bf16,
                               (any_ffn_fb || multi_ffn_act) ? pnorm_bf16 : NULL, ctx->stride_c_bf16,
                               first_ffn_act ? pnorm : NULL, ctx->stride_c_act,
                               blk->ffn_norm, first_ffn_act, rows, ctx->cfg.hidden_size);
        if (first_ffn_act)
            ctx->dops->mem_sync(ctx->ws, ctx->off_norm_act, (size_t)m_hw * ctx->stride_c_act, Q1_SYNC_TO_DEVICE);
        if (st_en) ctx->stats.norm_rope_ns += now_ns() - t0;

        /* FFN: gate[SiLU] -> up[MUL(gate)] -> down[ADD(tmp)] -> x */
        if (st_en) t0 = now_ns();
        cur_act = first_ffn_act;

        if (!q1_v4_linear_is_cpu(&blk->w_gate)) {
            st = ensure_v4_act_packed(ctx, q1_v4_linear_act_spec(&blk->w_gate), &cur_act,
                                      pnorm_bf16, ctx->stride_c_bf16, ctx->off_norm_act,
                                      ctx->stride_c_act, rows, m_hw, ctx->cfg.hidden_size);
            if (st != Q1_OK) return st;
        }
        c = make_call(ctx, rows, Q1_V4_POST_SILU, ctx->off_norm_act, ctx->stride_c_act,
                      pnorm_bf16, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                      ctx->off_gate, ctx->stride_ff_bf16, pgate, Q1_DTYPE_BF16, ctx->stride_ff_bf16, 0u, 0u);
        if ((st = run_linear(ctx, &blk->w_gate, decode ? &blk->plan_gate : NULL, &c, "ffn_gate")) != Q1_OK) return st;

        if (q1_v4_linear_is_cpu(&blk->w_gate) && !q1_v4_linear_is_cpu(&blk->w_up)) {
            if (rows > 1u && (rows & 1u) != 0u)
                memset(pgate + (size_t)rows * ctx->stride_ff_bf16, 0, ctx->stride_ff_bf16);
            ctx->dops->mem_sync(ctx->ws, ctx->off_gate, (size_t)m_hw * ctx->stride_ff_bf16, Q1_SYNC_TO_DEVICE);
        } else if (!q1_v4_linear_is_cpu(&blk->w_gate) && q1_v4_linear_is_cpu(&blk->w_up)) {
            ctx->dops->mem_sync(ctx->ws, ctx->off_gate, (size_t)rows * ctx->stride_ff_bf16, Q1_SYNC_FROM_DEVICE);
        }

        if (!q1_v4_linear_is_cpu(&blk->w_up)) {
            st = ensure_v4_act_packed(ctx, q1_v4_linear_act_spec(&blk->w_up), &cur_act,
                                      pnorm_bf16, ctx->stride_c_bf16, ctx->off_norm_act,
                                      ctx->stride_c_act, rows, m_hw, ctx->cfg.hidden_size);
            if (st != Q1_OK) return st;
        }
        c = make_call(ctx, rows, Q1_V4_POST_MUL, ctx->off_norm_act, ctx->stride_c_act,
                      pnorm_bf16, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                      ctx->off_up_bf16, ctx->stride_ff_bf16, pup_bf16, Q1_DTYPE_BF16, ctx->stride_ff_bf16,
                      ctx->off_gate, ctx->stride_ff_bf16);
        if ((st = run_linear(ctx, &blk->w_up, decode ? &blk->plan_up : NULL, &c, "ffn_up")) != Q1_OK) return st;
        if (!q1_v4_linear_is_cpu(&blk->w_up))
            ctx->dops->mem_sync(ctx->ws, ctx->off_up_bf16, (size_t)rows * ctx->stride_ff_bf16, Q1_SYNC_FROM_DEVICE);

        if (!q1_v4_linear_is_cpu(&blk->w_down)) {
            st = q1_v4_pack_act_rows(q1_v4_linear_act_spec(&blk->w_down),
                                     pup_bf16, Q1_DTYPE_BF16, ctx->stride_ff_bf16,
                                     pup_act, ctx->stride_ff_act, rows, ctx->cfg.ffn_size);
            if (st != Q1_OK) return set_err(st, "pack_act_rows(ffn_up) failed");
            if (rows > 1u && (rows & 1u) != 0u)
                memset(pup_act + (size_t)rows * ctx->stride_ff_act, 0, ctx->stride_ff_act);
            ctx->dops->mem_sync(ctx->ws, ctx->off_up_act, (size_t)m_hw * ctx->stride_ff_act, Q1_SYNC_TO_DEVICE);
        }
        c = make_call(ctx, rows, Q1_V4_POST_ADD, ctx->off_up_act, ctx->stride_ff_act,
                      pup_bf16, Q1_DTYPE_BF16, ctx->stride_ff_bf16,
                      ctx->off_x, ctx->stride_c_bf16, px, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                      ctx->off_tmp, ctx->stride_c_bf16);
        if ((st = run_linear(ctx, &blk->w_down, decode ? &blk->plan_down : NULL, &c, "ffn_down")) != Q1_OK) return st;

        int next_wo_hw = (l + 1u < ctx->cfg.n_layers) && !q1_v4_linear_is_cpu(&ctx->layers[l + 1u].wo);
        if (q1_v4_linear_is_cpu(&blk->w_down)) {
            if (next_wo_hw) {
                if (rows > 1u && (rows & 1u) != 0u)
                    memset(px + (size_t)rows * ctx->stride_c_bf16, 0, ctx->stride_c_bf16);
                ctx->dops->mem_sync(ctx->ws, ctx->off_x, (size_t)m_hw * ctx->stride_c_bf16, Q1_SYNC_TO_DEVICE);
            }
        } else {
            ctx->dops->mem_sync(ctx->ws, ctx->off_x, (size_t)rows * ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
            if (next_wo_hw && rows > 1u && (rows & 1u) != 0u) {
                memset(px + (size_t)rows * ctx->stride_c_bf16, 0, ctx->stride_c_bf16);
                ctx->dops->mem_sync(ctx->ws, ctx->off_x + (size_t)rows * ctx->stride_c_bf16,
                                    ctx->stride_c_bf16, Q1_SYNC_TO_DEVICE);
            }
        }
        if (st_en) ctx->stats.linear_ns += now_ns() - t0;
    }

    /* 3. Final RMSNorm + lm_head（仅末位 token） */
    if (out_logits) {
        const uint8_t* last_x = px + (size_t)(rows - 1u) * ctx->stride_c_bf16;
        if (st_en) t0 = now_ns();
        if (ctx->vpu_norm) {
            Q1_Status st = ctx->dops->mem_sync(ctx->ws, ctx->off_x + (rows-1)*ctx->stride_c_bf16,
                                               ctx->stride_c_bf16, Q1_SYNC_FROM_DEVICE);
            if (st != Q1_OK) return set_err(st, "final residual sync failed");
        }
        if (q1_v4_linear_is_cpu(&ctx->lm_head)) {
            rmsnorm_prepare_inputs(ctx, last_x, ctx->stride_c_bf16,
                                   pnorm_bf16, ctx->stride_c_bf16, NULL, 0u,
                                   ctx->final_norm, NULL, 1u, ctx->cfg.hidden_size);
        } else {
            rmsnorm_prepare_inputs(ctx, last_x, ctx->stride_c_bf16,
                                   NULL, 0u, pnorm, ctx->stride_c_act,
                                   ctx->final_norm, q1_v4_linear_act_spec(&ctx->lm_head),
                                   1u, ctx->cfg.hidden_size);
            Q1_Status sync = ctx->dops->mem_sync(ctx->ws, ctx->off_norm_act, ctx->stride_c_act, Q1_SYNC_TO_DEVICE);
            if (sync != Q1_OK) return set_err(sync, "lm_head input sync failed");
        }
        if (st_en) ctx->stats.norm_rope_ns += now_ns() - t0;

        if (st_en) t0 = now_ns();
        Q1_V4LinearCall c = make_call(ctx, 1u, Q1_V4_POST_NONE, ctx->off_norm_act, ctx->stride_c_act,
                                      pnorm_bf16, Q1_DTYPE_BF16, ctx->stride_c_bf16,
                                      ctx->off_logits, ctx->stride_v_bf16,
                                      out_logits, Q1_DTYPE_F32, 0u, 0u, 0u);
        Q1_Status st = run_linear(ctx, &ctx->lm_head, &ctx->plan_lm_head, &c, "lm_head");
        if (st != Q1_OK) return st;
        if (!q1_v4_linear_is_cpu(&ctx->lm_head)) {
            st = ctx->dops->mem_sync(ctx->ws, ctx->off_logits, ctx->stride_v_bf16, Q1_SYNC_FROM_DEVICE);
            if (st != Q1_OK) return set_err(st, "logits sync failed");
            const uint16_t* log_bf16 = (const uint16_t*)plogits;
            for (uint32_t v = 0u; v < ctx->cfg.vocab_size; v++)
                out_logits[v] = q1_bf16_to_f32(log_bf16[v]);
        }
        if (st_en) ctx->stats.linear_ns += now_ns() - t0;
    }
    return Q1_OK;
}

static Q1_Status v4_forward(Q1_LlmCtx ctx, const int32_t* tokens,
                            uint32_t n_tokens, float* out_logits) {
    g_v4_err[0] = '\0';
    if (!ctx || !tokens || n_tokens == 0u)
        return set_err(Q1_EINVAL, "invalid forward arguments");
    if (ctx->pos > ctx->cfg.max_seq_len || n_tokens > ctx->cfg.max_seq_len - ctx->pos)
        return set_err(Q1_EINVAL, "context overflow: pos=%u + n_tokens=%u > max_seq_len=%u",
                       ctx->pos, n_tokens, ctx->cfg.max_seq_len);
    for (uint32_t i = 0u; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= ctx->cfg.vocab_size)
            return set_err(Q1_EINVAL, "token[%u]=%d out of vocab range [0, %u)",
                           i, (int)tokens[i], ctx->cfg.vocab_size);
    }

    uint64_t call_start = ctx->enable_stats ? now_ns() : 0u;
    uint32_t done = 0u;
    while (done < n_tokens) {
        uint32_t rem   = n_tokens - done;
        uint32_t batch = rem < ctx->cfg.max_batch_len ? rem : ctx->cfg.max_batch_len;
        /* 切换点与调用方的 chunk 边界无关，保证同一前缀用同一套 Attention。 */
        uint32_t len = ctx->pos + done + 1;
        if (len < ctx->attn.first_len && batch > ctx->attn.first_len - len)
            batch = ctx->attn.first_len - len;
        int is_last    = (done + batch == n_tokens);
        Q1_Status st   = forward_chunk(ctx, tokens + done, batch, ctx->pos + done,
                                       is_last ? out_logits : NULL);
        if (st != Q1_OK)
            return st;
        done += batch;
    }

    ctx->pos += n_tokens;
    if (ctx->enable_stats) {
        uint64_t elapsed = now_ns() - call_start;
        if (n_tokens == 1u) {
            ctx->stats.decode_tokens += 1u;
            ctx->stats.decode_ns     += elapsed;
        } else {
            ctx->stats.prefill_tokens += n_tokens;
            ctx->stats.prefill_ns     += elapsed;
        }
    }
    return Q1_OK;
}

/* ---------------- 分词与采样生成 ---------------- */

static Q1_Status v4_tokenize(const Q1_LlmCtx ctx, const char* text, int parse_special,
                             int32_t* out_ids, uint32_t capacity, uint32_t* out_count) {
    g_v4_err[0] = '\0';
    if (!ctx)
        return set_err(Q1_EINVAL, "model is NULL");
    Q1_Status st = Q1_BpeEncode(ctx->bpe, text, parse_special, out_ids, capacity, out_count);
    if (st != Q1_OK)
        return set_err(st, "tokenization failed or token buffer too small");
    return Q1_OK;
}

static Q1_Status v4_token_bytes(const Q1_LlmCtx ctx, int32_t token_id,
                                const char** out_bytes, size_t* out_len) {
    g_v4_err[0] = '\0';
    if (!ctx)
        return set_err(Q1_EINVAL, "model is NULL");
    Q1_Status st = Q1_BpeDecodeToken(ctx->bpe, token_id, out_bytes, out_len);
    if (st != Q1_OK)
        return set_err(st, "invalid token_id %d", (int)token_id);
    return Q1_OK;
}

static int v4_is_eog(const Q1_LlmCtx ctx, int32_t token_id) {
    return ctx ? Q1_BpeIsEog(ctx->bpe, token_id) : 0;
}

static uint64_t rng_next(uint64_t* state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

static float rng_f32(uint64_t* state) {
    return (float)((rng_next(state) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

typedef struct {
    uint32_t id;
    float    prob;
} ProbItem;

static int cmp_prob_desc(const void* a, const void* b) {
    float pa = ((const ProbItem*)a)->prob;
    float pb = ((const ProbItem*)b)->prob;
    return (pa < pb) ? 1 : (pa > pb ? -1 : 0);
}

static int32_t sample_token(float* logits, uint32_t vocab,
                            const int32_t* history, uint32_t hist_len,
                            const Q1_LlmGenParams* params, uint64_t* rng_state) {
    if (params->repeat_penalty > 1.0f && hist_len > 0u) {
        uint32_t start = (params->repeat_last_n > 0u && hist_len > params->repeat_last_n)
                       ? (hist_len - params->repeat_last_n) : 0u;
        for (uint32_t i = start; i < hist_len; i++) {
            int32_t tid = history[i];
            if (tid >= 0 && (uint32_t)tid < vocab) {
                if (logits[tid] > 0.0f) logits[tid] /= params->repeat_penalty;
                else                    logits[tid] *= params->repeat_penalty;
            }
        }
    }

    if (params->temperature <= 0.0f) {
        uint32_t best = 0u;
        for (uint32_t i = 1u; i < vocab; i++)
            if (logits[i] > logits[best])
                best = i;
        return (int32_t)best;
    }

    float inv_temp = 1.0f / params->temperature;
    float max_l = -INFINITY;
    for (uint32_t i = 0u; i < vocab; i++) {
        logits[i] *= inv_temp;
        if (logits[i] > max_l)
            max_l = logits[i];
    }

    uint32_t k = (params->top_k > 0u && params->top_k < vocab) ? params->top_k : vocab;
    ProbItem* items = malloc((size_t)vocab * sizeof *items);
    if (!items) {
        uint32_t best = 0u;
        for (uint32_t i = 1u; i < vocab; i++)
            if (logits[i] > logits[best])
                best = i;
        return (int32_t)best;
    }

    double sum = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        float p = expf(logits[i] - max_l);
        items[i].id   = i;
        items[i].prob = p;
        sum += (double)p;
    }
    float inv_sum = (float)(1.0 / sum);
    for (uint32_t i = 0u; i < vocab; i++)
        items[i].prob *= inv_sum;

    qsort(items, vocab, sizeof *items, cmp_prob_desc);

    uint32_t cut = k;
    if (params->top_p > 0.0f && params->top_p < 1.0f) {
        float cum = 0.0f;
        cut = 0u;
        for (uint32_t i = 0u; i < k; i++) {
            cum += items[i].prob;
            cut = i + 1u;
            if (cum >= params->top_p)
                break;
        }
    }

    float norm = 0.0f;
    for (uint32_t i = 0u; i < cut; i++)
        norm += items[i].prob;
    float r = rng_f32(rng_state) * norm;
    float acc = 0.0f;
    int32_t chosen = (int32_t)items[0].id;
    for (uint32_t i = 0u; i < cut; i++) {
        acc += items[i].prob;
        if (r <= acc) {
            chosen = (int32_t)items[i].id;
            break;
        }
    }
    free(items);
    return chosen;
}

static Q1_Status v4_generate(Q1_LlmCtx ctx, const char* prompt,
                             const Q1_LlmGenParams* params,
                             Q1_LlmTokenCallback on_token, void* user_data,
                             uint32_t* out_generated) {
    g_v4_err[0] = '\0';
    if (out_generated)
        *out_generated = 0u;
    if (!ctx || !prompt)
        return set_err(Q1_EINVAL, "invalid generate arguments");

    Q1_LlmGenParams p;
    Q1_LlmGenParamsInit(&p);
    if (params)
        p = *params;

    char* formatted = NULL;
    const char* text = prompt;
    if (p.use_chat_template) {
        const char* prefix = "<|im_start|>user\n";
        const char* suffix = "<|im_end|>\n<|im_start|>assistant\n";
        size_t len = strlen(prefix) + strlen(prompt) + strlen(suffix) + 1u;
        formatted = malloc(len);
        if (!formatted)
            return set_err(Q1_ENOMEM, "OOM formatting chat prompt");
        snprintf(formatted, len, "%s%s%s", prefix, prompt, suffix);
        text = formatted;
    }

    int32_t* ids = malloc((size_t)ctx->cfg.max_seq_len * sizeof(int32_t));
    if (!ids) {
        free(formatted);
        return set_err(Q1_ENOMEM, "OOM allocating token buffer");
    }

    uint32_t prompt_len = 0u;
    Q1_Status st = v4_tokenize(ctx, text, p.use_chat_template, ids, ctx->cfg.max_seq_len, &prompt_len);
    free(formatted);
    if (st != Q1_OK) {
        free(ids);
        return st;
    }
    if (prompt_len == 0u) {
        free(ids);
        return set_err(Q1_EINVAL, "prompt tokenized to 0 tokens");
    }

    if (!ctx->sample_logits) {
        ctx->sample_logits = malloc((size_t)ctx->cfg.vocab_size * sizeof(float));
        if (!ctx->sample_logits) {
            free(ids);
            return set_err(Q1_ENOMEM, "OOM allocating logits buffer");
        }
    }

    st = v4_forward(ctx, ids, prompt_len, p.max_new_tokens > 0u ? ctx->sample_logits : NULL);
    if (st != Q1_OK) {
        free(ids);
        return st;
    }

    uint64_t rng_state = p.seed ? p.seed : 42ull;
    uint32_t hist_len  = prompt_len;
    uint32_t generated = 0u;

    for (uint32_t step = 0u; step < p.max_new_tokens; step++) {
        int32_t next = sample_token(ctx->sample_logits, ctx->cfg.vocab_size,
                                    ids, hist_len, &p, &rng_state);
        if (v4_is_eog(ctx, next))
            break;

        const char* piece = NULL;
        size_t piece_len  = 0u;
        (void)v4_token_bytes(ctx, next, &piece, &piece_len);
        generated++;
        if (on_token && on_token(next, piece, piece_len, user_data) != 0)
            break;

        if (hist_len < ctx->cfg.max_seq_len)
            ids[hist_len++] = next;
        if (step + 1u == p.max_new_tokens || ctx->pos >= ctx->cfg.max_seq_len)
            break;

        st = v4_forward(ctx, &next, 1u, ctx->sample_logits);
        if (st != Q1_OK) {
            free(ids);
            return st;
        }
    }

    if (out_generated)
        *out_generated = generated;
    free(ids);
    return Q1_OK;
}

/* ---------------- 统计与导出入口 ---------------- */

static Q1_Status v4_get_stats(const Q1_LlmCtx ctx, Q1_LlmStats* out_stats) {
    if (!ctx || !out_stats)
        return Q1_EINVAL;
    *out_stats = ctx->stats;
    if (ctx->dops->submit_ns)
        out_stats->perf.hw_submit_ns = ctx->dops->submit_ns(ctx->drv);

    size_t hw_cnt = 0u;
    if (ctx->dops->perf_read(ctx->drv, out_stats->perf.hw_counters, Q1_MAX_HW_COUNTERS, &hw_cnt) == Q1_OK) {
        if (hw_cnt > Q1_MAX_HW_COUNTERS)
            hw_cnt = Q1_MAX_HW_COUNTERS;
        out_stats->perf.hw_counter_count = (uint32_t)hw_cnt;
        const Q1_PerfCounter* cyc = Q1_PerfFindCounter(out_stats->perf.hw_counters, hw_cnt, "cycles");
        if (cyc)
            out_stats->perf.hw_cycles = cyc->value;
    }
    return Q1_OK;
}

static void v4_reset_stats(Q1_LlmCtx ctx) {
    if (!ctx)
        return;
    uint64_t load_ns = ctx->stats.load_ns;
    memset(&ctx->stats, 0, sizeof ctx->stats);
    ctx->stats.load_ns = load_ns;
    if (ctx->dops->perf_reset)
        (void)ctx->dops->perf_reset(ctx->drv);
}

static const char* v4_last_error(void) {
    return g_v4_err;
}

static const Q1_LlmOps g_qwen3_q1v4_ops = {
    .open        = v4_open,
    .close       = v4_close,
    .get_config  = v4_get_config,
    .pos         = v4_pos,
    .reset       = v4_reset,
    .truncate    = v4_truncate,
    .forward     = v4_forward,
    .tokenize    = v4_tokenize,
    .token_bytes = v4_token_bytes,
    .is_eog      = v4_is_eog,
    .generate    = v4_generate,
    .get_stats   = v4_get_stats,
    .reset_stats = v4_reset_stats,
    .last_error  = v4_last_error
};

static const Q1_ModelPkg g_qwen3_q1v4_pkg = {
    .abi_version    = Q1_MODEL_ABI_VERSION,
    .task_kind      = Q1_TASK_LLM,
    .pkg_name       = "qwen3_q1v4",
    .model_family   = "qwen3",
    .required_hw_id = Q1_HW_ID_V4,
    .ops            = &g_qwen3_q1v4_ops
};

const Q1_ModelPkg* q1_model_pkg_get(void) {
    return &g_qwen3_q1v4_pkg;
}
