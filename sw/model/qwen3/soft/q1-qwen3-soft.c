/*
 * q1-qwen3-soft.c —— 纯 C11 软件平台 Qwen3 推理包 (q1_qwen3_soft.so)。
 *
 * 特点：
 * - required_hw_id = Q1_HW_ID_SOFT，零硬件驱动与 accel 依赖，不绑定特定 CPU 指令集；
 * - 逐张量基于 util/q1-quant Trait 表加载，天然兼容单一量化与任意层混合精度 GGUF；
 * - 既可作为无硬件环境下的通用推理实现，也作为 hw/v3、hw/v4 专用推理包的黄金精度参考基线。
 */

#define _POSIX_C_SOURCE 200809L

#include "../../llm.h"
#include "../../../util/q1-bpe.h"
#include "../../../util/q1-fp.h"
#include "../../../util/q1-gguf.h"
#include "../../../util/q1-quant.h"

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

static _Thread_local char g_soft_err[256];

static Q1_Status set_err(Q1_Status st, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_soft_err, sizeof g_soft_err, fmt, ap);
    va_end(ap);
    return st;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static void* alloc_aligned_64(size_t bytes) {
    size_t sz = Q1_ALIGN_UP(bytes ? bytes : 1u, 64u);
    void* p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0)
        return NULL;
    return p;
}

/* ---------------- 元素读写适配（兼容 F32 / F16 / BF16 激活工作区） ---------------- */

static inline float elem_get(const uint8_t* row_ptr, uint32_t i, Q1_DType dt) {
    if (dt == Q1_DTYPE_F32)
        return ((const float*)row_ptr)[i];
    uint16_t raw = ((const uint16_t*)row_ptr)[i];
    return dt == Q1_DTYPE_F16 ? q1_fp16_to_f32(raw) : q1_bf16_to_f32(raw);
}

static inline void elem_set(uint8_t* row_ptr, uint32_t i, Q1_DType dt, float v) {
    if (dt == Q1_DTYPE_F32) {
        ((float*)row_ptr)[i] = v;
        return;
    }
    ((uint16_t*)row_ptr)[i] = dt == Q1_DTYPE_F16 ? q1_f32_to_fp16(v) : q1_f32_to_bf16(v);
}

/* ---------------- 模型数据结构 ---------------- */

typedef struct {
    float* attn_norm;
    float* ffn_norm;
    float* q_norm;
    float* k_norm;

    Q1_SoftWeight wq, wk, wv, wo;
    Q1_SoftWeight w_gate, w_up, w_down;
} Qwen3SoftLayer;

struct q1_llm_ctx {
    Q1_Bpe* bpe;

    Q1_LlmConfig cfg;
    int          enable_stats;
    uint32_t     kv_dim;
    float        eps;
    float        rope_base;
    float        rope_freq_scale;
    float        rope_mscale;
    int32_t      rope_corr0;
    int32_t      rope_corr1;
    int          rope_yarn;

    /* Token Embedding 原始块与格式（支持任意已注册格式按行反量化） */
    uint32_t      emb_type;
    size_t        emb_row_bytes;
    uint8_t*      emb_raw;
    float*        final_norm;
    Q1_SoftWeight lm_head;
    Qwen3SoftLayer* layers;

    /* 激活工作区 Arena */
    uint8_t* ws;
    size_t stride_c;
    size_t stride_kv;
    size_t stride_ff;
    size_t stride_v;
    size_t off_x;
    size_t off_tmp;
    size_t off_norm;
    size_t off_q;
    size_t off_k;
    size_t off_v;
    size_t off_attn;
    size_t off_gate;
    size_t off_up;
    size_t off_logits;

    /* 线性层与 Embedding 复用临时缓存 */
    Q1_SoftScratch linear_scratch;
    float*         emb_row_f32;

    /* BF16 KV Cache 与预计算 RoPE 表 */
    uint16_t* k_cache;
    uint16_t* v_cache;
    float*    rope_cos;
    float*    rope_sin;
    float*    attn_scores;
    float*    sample_logits;

    uint32_t    pos;
    Q1_LlmStats stats;
};

/* ---------------- 核心算子 ---------------- */

static void embed_tokens(struct q1_llm_ctx* m, const int32_t* tokens, uint32_t rows, uint8_t* dst_base) {
    Q1_DType dt = m->cfg.compute_dtype;
    uint32_t C  = m->cfg.hidden_size;

    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t* src_row = m->emb_raw + (size_t)(uint32_t)tokens[r] * m->emb_row_bytes;
        uint8_t* dst_row       = dst_base + (size_t)r * m->stride_c;
        if (dt == Q1_DTYPE_F32) {
            (void)Q1_QuantDequantRow(m->emb_type, src_row, (float*)dst_row, C);
        } else {
            (void)Q1_QuantDequantRow(m->emb_type, src_row, m->emb_row_f32, C);
            for (uint32_t i = 0; i < C; i++)
                elem_set(dst_row, i, dt, m->emb_row_f32[i]);
        }
    }
}

static void rmsnorm_rows(const uint8_t* src_base, size_t src_stride,
                         uint8_t* dst_base, size_t dst_stride,
                         const float* weight, uint32_t rows, uint32_t cols,
                         float eps, Q1_DType dt) {
    if (dt == Q1_DTYPE_F32) {
        for (uint32_t r = 0; r < rows; r++) {
            const float* x = (const float*)(src_base + (size_t)r * src_stride);
            float* y       = (float*)(dst_base + (size_t)r * dst_stride);
            float sum = 0.0f;
            for (uint32_t i = 0; i < cols; i++)
                sum += x[i] * x[i];
            float inv_rms = 1.0f / sqrtf(sum / (float)cols + eps);
            for (uint32_t i = 0; i < cols; i++)
                y[i] = x[i] * inv_rms * weight[i];
        }
        return;
    }

    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t* x = src_base + (size_t)r * src_stride;
        uint8_t* y       = dst_base + (size_t)r * dst_stride;
        float sum = 0.0f;
        for (uint32_t i = 0; i < cols; i++) {
            float v = elem_get(x, i, dt);
            sum += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sum / (float)cols + eps);
        for (uint32_t i = 0; i < cols; i++) {
            float v = elem_get(x, i, dt) * inv_rms * weight[i];
            elem_set(y, i, dt, v);
        }
    }
}

static void qk_norm_and_rope(uint8_t* vec_base, size_t row_stride,
                             uint32_t rows, uint32_t n_heads, uint32_t head_dim,
                             const float* head_norm, float eps,
                             const float* rope_cos_tbl, const float* rope_sin_tbl,
                             uint32_t start_pos, Q1_DType dt) {
    uint32_t half = head_dim >> 1;

    if (dt == Q1_DTYPE_F32) {
        for (uint32_t r = 0; r < rows; r++) {
            float* row = (float*)(vec_base + (size_t)r * row_stride);
            const float* cos_p = rope_cos_tbl + (size_t)(start_pos + r) * half;
            const float* sin_p = rope_sin_tbl + (size_t)(start_pos + r) * half;

            for (uint32_t h = 0; h < n_heads; h++) {
                float* hd = row + (size_t)h * head_dim;
                float sum = 0.0f;
                for (uint32_t i = 0; i < head_dim; i++)
                    sum += hd[i] * hd[i];
                float inv_rms = 1.0f / sqrtf(sum / (float)head_dim + eps);
                for (uint32_t j = 0; j < half; j++) {
                    float a = hd[j] * inv_rms * head_norm[j];
                    float b = hd[j + half] * inv_rms * head_norm[j + half];
                    hd[j]        = a * cos_p[j] - b * sin_p[j];
                    hd[j + half] = a * sin_p[j] + b * cos_p[j];
                }
            }
        }
        return;
    }

    for (uint32_t r = 0; r < rows; r++) {
        uint8_t* row = vec_base + (size_t)r * row_stride;
        const float* cos_p = rope_cos_tbl + (size_t)(start_pos + r) * half;
        const float* sin_p = rope_sin_tbl + (size_t)(start_pos + r) * half;

        for (uint32_t h = 0; h < n_heads; h++) {
            uint32_t base = h * head_dim;
            float sum = 0.0f;
            for (uint32_t i = 0; i < head_dim; i++) {
                float v = elem_get(row, base + i, dt);
                sum += v * v;
            }
            float inv_rms = 1.0f / sqrtf(sum / (float)head_dim + eps);
            for (uint32_t j = 0; j < half; j++) {
                float a = elem_get(row, base + j, dt) * inv_rms * head_norm[j];
                float b = elem_get(row, base + j + half, dt) * inv_rms * head_norm[j + half];
                elem_set(row, base + j,        dt, a * cos_p[j] - b * sin_p[j]);
                elem_set(row, base + j + half, dt, a * sin_p[j] + b * cos_p[j]);
            }
        }
    }
}

static void causal_gqa_attention(struct q1_llm_ctx* m, uint32_t layer_idx,
                                 uint32_t start_pos, uint32_t rows,
                                 const uint8_t* q_base,
                                 const uint8_t* k_base,
                                 const uint8_t* v_base,
                                 uint8_t* attn_out_base) {
    uint32_t H      = m->cfg.n_heads;
    uint32_t Hk     = m->cfg.n_kv_heads;
    uint32_t HD     = m->cfg.head_dim;
    uint32_t kv_dim = m->kv_dim;
    uint32_t kv_mul = H / Hk;
    float scale     = 1.0f / sqrtf((float)HD);
    Q1_DType dt     = m->cfg.compute_dtype;

    uint16_t* layer_k = m->k_cache + (size_t)layer_idx * m->cfg.max_seq_len * kv_dim;
    uint16_t* layer_v = m->v_cache + (size_t)layer_idx * m->cfg.max_seq_len * kv_dim;

    for (uint32_t r = 0; r < rows; r++) {
        uint16_t* dst_k = layer_k + (size_t)(start_pos + r) * kv_dim;
        uint16_t* dst_v = layer_v + (size_t)(start_pos + r) * kv_dim;
        const uint8_t* src_k = k_base + (size_t)r * m->stride_kv;
        const uint8_t* src_v = v_base + (size_t)r * m->stride_kv;
        if (dt == Q1_DTYPE_BF16) {
            memcpy(dst_k, src_k, (size_t)kv_dim * sizeof(uint16_t));
            memcpy(dst_v, src_v, (size_t)kv_dim * sizeof(uint16_t));
        } else {
            for (uint32_t i = 0; i < kv_dim; i++) {
                dst_k[i] = q1_f32_to_bf16(elem_get(src_k, i, dt));
                dst_v[i] = q1_f32_to_bf16(elem_get(src_v, i, dt));
            }
        }
    }

    float* scores = m->attn_scores;
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t cur_pos = start_pos + r;
        const uint8_t* q_row = q_base + (size_t)r * m->stride_c;
        uint8_t* y_row       = attn_out_base + (size_t)r * m->stride_c;

        for (uint32_t h = 0; h < H; h++) {
            uint32_t kvh = h / kv_mul;
            float q_local[256];
            const float* q_vec = NULL;
            if (dt == Q1_DTYPE_F32) {
                q_vec = (const float*)q_row + (size_t)h * HD;
            } else {
                for (uint32_t i = 0; i < HD; i++)
                    q_local[i] = elem_get(q_row, h * HD + i, dt);
                q_vec = q_local;
            }

            float max_score = -INFINITY;
            for (uint32_t t = 0; t <= cur_pos; t++) {
                const uint16_t* k_vec = layer_k + (size_t)t * kv_dim + (size_t)kvh * HD;
                float dot = 0.0f;
                for (uint32_t i = 0; i < HD; i++)
                    dot += q_vec[i] * q1_bf16_to_f32(k_vec[i]);
                float sc = dot * scale;
                scores[t] = sc;
                if (sc > max_score)
                    max_score = sc;
            }

            float sum_exp = 0.0f;
            for (uint32_t t = 0; t <= cur_pos; t++) {
                float p = expf(scores[t] - max_score);
                scores[t] = p;
                sum_exp += p;
            }
            float inv_sum = 1.0f / sum_exp;

            float out_acc[256] = {0};
            for (uint32_t t = 0; t <= cur_pos; t++) {
                float prob = scores[t] * inv_sum;
                const uint16_t* v_vec = layer_v + (size_t)t * kv_dim + (size_t)kvh * HD;
                for (uint32_t i = 0; i < HD; i++)
                    out_acc[i] += prob * q1_bf16_to_f32(v_vec[i]);
            }

            if (dt == Q1_DTYPE_F32) {
                memcpy((float*)y_row + (size_t)h * HD, out_acc, (size_t)HD * sizeof(float));
            } else {
                for (uint32_t i = 0; i < HD; i++)
                    elem_set(y_row, h * HD + i, dt, out_acc[i]);
            }
        }
    }
}

/* ---------------- 模型加载与生命周期 ---------------- */

typedef struct {
    void*  data;
    size_t cap;
} ScratchBuf;

static Q1_Status scratch_ensure(ScratchBuf* s, size_t need) {
    if (need <= s->cap)
        return Q1_OK;
    void* next = realloc(s->data, need);
    if (!next)
        return Q1_ENOMEM;
    s->data = next;
    s->cap  = need;
    return Q1_OK;
}

static Q1_Status load_soft_weight(const Q1_Gguf* gguf, ScratchBuf* scratch,
                                  Q1_SoftWeight* out_w,
                                  uint32_t in_features, uint32_t out_features,
                                  const char* fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);

    const Q1_GgufTensor* t = Q1_GgufFindTensor(gguf, name);
    if (!t || t->rank != 2u || t->dims[0] != in_features || t->dims[1] != out_features) {
        return set_err(Q1_EINVAL, "missing or invalid 2D tensor '%s' (expected %u->%u)",
                       name, in_features, out_features);
    }
    if (!Q1_QuantFind(t->type)) {
        return set_err(Q1_ENOTSUP, "unsupported tensor format %u for '%s'", t->type, name);
    }

    Q1_Status st = scratch_ensure(scratch, t->bytes);
    if (st != Q1_OK)
        return set_err(st, "out of memory reading tensor '%s' (%zu bytes)", name, t->bytes);

    st = Q1_GgufReadTensor(gguf, t, scratch->data, scratch->cap);
    if (st != Q1_OK)
        return set_err(st, "Q1_GgufReadTensor('%s'): %s", name, Q1_StatusString(st));

    st = Q1_SoftWeightInit(out_w, t->type, in_features, out_features, scratch->data, t->bytes);
    if (st != Q1_OK)
        return set_err(st, "Q1_SoftWeightInit('%s'): %s", name, Q1_StatusString(st));
    return Q1_OK;
}

static Q1_Status init_rope_tables(struct q1_llm_ctx* m) {
    uint32_t half = m->cfg.head_dim >> 1;
    uint32_t max_seq = m->cfg.max_seq_len;
    m->rope_cos = malloc((size_t)max_seq * half * sizeof(float));
    m->rope_sin = malloc((size_t)max_seq * half * sizeof(float));
    if (!m->rope_cos || !m->rope_sin)
        return set_err(Q1_ENOMEM, "out of memory for RoPE tables");

    for (uint32_t pos = 0; pos < max_seq; pos++) {
        for (uint32_t j = 0; j < half; j++) {
            float theta_extrap = (float)pos *
                                 powf(m->rope_base, -2.0f * (float)j / (float)m->cfg.head_dim);
            float theta = m->rope_freq_scale * theta_extrap;
            if (m->rope_yarn) {
                float span = (float)(m->rope_corr1 - m->rope_corr0);
                float denom = span > 0.001f ? span : 0.001f;
                float y = ((float)j - (float)m->rope_corr0) / denom;
                float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
                theta = (m->rope_freq_scale * theta_extrap) * (1.0f - ramp) + theta_extrap * ramp;
            }
            m->rope_cos[(size_t)pos * half + j] = cosf(theta) * m->rope_mscale;
            m->rope_sin[(size_t)pos * half + j] = sinf(theta) * m->rope_mscale;
        }
    }
    return Q1_OK;
}

static void soft_close(Q1_LlmCtx m) {
    if (!m)
        return;
    if (m->layers) {
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            Qwen3SoftLayer* blk = &m->layers[l];
            Q1_SoftWeightFree(&blk->wq);
            Q1_SoftWeightFree(&blk->wk);
            Q1_SoftWeightFree(&blk->wv);
            Q1_SoftWeightFree(&blk->wo);
            Q1_SoftWeightFree(&blk->w_gate);
            Q1_SoftWeightFree(&blk->w_up);
            Q1_SoftWeightFree(&blk->w_down);
            free(blk->attn_norm);
            free(blk->ffn_norm);
            free(blk->q_norm);
            free(blk->k_norm);
        }
        free(m->layers);
    }
    Q1_SoftWeightFree(&m->lm_head);
    Q1_SoftScratchFree(&m->linear_scratch);
    free(m->ws);
    free(m->emb_raw);
    free(m->emb_row_f32);
    free(m->final_norm);
    free(m->k_cache);
    free(m->v_cache);
    free(m->rope_cos);
    free(m->rope_sin);
    free(m->attn_scores);
    free(m->sample_logits);
    Q1_BpeDestroy(m->bpe);
    free(m);
}

static Q1_Status soft_open(Q1_Driver drv, const Q1_DrvOps* drv_ops,
                           const char* model_path, const Q1_LlmOptions* opts,
                           Q1_LlmCtx* out_ctx) {
    (void)drv;
    (void)drv_ops;
    g_soft_err[0] = '\0';
    if (out_ctx)
        *out_ctx = NULL;
    if (!model_path || !out_ctx)
        return set_err(Q1_EINVAL, "invalid open arguments");

    uint64_t t_start = now_ns();

    Q1_LlmOptions effective_opts;
    Q1_LlmOptionsInit(&effective_opts);
    if (opts)
        effective_opts = *opts;

    Q1_DType dt = effective_opts.compute_dtype;
    if (dt != Q1_DTYPE_BF16 && dt != Q1_DTYPE_F32 && dt != Q1_DTYPE_F16)
        return set_err(Q1_ENOTSUP, "unsupported compute_dtype %d for qwen3_soft", (int)dt);

    struct q1_llm_ctx* m = calloc(1, sizeof *m);
    if (!m)
        return set_err(Q1_ENOMEM, "out of memory");
    m->cfg.compute_dtype = dt;
    m->enable_stats      = effective_opts.enable_stats;

    Q1_Gguf* gguf = NULL;
    ScratchBuf scratch = { NULL, 0 };

    Q1_Status st = Q1_GgufOpen(model_path, &gguf);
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

    uint32_t val_len = 0;
    if (Q1_GgufGetU32(gguf, "qwen3.block_count", &m->cfg.n_layers) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.embedding_length", &m->cfg.hidden_size) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.feed_forward_length", &m->cfg.ffn_size) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.head_count", &m->cfg.n_heads) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.head_count_kv", &m->cfg.n_kv_heads) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.key_length", &m->cfg.head_dim) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.attention.value_length", &val_len) != Q1_OK ||
        Q1_GgufGetU32(gguf, "qwen3.context_length", &m->cfg.train_ctx_len) != Q1_OK ||
        Q1_GgufGetF32(gguf, "qwen3.attention.layer_norm_rms_epsilon", &m->eps) != Q1_OK ||
        Q1_GgufGetF32(gguf, "qwen3.rope.freq_base", &m->rope_base) != Q1_OK) {
        st = set_err(Q1_EINVAL, "missing required Qwen3 GGUF metadata keys");
        goto fail;
    }

    const Q1_GgufTensor* emb = Q1_GgufFindTensor(gguf, "token_embd.weight");
    if (!emb || emb->rank != 2u || !Q1_QuantFind(emb->type) ||
        emb->dims[0] != m->cfg.hidden_size || emb->dims[1] == 0u || emb->dims[1] > QWEN3_MAX_VOCAB) {
        st = set_err(Q1_EINVAL, "missing or invalid token_embd.weight");
        goto fail;
    }
    m->cfg.vocab_size = (uint32_t)emb->dims[1];
    m->emb_type       = emb->type;
    st = Q1_QuantRowBytes(emb->type, m->cfg.hidden_size, &m->emb_row_bytes);
    if (st != Q1_OK) {
        set_err(st, "invalid token_embd.weight row geometry");
        goto fail;
    }

    if (m->cfg.n_layers == 0u || m->cfg.n_layers > QWEN3_MAX_LAYERS ||
        m->cfg.n_heads == 0u || m->cfg.n_heads > QWEN3_MAX_HEADS ||
        m->cfg.n_kv_heads == 0u || (m->cfg.n_heads % m->cfg.n_kv_heads) != 0u ||
        m->cfg.head_dim == 0u || m->cfg.head_dim > 256u || (m->cfg.head_dim % 2u) != 0u ||
        val_len != m->cfg.head_dim ||
        (uint64_t)m->cfg.n_heads * m->cfg.head_dim != m->cfg.hidden_size ||
        m->eps <= 0.0f || m->rope_base <= 0.0f) {
        st = set_err(Q1_EINVAL, "unsupported or inconsistent Qwen3 dimensions");
        goto fail;
    }
    m->kv_dim = m->cfg.n_kv_heads * m->cfg.head_dim;

    /* 可选 YaRN / 线性 RoPE 缩放参数 */
    float rope_factor = 1.0f;
    (void)Q1_GgufGetF32(gguf, "qwen3.rope.scaling.factor", &rope_factor);
    if (rope_factor <= 0.0f)
        rope_factor = 1.0f;
    m->rope_freq_scale = 1.0f / rope_factor;
    m->rope_mscale     = 1.0f;
    m->rope_corr0      = 0;
    m->rope_corr1      = (int32_t)m->cfg.head_dim - 1;

    const char* rope_type = NULL;
    if (Q1_GgufGetStr(gguf, "qwen3.rope.scaling.type", &rope_type) == Q1_OK &&
        strcmp(rope_type, "yarn") == 0) {
        uint32_t orig_ctx = m->cfg.train_ctx_len;
        (void)Q1_GgufGetU32(gguf, "qwen3.rope.scaling.original_context_length", &orig_ctx);
        if (orig_ctx > 0u) {
            m->rope_yarn = 1;
            double hd = (double)m->cfg.head_dim;
            double base = (double)m->rope_base;
            double s0 = floor(hd * log((double)orig_ctx / (64.0 * QWEN3_PI)) / (2.0 * log(base)));
            double s1 = ceil(hd * log((double)orig_ctx / (2.0 * QWEN3_PI)) / (2.0 * log(base)));
            m->rope_corr0  = s0 < 0.0 ? 0 : (s0 >= hd ? (int32_t)hd - 1 : (int32_t)s0);
            m->rope_corr1  = s1 < 0.0 ? 0 : (s1 >= hd ? (int32_t)hd - 1 : (int32_t)s1);
            m->rope_mscale = 1.0f + 0.1f * logf(rope_factor);
        }
    }

    uint32_t seq_len = effective_opts.max_seq_len;
    if (seq_len == 0u)
        seq_len = m->cfg.train_ctx_len < 1024u ? m->cfg.train_ctx_len : 1024u;
    if (seq_len > m->cfg.train_ctx_len) {
        st = set_err(Q1_EINVAL, "max_seq_len (%u) exceeds model train_ctx_len (%u)",
                     seq_len, m->cfg.train_ctx_len);
        goto fail;
    }
    m->cfg.max_seq_len = seq_len;

    uint32_t batch_len = effective_opts.max_batch_len ? effective_opts.max_batch_len : 128u;
    if (batch_len > seq_len)
        batch_len = seq_len;
    m->cfg.max_batch_len = batch_len;

    st = Q1_BpeCreate(gguf, &m->bpe);
    if (st != Q1_OK) {
        set_err(st, "failed to initialize BPE tokenizer");
        goto fail;
    }

    st = Q1_GgufReadF32Tensor(gguf, &m->final_norm, m->cfg.hidden_size, "output_norm.weight");
    if (st != Q1_OK) {
        set_err(st, "failed to read output_norm.weight");
        goto fail;
    }

    m->emb_raw = malloc(emb->bytes);
    m->emb_row_f32 = malloc((size_t)m->cfg.hidden_size * sizeof(float));
    if (!m->emb_raw || !m->emb_row_f32) {
        st = set_err(Q1_ENOMEM, "out of memory for token_embd.weight");
        goto fail;
    }
    st = Q1_GgufReadTensor(gguf, emb, m->emb_raw, emb->bytes);
    if (st != Q1_OK) {
        set_err(st, "Q1_GgufReadTensor('token_embd.weight'): %s", Q1_StatusString(st));
        goto fail;
    }

    /* 优先加载独立的 output.weight，否则与 token_embd.weight 共享词表权重。 */
    if (Q1_GgufFindTensor(gguf, "output.weight")) {
        st = load_soft_weight(gguf, &scratch, &m->lm_head,
                              m->cfg.hidden_size, m->cfg.vocab_size, "output.weight");
    } else {
        st = Q1_SoftWeightInit(&m->lm_head, emb->type,
                               m->cfg.hidden_size, m->cfg.vocab_size,
                               m->emb_raw, emb->bytes);
        if (st != Q1_OK)
            set_err(st, "Q1_SoftWeightInit('token_embd.weight'): %s", Q1_StatusString(st));
    }
    if (st != Q1_OK)
        goto fail;

    m->layers = calloc(m->cfg.n_layers, sizeof *m->layers);
    if (!m->layers) {
        st = set_err(Q1_ENOMEM, "out of memory for layers");
        goto fail;
    }

    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        Qwen3SoftLayer* blk = &m->layers[l];
        if (Q1_GgufReadF32Tensor(gguf, &blk->attn_norm, m->cfg.hidden_size,
                                 "blk.%u.attn_norm.weight", l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->ffn_norm, m->cfg.hidden_size,
                                 "blk.%u.ffn_norm.weight", l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->q_norm, m->cfg.head_dim,
                                 "blk.%u.attn_q_norm.weight", l) != Q1_OK ||
            Q1_GgufReadF32Tensor(gguf, &blk->k_norm, m->cfg.head_dim,
                                 "blk.%u.attn_k_norm.weight", l) != Q1_OK) {
            st = set_err(Q1_EINVAL, "failed to load norm weights for layer %u", l);
            goto fail;
        }

        if ((st = load_soft_weight(gguf, &scratch, &blk->wq,     m->cfg.hidden_size, m->cfg.hidden_size, "blk.%u.attn_q.weight", l)) != Q1_OK ||
            (st = load_soft_weight(gguf, &scratch, &blk->wk,     m->cfg.hidden_size, m->kv_dim,          "blk.%u.attn_k.weight", l)) != Q1_OK ||
            (st = load_soft_weight(gguf, &scratch, &blk->wv,     m->cfg.hidden_size, m->kv_dim,          "blk.%u.attn_v.weight", l)) != Q1_OK ||
            (st = load_soft_weight(gguf, &scratch, &blk->wo,     m->cfg.hidden_size, m->cfg.hidden_size, "blk.%u.attn_output.weight", l)) != Q1_OK ||
            (st = load_soft_weight(gguf, &scratch, &blk->w_gate, m->cfg.hidden_size, m->cfg.ffn_size,    "blk.%u.ffn_gate.weight", l)) != Q1_OK ||
            (st = load_soft_weight(gguf, &scratch, &blk->w_up,   m->cfg.hidden_size, m->cfg.ffn_size,    "blk.%u.ffn_up.weight", l)) != Q1_OK ||
            (st = load_soft_weight(gguf, &scratch, &blk->w_down, m->cfg.ffn_size,    m->cfg.hidden_size, "blk.%u.ffn_down.weight", l)) != Q1_OK) {
            goto fail;
        }
    }

    free(scratch.data);
    scratch.data = NULL;
    scratch.cap  = 0;
    Q1_GgufClose(gguf);
    gguf = NULL;

    /* 规划激活工作区 Arena（64B Cache Line 对齐） */
    size_t sub_align = 64u;
    m->stride_c  = Q1_DefaultStride(m->cfg.hidden_size, dt);
    m->stride_kv = Q1_DefaultStride(m->kv_dim,          dt);
    m->stride_ff = Q1_DefaultStride(m->cfg.ffn_size,    dt);
    m->stride_v  = Q1_DefaultStride(m->cfg.vocab_size,  dt);

    size_t ws_bytes = 0u;
    m->off_x      = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_tmp    = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_norm   = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_q      = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_k      = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_kv, sub_align);
    m->off_v      = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_kv, sub_align);
    m->off_attn   = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_gate   = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_ff, sub_align);
    m->off_up     = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_ff, sub_align);
    m->off_logits = ws_bytes; ws_bytes += Q1_ALIGN_UP(m->stride_v,                      sub_align);

    m->ws = alloc_aligned_64(ws_bytes);
    if (!m->ws) {
        st = set_err(Q1_ENOMEM, "out of memory for workspace (%zu bytes)", ws_bytes);
        goto fail;
    }

    size_t kv_elems = (size_t)m->cfg.n_layers * seq_len * m->kv_dim;
    m->k_cache     = calloc(kv_elems, sizeof(uint16_t));
    m->v_cache     = calloc(kv_elems, sizeof(uint16_t));
    m->attn_scores = malloc((size_t)seq_len * sizeof(float));
    if (!m->k_cache || !m->v_cache || !m->attn_scores) {
        st = set_err(Q1_ENOMEM, "out of memory for KV cache");
        goto fail;
    }

    st = init_rope_tables(m);
    if (st != Q1_OK)
        goto fail;

    m->stats.load_ns = now_ns() - t_start;
    *out_ctx = m;
    return Q1_OK;

fail:
    free(scratch.data);
    Q1_GgufClose(gguf);
    soft_close(m);
    return st;
}

static void soft_get_config(const Q1_LlmCtx m, Q1_LlmConfig* out_cfg) {
    if (m && out_cfg)
        *out_cfg = m->cfg;
}

static uint32_t soft_pos(const Q1_LlmCtx m) {
    return m ? m->pos : 0u;
}

static void soft_reset(Q1_LlmCtx m) {
    if (m)
        m->pos = 0u;
}

static Q1_Status soft_truncate(Q1_LlmCtx m, uint32_t pos) {
    g_soft_err[0] = '\0';
    if (!m || pos > m->pos)
        return set_err(Q1_EINVAL, "invalid truncate position %u (current pos %u)",
                       pos, m ? m->pos : 0u);
    m->pos = pos;
    return Q1_OK;
}

/* ---------------- 前向推理 ---------------- */

static Q1_Status forward_chunk(struct q1_llm_ctx* m,
                               const int32_t* tokens,
                               uint32_t rows,
                               uint32_t start_pos,
                               float* out_logits) {
    Q1_DType dt   = m->cfg.compute_dtype;
    uint8_t* base = m->ws;
    int st_en     = m->enable_stats;
    uint64_t t0   = 0;
    Q1_Perf* perf = st_en ? &m->stats.perf : NULL;

    uint8_t* px      = base + m->off_x;
    uint8_t* ptmp    = base + m->off_tmp;
    uint8_t* pnorm   = base + m->off_norm;
    uint8_t* pq      = base + m->off_q;
    uint8_t* pk      = base + m->off_k;
    uint8_t* pv      = base + m->off_v;
    uint8_t* pattn   = base + m->off_attn;
    uint8_t* pgate   = base + m->off_gate;
    uint8_t* pup     = base + m->off_up;
    uint8_t* plogits = base + m->off_logits;

    Q1_SoftPostOp post_silu     = { NULL, Q1_SOFT_ACT_SILU, Q1_SOFT_FUSE_NONE, NULL, 0u };
    Q1_SoftPostOp post_mul_gate = { NULL, Q1_SOFT_ACT_NONE, Q1_SOFT_FUSE_MUL,  pgate, m->stride_ff };
    Q1_SoftPostOp post_add_x    = { NULL, Q1_SOFT_ACT_NONE, Q1_SOFT_FUSE_ADD,  px,    m->stride_c };
    Q1_SoftPostOp post_add_tmp  = { NULL, Q1_SOFT_ACT_NONE, Q1_SOFT_FUSE_ADD,  ptmp,  m->stride_c };

    /* 1. Token Embedding */
    if (st_en) t0 = now_ns();
    embed_tokens(m, tokens, rows, px);
    if (st_en) m->stats.embed_ns += now_ns() - t0;

    /* 2. Transformer Block 循环 */
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        const Qwen3SoftLayer* blk = &m->layers[l];

        if (st_en) t0 = now_ns();
        rmsnorm_rows(px, m->stride_c, pnorm, m->stride_c,
                     blk->attn_norm, rows, m->cfg.hidden_size, m->eps, dt);
        if (st_en) m->stats.norm_rope_ns += now_ns() - t0;

        if (st_en) t0 = now_ns();
        Q1_Status st = Q1_SoftLinear(&m->linear_scratch, &blk->wq, pnorm, dt, m->stride_c,
                                     pq, dt, m->stride_c, rows, NULL, perf);
        if (st == Q1_OK)
            st = Q1_SoftLinear(&m->linear_scratch, &blk->wk, pnorm, dt, m->stride_c,
                               pk, dt, m->stride_kv, rows, NULL, perf);
        if (st == Q1_OK)
            st = Q1_SoftLinear(&m->linear_scratch, &blk->wv, pnorm, dt, m->stride_c,
                               pv, dt, m->stride_kv, rows, NULL, perf);
        if (st_en) m->stats.linear_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "QKV linear failed at layer %u: %s", l, Q1_StatusString(st));

        if (st_en) t0 = now_ns();
        qk_norm_and_rope(pq, m->stride_c, rows,
                         m->cfg.n_heads, m->cfg.head_dim, blk->q_norm, m->eps,
                         m->rope_cos, m->rope_sin, start_pos, dt);
        qk_norm_and_rope(pk, m->stride_kv, rows,
                         m->cfg.n_kv_heads, m->cfg.head_dim, blk->k_norm, m->eps,
                         m->rope_cos, m->rope_sin, start_pos, dt);
        if (st_en) m->stats.norm_rope_ns += now_ns() - t0;

        if (st_en) t0 = now_ns();
        causal_gqa_attention(m, l, start_pos, rows, pq, pk, pv, pattn);
        if (st_en) m->stats.attn_ns += now_ns() - t0;

        if (st_en) t0 = now_ns();
        st = Q1_SoftLinear(&m->linear_scratch, &blk->wo, pattn, dt, m->stride_c,
                           ptmp, dt, m->stride_c, rows, &post_add_x, perf);
        if (st_en) m->stats.linear_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "WO linear failed at layer %u: %s", l, Q1_StatusString(st));

        if (st_en) t0 = now_ns();
        rmsnorm_rows(ptmp, m->stride_c, pnorm, m->stride_c,
                     blk->ffn_norm, rows, m->cfg.hidden_size, m->eps, dt);
        if (st_en) m->stats.norm_rope_ns += now_ns() - t0;

        if (st_en) t0 = now_ns();
        st = Q1_SoftLinear(&m->linear_scratch, &blk->w_gate, pnorm, dt, m->stride_c,
                           pgate, dt, m->stride_ff, rows, &post_silu, perf);
        if (st == Q1_OK)
            st = Q1_SoftLinear(&m->linear_scratch, &blk->w_up, pnorm, dt, m->stride_c,
                               pup, dt, m->stride_ff, rows, &post_mul_gate, perf);
        if (st == Q1_OK)
            st = Q1_SoftLinear(&m->linear_scratch, &blk->w_down, pup, dt, m->stride_ff,
                               px, dt, m->stride_c, rows, &post_add_tmp, perf);
        if (st_en) m->stats.linear_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "FFN linear failed at layer %u: %s", l, Q1_StatusString(st));
    }

    /* 3. Final RMSNorm + lm_head（仅末位 token） */
    if (out_logits) {
        const uint8_t* last_x = px + (size_t)(rows - 1u) * m->stride_c;
        if (st_en) t0 = now_ns();
        rmsnorm_rows(last_x, m->stride_c, pnorm, m->stride_c,
                     m->final_norm, 1u, m->cfg.hidden_size, m->eps, dt);
        if (st_en) m->stats.norm_rope_ns += now_ns() - t0;

        if (st_en) t0 = now_ns();
        Q1_Status st = Q1_SoftLinear(&m->linear_scratch, &m->lm_head, pnorm, dt, m->stride_c,
                                     plogits, dt, m->stride_v, 1u, NULL, perf);
        if (st_en) m->stats.linear_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "lm_head linear failed: %s", Q1_StatusString(st));

        if (dt == Q1_DTYPE_F32) {
            memcpy(out_logits, plogits, (size_t)m->cfg.vocab_size * sizeof(float));
        } else {
            for (uint32_t v = 0; v < m->cfg.vocab_size; v++)
                out_logits[v] = elem_get(plogits, v, dt);
        }
    }

    return Q1_OK;
}

static Q1_Status soft_forward(Q1_LlmCtx m, const int32_t* tokens,
                              uint32_t n_tokens, float* out_logits) {
    g_soft_err[0] = '\0';
    if (!m || !tokens || n_tokens == 0u)
        return set_err(Q1_EINVAL, "invalid forward arguments");
    if (m->pos > m->cfg.max_seq_len || n_tokens > m->cfg.max_seq_len - m->pos)
        return set_err(Q1_EINVAL, "context overflow: pos=%u + n_tokens=%u > max_seq_len=%u",
                       m->pos, n_tokens, m->cfg.max_seq_len);

    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= m->cfg.vocab_size)
            return set_err(Q1_EINVAL, "token[%u]=%d out of vocab range [0, %u)",
                           i, (int)tokens[i], m->cfg.vocab_size);
    }

    uint64_t call_start = m->enable_stats ? now_ns() : 0;
    uint32_t done = 0u;
    while (done < n_tokens) {
        uint32_t rem   = n_tokens - done;
        uint32_t batch = rem < m->cfg.max_batch_len ? rem : m->cfg.max_batch_len;
        int is_last    = (done + batch == n_tokens);

        Q1_Status st = forward_chunk(m, tokens + done, batch, m->pos + done,
                                     is_last ? out_logits : NULL);
        if (st != Q1_OK)
            return st;
        done += batch;
    }

    m->pos += n_tokens;
    if (m->enable_stats) {
        uint64_t elapsed = now_ns() - call_start;
        if (n_tokens == 1u) {
            m->stats.decode_tokens += 1u;
            m->stats.decode_ns     += elapsed;
        } else {
            m->stats.prefill_tokens += n_tokens;
            m->stats.prefill_ns     += elapsed;
        }
    }
    return Q1_OK;
}

/* ---------------- 分词与采样生成 ---------------- */

static Q1_Status soft_tokenize(const Q1_LlmCtx m, const char* text, int parse_special,
                               int32_t* out_ids, uint32_t capacity, uint32_t* out_count) {
    g_soft_err[0] = '\0';
    if (!m)
        return set_err(Q1_EINVAL, "model is NULL");
    Q1_Status st = Q1_BpeEncode(m->bpe, text, parse_special, out_ids, capacity, out_count);
    if (st != Q1_OK)
        return set_err(st, "tokenization failed or token buffer too small");
    return Q1_OK;
}

static Q1_Status soft_token_bytes(const Q1_LlmCtx m, int32_t token_id,
                                  const char** out_bytes, size_t* out_len) {
    g_soft_err[0] = '\0';
    if (!m)
        return set_err(Q1_EINVAL, "model is NULL");
    return Q1_BpeDecodeToken(m->bpe, token_id, out_bytes, out_len);
}

static int soft_is_eog(const Q1_LlmCtx m, int32_t token_id) {
    return m ? Q1_BpeIsEog(m->bpe, token_id) : 0;
}

static uint64_t xorshift64(uint64_t* state) {
    uint64_t x = *state ? *state : 0x9e3779b97f4a7c15ull;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

typedef struct {
    float    logit;
    uint32_t id;
} SampleCand;

static int cmp_cand_desc(const void* a, const void* b) {
    const SampleCand* ca = (const SampleCand*)a;
    const SampleCand* cb = (const SampleCand*)b;
    if (ca->logit < cb->logit) return 1;
    if (ca->logit > cb->logit) return -1;
    return (ca->id > cb->id) - (ca->id < cb->id);
}

static void heap_sift_down(SampleCand* h, uint32_t n, uint32_t idx) {
    for (;;) {
        uint32_t left = idx * 2u + 1u;
        if (left >= n)
            break;
        uint32_t smallest = left;
        uint32_t right = left + 1u;
        if (right < n && h[right].logit < h[left].logit)
            smallest = right;
        if (h[idx].logit <= h[smallest].logit)
            break;
        SampleCand tmp = h[idx];
        h[idx] = h[smallest];
        h[smallest] = tmp;
        idx = smallest;
    }
}

static void apply_repeat_penalty(float* logits, uint32_t vocab_size,
                                 const int32_t* recent, uint32_t recent_len,
                                 float penalty) {
    if (penalty <= 1.0f || !recent || recent_len == 0u)
        return;
    for (uint32_t i = 0; i < recent_len; i++) {
        int32_t tok = recent[i];
        if (tok < 0 || (uint32_t)tok >= vocab_size)
            continue;
        int seen = 0;
        for (uint32_t j = 0; j < i; j++) {
            if (recent[j] == tok) {
                seen = 1;
                break;
            }
        }
        if (seen)
            continue;
        float v = logits[tok];
        logits[tok] = (v > 0.0f) ? (v / penalty) : (v * penalty);
    }
}

static int32_t sample_token(struct q1_llm_ctx* m, const float* logits,
                            float temperature, uint32_t top_k, float top_p,
                            uint64_t* rng) {
    uint32_t V = m->cfg.vocab_size;
    if (temperature <= 0.0f) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < V; i++) {
            if (logits[i] > logits[best])
                best = i;
        }
        return (int32_t)best;
    }

    uint32_t n_cand = (top_k > 0u && top_k < V) ? top_k : V;
    SampleCand stack_cands[256];
    SampleCand* cands = stack_cands;
    if (n_cand > 256u) {
        cands = malloc((size_t)n_cand * sizeof(SampleCand));
        if (!cands) {
            uint32_t best = 0;
            for (uint32_t i = 1; i < V; i++) {
                if (logits[i] > logits[best])
                    best = i;
            }
            return (int32_t)best;
        }
    }

    if (n_cand < V) {
        for (uint32_t i = 0; i < n_cand; i++) {
            cands[i].logit = logits[i];
            cands[i].id    = i;
        }
        for (uint32_t i = n_cand / 2u; i > 0u; i--)
            heap_sift_down(cands, n_cand, i - 1u);
        for (uint32_t i = n_cand; i < V; i++) {
            if (logits[i] > cands[0].logit) {
                cands[0].logit = logits[i];
                cands[0].id    = i;
                heap_sift_down(cands, n_cand, 0u);
            }
        }
    } else {
        for (uint32_t i = 0; i < V; i++) {
            cands[i].logit = logits[i];
            cands[i].id    = i;
        }
    }
    qsort(cands, n_cand, sizeof(SampleCand), cmp_cand_desc);

    float inv_temp = 1.0f / temperature;
    float max_l = cands[0].logit * inv_temp;
    float* probs = m->sample_logits;
    float sum = 0.0f;
    for (uint32_t i = 0; i < n_cand; i++) {
        probs[i] = expf(cands[i].logit * inv_temp - max_l);
        sum += probs[i];
    }

    uint32_t n_keep = n_cand;
    float kept_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0f) {
        float cutoff = top_p * sum;
        float acc = 0.0f;
        n_keep = 0u;
        for (uint32_t i = 0; i < n_cand; i++) {
            acc += probs[i];
            n_keep = i + 1u;
            if (acc >= cutoff)
                break;
        }
        kept_sum = acc;
    }

    float r = (float)((xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0));
    float target = r * kept_sum;
    float cdf = 0.0f;
    int32_t picked = (int32_t)cands[n_keep - 1u].id;
    for (uint32_t i = 0; i < n_keep; i++) {
        cdf += probs[i];
        if (cdf >= target) {
            picked = (int32_t)cands[i].id;
            break;
        }
    }

    if (cands != stack_cands)
        free(cands);
    return picked;
}

static Q1_Status soft_generate(Q1_LlmCtx m, const char* prompt, const Q1_LlmGenParams* params,
                               Q1_LlmTokenCallback on_token, void* user_data,
                               uint32_t* out_generated) {
    g_soft_err[0] = '\0';
    if (out_generated)
        *out_generated = 0u;
    if (!m || !prompt)
        return set_err(Q1_EINVAL, "invalid generate arguments");

    Q1_LlmGenParams gp;
    Q1_LlmGenParamsInit(&gp);
    if (params)
        gp = *params;

    if (!m->sample_logits) {
        m->sample_logits = malloc((size_t)m->cfg.vocab_size * sizeof(float));
        if (!m->sample_logits)
            return set_err(Q1_ENOMEM, "out of memory for logits buffer");
    }

    char* formatted = NULL;
    const char* text = prompt;
    if (gp.use_chat_template) {
        static const char prefix[] = "<|im_start|>user\n";
        static const char suffix[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        size_t sz = (sizeof prefix - 1u) + strlen(prompt) + (sizeof suffix - 1u) + 1u;
        formatted = malloc(sz);
        if (!formatted)
            return set_err(Q1_ENOMEM, "out of memory for chat prompt");
        snprintf(formatted, sz, "%s%s%s", prefix, prompt, suffix);
        text = formatted;
    }

    uint32_t prompt_len = 0u;
    (void)Q1_BpeEncode(m->bpe, text, 1, NULL, 0, &prompt_len);
    if (prompt_len == 0u) {
        free(formatted);
        return set_err(Q1_EINVAL, "prompt encoded to zero tokens");
    }
    if (m->pos + prompt_len > m->cfg.max_seq_len) {
        free(formatted);
        return set_err(Q1_EINVAL, "prompt (%u tokens) exceeds remaining KV capacity (%u)",
                       prompt_len, m->cfg.max_seq_len - m->pos);
    }

    int32_t* ids = malloc((size_t)prompt_len * sizeof(int32_t));
    if (!ids) {
        free(formatted);
        return set_err(Q1_ENOMEM, "out of memory for prompt token IDs");
    }
    Q1_Status st = Q1_BpeEncode(m->bpe, text, 1, ids, prompt_len, &prompt_len);
    free(formatted);
    if (st != Q1_OK) {
        free(ids);
        return set_err(st, "failed to encode prompt");
    }

    float* logits = malloc((size_t)m->cfg.vocab_size * sizeof(float));
    if (!logits) {
        free(ids);
        return set_err(Q1_ENOMEM, "out of memory for logits");
    }

    st = soft_forward(m, ids, prompt_len, gp.max_new_tokens > 0u ? logits : NULL);
    if (st != Q1_OK) {
        free(ids);
        free(logits);
        return st;
    }

    uint32_t rep_win = (gp.repeat_penalty > 1.0f && gp.repeat_last_n > 0u) ? gp.repeat_last_n : 0u;
    int32_t* recent = NULL;
    uint32_t recent_len = 0u;
    uint32_t recent_pos = 0u;
    if (rep_win > 0u) {
        recent = malloc((size_t)rep_win * sizeof(int32_t));
        if (recent) {
            uint32_t start = prompt_len > rep_win ? (prompt_len - rep_win) : 0u;
            for (uint32_t i = start; i < prompt_len; i++) {
                recent[recent_pos] = ids[i];
                recent_pos = (recent_pos + 1u) % rep_win;
                if (recent_len < rep_win)
                    recent_len++;
            }
        }
    }
    free(ids);

    uint64_t rng = gp.seed;
    uint32_t generated = 0u;
    for (uint32_t step = 0; step < gp.max_new_tokens; step++) {
        if (recent)
            apply_repeat_penalty(logits, m->cfg.vocab_size, recent, recent_len, gp.repeat_penalty);
        int32_t next = sample_token(m, logits, gp.temperature, gp.top_k, gp.top_p, &rng);
        if (Q1_BpeIsEog(m->bpe, next))
            break;

        if (recent) {
            recent[recent_pos] = next;
            recent_pos = (recent_pos + 1u) % rep_win;
            if (recent_len < rep_win)
                recent_len++;
        }

        const char* piece = NULL;
        size_t piece_len  = 0u;
        st = Q1_BpeDecodeToken(m->bpe, next, &piece, &piece_len);
        if (st != Q1_OK) {
            free(recent);
            free(logits);
            return set_err(st, "BPE decode failed");
        }

        generated++;
        if (on_token && on_token(next, piece, piece_len, user_data) != 0)
            break;

        if (step + 1u == gp.max_new_tokens || m->pos >= m->cfg.max_seq_len)
            break;

        st = soft_forward(m, &next, 1u, logits);
        if (st != Q1_OK) {
            free(recent);
            free(logits);
            return st;
        }
    }

    free(recent);
    free(logits);
    if (out_generated)
        *out_generated = generated;
    return Q1_OK;
}

static Q1_Status soft_get_stats(const Q1_LlmCtx m, Q1_LlmStats* out_stats) {
    if (!m || !out_stats)
        return Q1_EINVAL;
    *out_stats = m->stats;
    return Q1_OK;
}

static void soft_reset_stats(Q1_LlmCtx m) {
    if (!m)
        return;
    uint64_t saved_load = m->stats.load_ns;
    memset(&m->stats, 0, sizeof m->stats);
    m->stats.load_ns = saved_load;
}

static const char* soft_last_error(void) {
    return g_soft_err;
}

static const Q1_LlmOps g_qwen3_soft_llm_ops = {
    .open        = soft_open,
    .close       = soft_close,
    .get_config  = soft_get_config,
    .pos         = soft_pos,
    .reset       = soft_reset,
    .truncate    = soft_truncate,
    .forward     = soft_forward,
    .tokenize    = soft_tokenize,
    .token_bytes = soft_token_bytes,
    .is_eog      = soft_is_eog,
    .generate    = soft_generate,
    .get_stats   = soft_get_stats,
    .reset_stats = soft_reset_stats,
    .last_error  = soft_last_error
};

static const Q1_ModelPkg g_qwen3_soft_pkg = {
    .abi_version    = Q1_MODEL_ABI_VERSION,
    .task_kind      = Q1_TASK_LLM,
    .pkg_name       = "qwen3_soft",
    .model_family   = "qwen3",
    .required_hw_id = Q1_HW_ID_SOFT,
    .ops            = &g_qwen3_soft_llm_ops
};

const Q1_ModelPkg* q1_model_pkg_get(void) {
    return &g_qwen3_soft_pkg;
}
