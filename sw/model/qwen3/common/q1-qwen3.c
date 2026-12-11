#define _POSIX_C_SOURCE 200809L

#include "q1-qwen3.h"
#include "../../../util/q1-fp.h"
#include "../../../util/q1-bpe.h"
#include "../../../util/q1-gguf.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define QWEN3_GROUP      128u
#define QWEN3_MAX_LAYERS 128u
#define QWEN3_MAX_HEADS  256u
#define QWEN3_MAX_VOCAB  (1u << 20)
#define QWEN3_PI         3.14159265358979323846

static _Thread_local char g_qwen3_err[256];

static Q1_Status set_err(Q1_Status st, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_qwen3_err, sizeof g_qwen3_err, fmt, ap);
    va_end(ap);
    return st;
}

const char* Q1_Qwen3LastError(void) {
    return g_qwen3_err;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

typedef struct {
    float* attn_norm;
    float* ffn_norm;
    float* q_norm;
    float* k_norm;

    Q1_Weight wq, wk, wv, wo;
    Q1_Weight w_gate, w_up, w_down;

    /* 针对 Decode (M=1) 预编译固化的命令流，推理循环直接零开销重放。 */
    Q1_Cmd cmd_qkv;
    Q1_Cmd cmd_wo;
    Q1_Cmd cmd_ffn;
} Qwen3Layer;

struct q1_qwen3 {
    Q1_Device dev;
    Q1_Caps caps;
    Q1_Bpe* bpe;

    Q1_Qwen3Config cfg;
    int enable_stats;
    uint32_t kv_dim;
    float eps;
    float rope_base;
    float rope_freq_scale;
    float rope_mscale;
    int32_t rope_corr0;
    int32_t rope_corr1;
    int rope_yarn;

    uint8_t* emb_q1_0; /* 常驻内存的 token_embd.weight [V][C/128 * 18B]，加载完即关闭 GGUF */
    float* final_norm;
    Q1_Weight lm_head;
    Q1_Cmd cmd_lm_head;
    Qwen3Layer* layers;

    /* 单一零拷贝设备激活工作区（Arena）：CPU 算子原地读写，NPU 原地 DMA。 */
    Q1_Buffer ws;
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

    /* KV Cache（BF16 紧凑连续存储 [L][max_seq_len][kv_dim]，内存与带宽减半）与预计算 RoPE 表。 */
    uint16_t* k_cache;
    uint16_t* v_cache;
    float* rope_cos;
    float* rope_sin;
    float* attn_scores;

    /* 供采样器复用的临时数组（按需惰性分配一次）。 */
    float* sample_logits;
    uint32_t* sample_idx;

    uint32_t pos;
    Q1_Qwen3Stats stats;
};

/* ---------------- 元素读写适配（透明兼容 F32 / F16 / BF16 激活工作区） ---------------- */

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

/* ---------------- CPU 侧轻量算子（直接原地操作零拷贝工作区） ---------------- */

static void embed_tokens(const Q1_Qwen3* m, const int32_t* tokens, uint32_t rows, uint8_t* dst_base) {
    uint32_t groups = m->cfg.hidden_size / QWEN3_GROUP;
    size_t emb_row_bytes = (size_t)groups * 18u;
    Q1_DType dt = m->cfg.compute_dtype;

    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t* src_row = m->emb_q1_0 + (size_t)(uint32_t)tokens[r] * emb_row_bytes;
        uint8_t* dst_row       = dst_base + (size_t)r * m->stride_c;

        if (dt == Q1_DTYPE_F32) {
            float* out = (float*)dst_row;
            for (uint32_t g = 0; g < groups; g++) {
                const uint8_t* blk = src_row + (size_t)g * 18u;
                uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                float s = q1_fp16_to_f32(raw_s);
                const uint8_t* bits = blk + 2u;
                float* out_g = out + (size_t)g * QWEN3_GROUP;
                for (uint32_t b = 0; b < 16u; b++) {
                    uint8_t byte = bits[b];
                    float* p = out_g + (b << 3);
                    p[0] = (byte & 0x01u) ? s : -s;
                    p[1] = (byte & 0x02u) ? s : -s;
                    p[2] = (byte & 0x04u) ? s : -s;
                    p[3] = (byte & 0x08u) ? s : -s;
                    p[4] = (byte & 0x10u) ? s : -s;
                    p[5] = (byte & 0x20u) ? s : -s;
                    p[6] = (byte & 0x40u) ? s : -s;
                    p[7] = (byte & 0x80u) ? s : -s;
                }
            }
        } else {
            for (uint32_t g = 0; g < groups; g++) {
                const uint8_t* blk = src_row + (size_t)g * 18u;
                uint16_t raw_s = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                float s = q1_fp16_to_f32(raw_s);
                const uint8_t* bits = blk + 2u;
                uint32_t base = g * QWEN3_GROUP;
                for (uint32_t j = 0; j < QWEN3_GROUP; j++) {
                    float val = ((bits[j >> 3] >> (j & 7u)) & 1u) ? s : -s;
                    elem_set(dst_row, base + j, dt, val);
                }
            }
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

/* 对多头向量原地执行每头 QK-RMSNorm + RoPE 旋转。 */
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

/* 更新当前层 KV Cache 并计算因果 GQA 多头注意力。 */
static void causal_gqa_attention(Q1_Qwen3* m, uint32_t layer_idx,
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

    /* 1. 写入新增 rows 行的 BF16 K / V 缓存 */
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

    /* 2. 逐位置、逐 Query 头计算因果 Softmax 与加权 V 累加（BF16 移位直转 FP32 累加） */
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

/* ---------------- 模型加载与预编译 ---------------- */

typedef struct {
    void* data;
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

static Q1_Status load_q1_weight(Q1_Qwen3* m, const Q1_Gguf* gguf, ScratchBuf* scratch,
                                Q1_Weight* out_w,
                                uint32_t in_features, uint32_t out_features,
                                const char* fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);

    const Q1_GgufTensor* t = Q1_GgufFindTensor(gguf, name);
    if (!t || t->type != Q1_GGUF_TYPE_Q1_0 || t->rank != 2 ||
        t->dims[0] != in_features || t->dims[1] != out_features) {
        return set_err(Q1_EINVAL, "missing or invalid Q1_0 tensor '%s' (expected %u->%u)",
                       name, in_features, out_features);
    }

    Q1_Status st = scratch_ensure(scratch, t->bytes);
    if (st != Q1_OK)
        return set_err(st, "out of memory reading tensor '%s' (%zu bytes)", name, t->bytes);

    st = Q1_GgufReadTensor(gguf, t, scratch->data, scratch->cap);
    if (st != Q1_OK)
        return set_err(st, "Q1_GgufReadTensor('%s'): %s", name, Q1_StatusString(st));

    Q1_WeightDesc desc = {
        .format       = Q1_WEIGHT_Q1_0_G128,
        .out_features = out_features,
        .in_features  = in_features,
        .data         = scratch->data,
        .bytes        = t->bytes
    };
    st = Q1_WeightCreate(m->dev, &desc, out_w);
    if (st != Q1_OK)
        return set_err(st, "Q1_WeightCreate('%s'): %s", name, Q1_StatusString(st));
    return Q1_OK;
}

static Q1_Status init_rope_tables(Q1_Qwen3* m) {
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

static Q1_Status compile_decode_cmds(Q1_Qwen3* m) {
    Q1_DType dt = m->cfg.compute_dtype;
    Q1_View vx      = Q1_MakeView(m->ws, dt, m->off_x,      m->stride_c);
    Q1_View vtmp    = Q1_MakeView(m->ws, dt, m->off_tmp,    m->stride_c);
    Q1_View vnorm   = Q1_MakeView(m->ws, dt, m->off_norm,   m->stride_c);
    Q1_View vq      = Q1_MakeView(m->ws, dt, m->off_q,      m->stride_c);
    Q1_View vk      = Q1_MakeView(m->ws, dt, m->off_k,      m->stride_kv);
    Q1_View vv      = Q1_MakeView(m->ws, dt, m->off_v,      m->stride_kv);
    Q1_View vattn   = Q1_MakeView(m->ws, dt, m->off_attn,   m->stride_c);
    Q1_View vgate   = Q1_MakeView(m->ws, dt, m->off_gate,   m->stride_ff);
    Q1_View vup     = Q1_MakeView(m->ws, dt, m->off_up,     m->stride_ff);
    Q1_View vlogits = Q1_MakeView(m->ws, dt, m->off_logits, m->stride_v);

    Q1_Epilogue ep_silu     = { .act  = Q1_ACT_SILU };
    Q1_Epilogue ep_mul_gate = { .fuse = Q1_FUSE_MUL, .aux = vgate };
    Q1_Epilogue ep_add_x    = { .fuse = Q1_FUSE_ADD, .aux = vx };
    Q1_Epilogue ep_add_tmp  = { .fuse = Q1_FUSE_ADD, .aux = vtmp };

    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        Qwen3Layer* blk = &m->layers[l];
        Q1_Status st = Q1_CmdCreate(m->dev, &blk->cmd_qkv);
        if (st == Q1_OK) st = Q1_CmdMatMul(blk->cmd_qkv, blk->wq, &vnorm, &vq, 1u, NULL);
        if (st == Q1_OK) st = Q1_CmdMatMul(blk->cmd_qkv, blk->wk, &vnorm, &vk, 1u, NULL);
        if (st == Q1_OK) st = Q1_CmdMatMul(blk->cmd_qkv, blk->wv, &vnorm, &vv, 1u, NULL);
        if (st == Q1_OK) st = Q1_CmdCompile(blk->cmd_qkv);
        if (st != Q1_OK)
            return set_err(st, "compile QKV cmd (layer %u): %s", l, Q1_StatusString(st));

        /* WO 输出 + 残差 vx -> 写入乒乓缓冲 vtmp */
        st = Q1_CmdCreate(m->dev, &blk->cmd_wo);
        if (st == Q1_OK) st = Q1_CmdMatMul(blk->cmd_wo, blk->wo, &vattn, &vtmp, 1u, &ep_add_x);
        if (st == Q1_OK) st = Q1_CmdCompile(blk->cmd_wo);
        if (st != Q1_OK)
            return set_err(st, "compile WO cmd (layer %u): %s", l, Q1_StatusString(st));

        /* FFN：Gate[SiLU]->vgate，Up[MUL vgate]->vup，Down[ADD vtmp]->写回 vx（零额外拷贝！） */
        st = Q1_CmdCreate(m->dev, &blk->cmd_ffn);
        if (st == Q1_OK) st = Q1_CmdMatMul(blk->cmd_ffn, blk->w_gate, &vnorm, &vgate, 1u, &ep_silu);
        if (st == Q1_OK) st = Q1_CmdMatMul(blk->cmd_ffn, blk->w_up,   &vnorm, &vup,   1u, &ep_mul_gate);
        if (st == Q1_OK) st = Q1_CmdMatMul(blk->cmd_ffn, blk->w_down, &vup,   &vx,    1u, &ep_add_tmp);
        if (st == Q1_OK) st = Q1_CmdCompile(blk->cmd_ffn);
        if (st != Q1_OK)
            return set_err(st, "compile FFN cmd (layer %u): %s", l, Q1_StatusString(st));
    }

    Q1_Status st = Q1_CmdCreate(m->dev, &m->cmd_lm_head);
    if (st == Q1_OK) st = Q1_CmdMatMul(m->cmd_lm_head, m->lm_head, &vnorm, &vlogits, 1u, NULL);
    if (st == Q1_OK) st = Q1_CmdCompile(m->cmd_lm_head);
    if (st != Q1_OK)
        return set_err(st, "compile lm_head cmd: %s", Q1_StatusString(st));

    return Q1_OK;
}

Q1_Status Q1_Qwen3Open(Q1_Device device,
                       const char* gguf_path,
                       const Q1_Qwen3Options* opts,
                       Q1_Qwen3** out_model) {
    g_qwen3_err[0] = '\0';
    if (out_model)
        *out_model = NULL;
    if (!device || !gguf_path || !out_model)
        return set_err(Q1_EINVAL, "invalid Q1_Qwen3Open arguments");

    uint64_t t_start = now_ns();

    Q1_Qwen3Options effective_opts;
    Q1_Qwen3OptionsInit(&effective_opts);
    if (opts)
        effective_opts = *opts;

    Q1_Qwen3* m = calloc(1, sizeof *m);
    if (!m)
        return set_err(Q1_ENOMEM, "out of memory");
    m->dev          = device;
    m->enable_stats = effective_opts.enable_stats;

    Q1_Gguf* gguf = NULL;
    ScratchBuf scratch = { NULL, 0 };

    Q1_Status st = Q1_DeviceGetCaps(device, &m->caps);
    if (st != Q1_OK) {
        set_err(st, "Q1_DeviceGetCaps: %s", Q1_StatusString(st));
        goto fail;
    }

    Q1_DType dt = effective_opts.compute_dtype;
    if (dt == Q1_DTYPE_I8 || dt == Q1_DTYPE_Q8_G128 ||
        !(m->caps.in_dtypes & Q1_DTYPE_BIT(dt)) ||
        !(m->caps.out_dtypes & Q1_DTYPE_BIT(dt)) ||
        !(m->caps.weight_formats & Q1_WEIGHT_FMT_BIT(Q1_WEIGHT_Q1_0_G128))) {
        st = set_err(Q1_ENOTSUP, "device does not support requested compute dtype or Q1_0_G128");
        goto fail;
    }
    m->cfg.compute_dtype = dt;

    st = Q1_GgufOpen(gguf_path, &gguf);
    if (st != Q1_OK) {
        set_err(st, "failed to open GGUF '%s'", gguf_path);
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
    if (!emb || emb->type != Q1_GGUF_TYPE_Q1_0 || emb->rank != 2 ||
        emb->dims[0] != m->cfg.hidden_size || emb->dims[1] == 0 || emb->dims[1] > QWEN3_MAX_VOCAB) {
        st = set_err(Q1_EINVAL, "missing or invalid token_embd.weight");
        goto fail;
    }
    m->cfg.vocab_size = (uint32_t)emb->dims[1];

    if (m->cfg.n_layers == 0 || m->cfg.n_layers > QWEN3_MAX_LAYERS ||
        m->cfg.n_heads == 0 || m->cfg.n_heads > QWEN3_MAX_HEADS ||
        m->cfg.n_kv_heads == 0 || (m->cfg.n_heads % m->cfg.n_kv_heads) != 0 ||
        m->cfg.head_dim == 0 || m->cfg.head_dim > 256u || (m->cfg.head_dim % 2u) != 0 ||
        val_len != m->cfg.head_dim ||
        (uint64_t)m->cfg.n_heads * m->cfg.head_dim != m->cfg.hidden_size ||
        (m->cfg.hidden_size % QWEN3_GROUP) != 0 ||
        (m->cfg.ffn_size % QWEN3_GROUP) != 0 ||
        m->eps <= 0.0f || m->rope_base <= 0.0f) {
        st = set_err(Q1_EINVAL, "unsupported or inconsistent Qwen3 dimensions");
        goto fail;
    }
    m->kv_dim = m->cfg.n_kv_heads * m->cfg.head_dim;
    if ((m->kv_dim % QWEN3_GROUP) != 0) {
        st = set_err(Q1_EINVAL, "Qwen3 kv_dim (%u) is not aligned to 128", m->kv_dim);
        goto fail;
    }

    /* 解析可选 YaRN / 线性 RoPE 缩放参数 */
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
        if (orig_ctx > 0) {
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

    /* 确定 KV Cache 与分批长度 */
    uint32_t seq_len = effective_opts.max_seq_len;
    if (seq_len == 0)
        seq_len = m->cfg.train_ctx_len < 1024u ? m->cfg.train_ctx_len : 1024u;
    if (seq_len > m->cfg.train_ctx_len) {
        st = set_err(Q1_EINVAL, "max_seq_len (%u) exceeds model train_ctx_len (%u)",
                     seq_len, m->cfg.train_ctx_len);
        goto fail;
    }
    m->cfg.max_seq_len = seq_len;

    uint32_t batch_len = effective_opts.max_batch_len;
    if (batch_len == 0)
        batch_len = m->caps.tile_m ? m->caps.tile_m : 128u;
    if (batch_len > seq_len)
        batch_len = seq_len;
    m->cfg.max_batch_len = batch_len;

    /* 构建分词器 */
    st = Q1_BpeCreate(gguf, &m->bpe);
    if (st != Q1_OK) {
        set_err(st, "failed to initialize BPE tokenizer");
        goto fail;
    }

    /* 加载 Norm 权重、词表 Embedding 与 lm_head（共享 token_embd.weight，仅读盘一次） */
    st = Q1_GgufReadF32Tensor(gguf, &m->final_norm, m->cfg.hidden_size, "output_norm.weight");
    if (st != Q1_OK) {
        set_err(st, "failed to read output_norm.weight");
        goto fail;
    }

    m->emb_q1_0 = malloc(emb->bytes);
    if (!m->emb_q1_0) {
        st = set_err(Q1_ENOMEM, "out of memory for token_embd.weight (%zu bytes)", emb->bytes);
        goto fail;
    }
    st = Q1_GgufReadTensor(gguf, emb, m->emb_q1_0, emb->bytes);
    if (st != Q1_OK) {
        set_err(st, "Q1_GgufReadTensor('token_embd.weight'): %s", Q1_StatusString(st));
        goto fail;
    }

    {
        Q1_WeightDesc lm_desc = {
            .format       = Q1_WEIGHT_Q1_0_G128,
            .out_features = m->cfg.vocab_size,
            .in_features  = m->cfg.hidden_size,
            .data         = m->emb_q1_0,
            .bytes        = emb->bytes
        };
        st = Q1_WeightCreate(m->dev, &lm_desc, &m->lm_head);
        if (st != Q1_OK) {
            set_err(st, "Q1_WeightCreate('token_embd.weight'): %s", Q1_StatusString(st));
            goto fail;
        }
    }

    m->layers = calloc(m->cfg.n_layers, sizeof *m->layers);
    if (!m->layers) {
        st = set_err(Q1_ENOMEM, "out of memory for layers");
        goto fail;
    }

    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        Qwen3Layer* blk = &m->layers[l];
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

        if ((st = load_q1_weight(m, gguf, &scratch, &blk->wq,     m->cfg.hidden_size, m->cfg.hidden_size, "blk.%u.attn_q.weight", l)) != Q1_OK ||
            (st = load_q1_weight(m, gguf, &scratch, &blk->wk,     m->cfg.hidden_size, m->kv_dim,          "blk.%u.attn_k.weight", l)) != Q1_OK ||
            (st = load_q1_weight(m, gguf, &scratch, &blk->wv,     m->cfg.hidden_size, m->kv_dim,          "blk.%u.attn_v.weight", l)) != Q1_OK ||
            (st = load_q1_weight(m, gguf, &scratch, &blk->wo,     m->cfg.hidden_size, m->cfg.hidden_size, "blk.%u.attn_output.weight", l)) != Q1_OK ||
            (st = load_q1_weight(m, gguf, &scratch, &blk->w_gate, m->cfg.hidden_size, m->cfg.ffn_size,    "blk.%u.ffn_gate.weight", l)) != Q1_OK ||
            (st = load_q1_weight(m, gguf, &scratch, &blk->w_up,   m->cfg.hidden_size, m->cfg.ffn_size,    "blk.%u.ffn_up.weight", l)) != Q1_OK ||
            (st = load_q1_weight(m, gguf, &scratch, &blk->w_down, m->cfg.ffn_size,    m->cfg.hidden_size, "blk.%u.ffn_down.weight", l)) != Q1_OK) {
            goto fail;
        }
    }

    /* 所有张量已完成重排与常驻装载，立刻释放临时读缓冲并关闭 GGUF 文件。 */
    free(scratch.data);
    scratch.data = NULL;
    scratch.cap  = 0;
    Q1_GgufClose(gguf);
    gguf = NULL;

    /* 规划并分配单一零拷贝设备激活工作区（Arena），各子区域按 64B Cache Line 对齐以防伪共享 */
    uint32_t align = m->caps.align_bytes ? m->caps.align_bytes : Q1_ALIGN;
    size_t sub_align = align > 64u ? align : 64u;
    m->stride_c  = Q1_ALIGN_UP((size_t)m->cfg.hidden_size * Q1_DTypeSize(dt), align);
    m->stride_kv = Q1_ALIGN_UP((size_t)m->kv_dim          * Q1_DTypeSize(dt), align);
    m->stride_ff = Q1_ALIGN_UP((size_t)m->cfg.ffn_size    * Q1_DTypeSize(dt), align);
    m->stride_v  = Q1_ALIGN_UP((size_t)m->cfg.vocab_size  * Q1_DTypeSize(dt), align);

    size_t ws_bytes = 0;
    m->off_x      = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_tmp    = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_norm   = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_q      = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_k      = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_kv, sub_align);
    m->off_v      = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_kv, sub_align);
    m->off_attn   = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_c,  sub_align);
    m->off_gate   = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_ff, sub_align);
    m->off_up     = ws_bytes; ws_bytes += Q1_ALIGN_UP((size_t)batch_len * m->stride_ff, sub_align);
    m->off_logits = ws_bytes; ws_bytes += Q1_ALIGN_UP(m->stride_v,                      sub_align); /* 仅末位 token 需要计算 lm_head */

    st = Q1_BufferAlloc(device, ws_bytes, &m->ws);
    if (st != Q1_OK) {
        set_err(st, "Q1_BufferAlloc(workspace %zu bytes): %s", ws_bytes, Q1_StatusString(st));
        goto fail;
    }

    /* 分配 BF16 KV Cache 与 RoPE 表 */
    size_t kv_elems = (size_t)m->cfg.n_layers * seq_len * m->kv_dim;
    m->k_cache     = calloc(kv_elems, sizeof(uint16_t));
    m->v_cache     = calloc(kv_elems, sizeof(uint16_t));
    m->attn_scores = malloc((size_t)seq_len * sizeof(float));
    if (!m->k_cache || !m->v_cache || !m->attn_scores) {
        st = set_err(Q1_ENOMEM, "out of memory for KV cache");
        goto fail;
    }

    st = init_rope_tables(m);
    if (st == Q1_OK)
        st = compile_decode_cmds(m);
    if (st != Q1_OK)
        goto fail;

    Q1_DeviceResetPerf(device);
    m->stats.load_ns = now_ns() - t_start;
    *out_model = m;
    return Q1_OK;

fail:
    free(scratch.data);
    Q1_GgufClose(gguf);
    Q1_Qwen3Close(m);
    return st;
}

void Q1_Qwen3Close(Q1_Qwen3* m) {
    if (!m)
        return;
    if (m->layers) {
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            Qwen3Layer* blk = &m->layers[l];
            Q1_CmdDestroy(blk->cmd_qkv);
            Q1_CmdDestroy(blk->cmd_wo);
            Q1_CmdDestroy(blk->cmd_ffn);
            Q1_WeightDestroy(blk->wq);
            Q1_WeightDestroy(blk->wk);
            Q1_WeightDestroy(blk->wv);
            Q1_WeightDestroy(blk->wo);
            Q1_WeightDestroy(blk->w_gate);
            Q1_WeightDestroy(blk->w_up);
            Q1_WeightDestroy(blk->w_down);
            free(blk->attn_norm);
            free(blk->ffn_norm);
            free(blk->q_norm);
            free(blk->k_norm);
        }
        free(m->layers);
    }
    Q1_CmdDestroy(m->cmd_lm_head);
    Q1_WeightDestroy(m->lm_head);
    Q1_BufferFree(m->ws);
    free(m->emb_q1_0);
    free(m->final_norm);
    free(m->k_cache);
    free(m->v_cache);
    free(m->rope_cos);
    free(m->rope_sin);
    free(m->attn_scores);
    free(m->sample_logits);
    free(m->sample_idx);
    Q1_BpeDestroy(m->bpe);
    free(m);
}

void Q1_Qwen3GetConfig(const Q1_Qwen3* model, Q1_Qwen3Config* out_cfg) {
    if (model && out_cfg)
        *out_cfg = model->cfg;
}

uint32_t Q1_Qwen3Pos(const Q1_Qwen3* model) {
    return model ? model->pos : 0u;
}

void Q1_Qwen3Reset(Q1_Qwen3* model) {
    if (model)
        model->pos = 0u;
}

Q1_Status Q1_Qwen3Truncate(Q1_Qwen3* model, uint32_t pos) {
    g_qwen3_err[0] = '\0';
    if (!model || pos > model->pos)
        return set_err(Q1_EINVAL, "invalid truncate position %u (current pos %u)",
                       pos, model ? model->pos : 0u);
    model->pos = pos;
    return Q1_OK;
}

/* ---------------- 核心前向推理（支持批量 GEMM Prefill 与预编译 Decode） ---------------- */

static Q1_Status forward_chunk(Q1_Qwen3* m,
                               const int32_t* tokens,
                               uint32_t rows,
                               uint32_t start_pos,
                               float* out_logits) {
    Q1_DType dt   = m->cfg.compute_dtype;
    uint8_t* base = (uint8_t*)Q1_BufferPtr(m->ws);
    int st_en     = m->enable_stats;
    uint64_t t0   = 0;

    Q1_View vx    = Q1_MakeView(m->ws, dt, m->off_x,    m->stride_c);
    Q1_View vtmp  = Q1_MakeView(m->ws, dt, m->off_tmp,  m->stride_c);
    Q1_View vnorm = Q1_MakeView(m->ws, dt, m->off_norm, m->stride_c);
    Q1_View vq    = Q1_MakeView(m->ws, dt, m->off_q,    m->stride_c);
    Q1_View vk    = Q1_MakeView(m->ws, dt, m->off_k,    m->stride_kv);
    Q1_View vv    = Q1_MakeView(m->ws, dt, m->off_v,    m->stride_kv);
    Q1_View vattn = Q1_MakeView(m->ws, dt, m->off_attn, m->stride_c);
    Q1_View vgate = Q1_MakeView(m->ws, dt, m->off_gate, m->stride_ff);
    Q1_View vup   = Q1_MakeView(m->ws, dt, m->off_up,   m->stride_ff);

    Q1_Epilogue ep_silu     = { .act  = Q1_ACT_SILU };
    Q1_Epilogue ep_mul_gate = { .fuse = Q1_FUSE_MUL, .aux = vgate };
    Q1_Epilogue ep_add_x    = { .fuse = Q1_FUSE_ADD, .aux = vx };
    Q1_Epilogue ep_add_tmp  = { .fuse = Q1_FUSE_ADD, .aux = vtmp };

    /* 1. Token Embedding 按行反量化直写工作区 */
    if (st_en) t0 = now_ns();
    embed_tokens(m, tokens, rows, base + m->off_x);
    Q1_BufferSync(m->ws, m->off_x, (size_t)rows * m->stride_c, Q1_SYNC_TO_DEVICE);
    if (st_en) m->stats.cpu_embed_ns += now_ns() - t0;

    /* 2. 逐层推进 Transformer Block */
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        Qwen3Layer* blk = &m->layers[l];

        /* 2.1 Attention Pre-RMSNorm */
        if (st_en) t0 = now_ns();
        Q1_BufferSync(m->ws, m->off_x, (size_t)rows * m->stride_c, Q1_SYNC_FROM_DEVICE);
        rmsnorm_rows(base + m->off_x, m->stride_c,
                     base + m->off_norm, m->stride_c,
                     blk->attn_norm, rows, m->cfg.hidden_size, m->eps, dt);
        Q1_BufferSync(m->ws, m->off_norm, (size_t)rows * m->stride_c, Q1_SYNC_TO_DEVICE);
        if (st_en) m->stats.cpu_norm_rope_ns += now_ns() - t0;

        /* 2.2 QKV 线性投影（M==1 重放合并命令流；M>1 走批量 GEMM） */
        if (st_en) t0 = now_ns();
        Q1_Status st;
        if (rows == 1u) {
            st = Q1_CmdRun(blk->cmd_qkv);
        } else {
            st = Q1_MatMul(m->dev, blk->wq, &vnorm, &vq, rows, NULL);
            if (st == Q1_OK) st = Q1_MatMul(m->dev, blk->wk, &vnorm, &vk, rows, NULL);
            if (st == Q1_OK) st = Q1_MatMul(m->dev, blk->wv, &vnorm, &vv, rows, NULL);
        }
        if (st_en) m->stats.npu_matmul_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "QKV MatMul failed at layer %u: %s", l, Q1_StatusString(st));

        /* 2.3 QK-RMSNorm + RoPE */
        if (st_en) t0 = now_ns();
        Q1_BufferSync(m->ws, m->off_q, (size_t)rows * m->stride_c,  Q1_SYNC_FROM_DEVICE);
        Q1_BufferSync(m->ws, m->off_k, (size_t)rows * m->stride_kv, Q1_SYNC_FROM_DEVICE);
        Q1_BufferSync(m->ws, m->off_v, (size_t)rows * m->stride_kv, Q1_SYNC_FROM_DEVICE);

        qk_norm_and_rope(base + m->off_q, m->stride_c, rows,
                         m->cfg.n_heads, m->cfg.head_dim, blk->q_norm, m->eps,
                         m->rope_cos, m->rope_sin, start_pos, dt);
        qk_norm_and_rope(base + m->off_k, m->stride_kv, rows,
                         m->cfg.n_kv_heads, m->cfg.head_dim, blk->k_norm, m->eps,
                         m->rope_cos, m->rope_sin, start_pos, dt);
        if (st_en) m->stats.cpu_norm_rope_ns += now_ns() - t0;

        /* 2.4 KV Cache 写入与因果 GQA 注意力 */
        if (st_en) t0 = now_ns();
        causal_gqa_attention(m, l, start_pos, rows,
                             base + m->off_q, base + m->off_k, base + m->off_v,
                             base + m->off_attn);
        Q1_BufferSync(m->ws, m->off_attn, (size_t)rows * m->stride_c, Q1_SYNC_TO_DEVICE);
        if (st_en) m->stats.cpu_attn_ns += now_ns() - t0;

        /* 2.5 输出投影 WO + 残差 vx -> 写入乒乓缓冲 vtmp */
        if (st_en) t0 = now_ns();
        st = (rows == 1u)
            ? Q1_CmdRun(blk->cmd_wo)
            : Q1_MatMul(m->dev, blk->wo, &vattn, &vtmp, rows, &ep_add_x);
        if (st_en) m->stats.npu_matmul_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "WO MatMul failed at layer %u: %s", l, Q1_StatusString(st));

        /* 2.6 FFN Pre-RMSNorm（从乒乓缓冲 vtmp 读取） */
        if (st_en) t0 = now_ns();
        Q1_BufferSync(m->ws, m->off_tmp, (size_t)rows * m->stride_c, Q1_SYNC_FROM_DEVICE);
        rmsnorm_rows(base + m->off_tmp, m->stride_c,
                     base + m->off_norm, m->stride_c,
                     blk->ffn_norm, rows, m->cfg.hidden_size, m->eps, dt);
        Q1_BufferSync(m->ws, m->off_norm, (size_t)rows * m->stride_c, Q1_SYNC_TO_DEVICE);
        if (st_en) m->stats.cpu_norm_rope_ns += now_ns() - t0;

        /* 2.7 SwiGLU FFN（Gate[SiLU]->vgate，Up[MUL vgate]->vup，Down[ADD vtmp]->写回 vx） */
        if (st_en) t0 = now_ns();
        if (rows == 1u) {
            st = Q1_CmdRun(blk->cmd_ffn);
        } else {
            st = Q1_MatMul(m->dev, blk->w_gate, &vnorm, &vgate, rows, &ep_silu);
            if (st == Q1_OK) st = Q1_MatMul(m->dev, blk->w_up,   &vnorm, &vup,   rows, &ep_mul_gate);
            if (st == Q1_OK) st = Q1_MatMul(m->dev, blk->w_down, &vup,   &vx,    rows, &ep_add_tmp);
        }
        if (st_en) m->stats.npu_matmul_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "FFN MatMul failed at layer %u: %s", l, Q1_StatusString(st));
    }

    /* 3. 仅当需要输出 logits 时，对最后一行执行 Final RMSNorm 与预编译的 lm_head (1 x V) */
    if (out_logits) {
        size_t last_off = m->off_x + (size_t)(rows - 1u) * m->stride_c;
        if (st_en) t0 = now_ns();
        Q1_BufferSync(m->ws, last_off, m->stride_c, Q1_SYNC_FROM_DEVICE);
        rmsnorm_rows(base + last_off, m->stride_c,
                     base + m->off_norm, m->stride_c,
                     m->final_norm, 1u, m->cfg.hidden_size, m->eps, dt);
        Q1_BufferSync(m->ws, m->off_norm, m->stride_c, Q1_SYNC_TO_DEVICE);
        if (st_en) m->stats.cpu_norm_rope_ns += now_ns() - t0;

        if (st_en) t0 = now_ns();
        Q1_Status st = Q1_CmdRun(m->cmd_lm_head);
        if (st_en) m->stats.npu_matmul_ns += now_ns() - t0;
        if (st != Q1_OK)
            return set_err(st, "lm_head MatMul failed: %s", Q1_StatusString(st));

        Q1_BufferSync(m->ws, m->off_logits, m->stride_v, Q1_SYNC_FROM_DEVICE);
        const uint8_t* logits_ptr = base + m->off_logits;
        if (dt == Q1_DTYPE_F32) {
            memcpy(out_logits, logits_ptr, (size_t)m->cfg.vocab_size * sizeof(float));
        } else {
            for (uint32_t v = 0; v < m->cfg.vocab_size; v++)
                out_logits[v] = elem_get(logits_ptr, v, dt);
        }
    }

    return Q1_OK;
}

Q1_Status Q1_Qwen3Forward(Q1_Qwen3* m,
                          const int32_t* tokens,
                          uint32_t n_tokens,
                          float* out_logits) {
    g_qwen3_err[0] = '\0';
    if (!m || !tokens || n_tokens == 0)
        return set_err(Q1_EINVAL, "invalid Q1_Qwen3Forward arguments");
    if (m->pos > m->cfg.max_seq_len || n_tokens > m->cfg.max_seq_len - m->pos)
        return set_err(Q1_EINVAL, "context overflow: pos=%u + n_tokens=%u > max_seq_len=%u",
                       m->pos, n_tokens, m->cfg.max_seq_len);

    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= m->cfg.vocab_size)
            return set_err(Q1_EINVAL, "token[%u]=%d out of vocab range [0, %u)",
                           i, (int)tokens[i], m->cfg.vocab_size);
    }

    uint64_t call_start = m->enable_stats ? now_ns() : 0;
    uint32_t done = 0;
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

/* ---------------- 分词与高层一键流式生成 ---------------- */

Q1_Status Q1_Qwen3Tokenize(const Q1_Qwen3* model, const char* text, int parse_special,
                           int32_t* out_ids, uint32_t capacity, uint32_t* out_count) {
    g_qwen3_err[0] = '\0';
    if (!model)
        return set_err(Q1_EINVAL, "model is NULL");
    Q1_Status st = Q1_BpeEncode(model->bpe, text, parse_special, out_ids, capacity, out_count);
    if (st != Q1_OK)
        return set_err(st, "tokenization failed or token buffer too small");
    return Q1_OK;
}

Q1_Status Q1_Qwen3TokenBytes(const Q1_Qwen3* model, int32_t token_id,
                             const char** out_bytes, size_t* out_len) {
    g_qwen3_err[0] = '\0';
    if (!model)
        return set_err(Q1_EINVAL, "model is NULL");
    return Q1_BpeDecodeToken(model->bpe, token_id, out_bytes, out_len);
}

int Q1_Qwen3IsEog(const Q1_Qwen3* model, int32_t token_id) {
    return model ? Q1_BpeIsEog(model->bpe, token_id) : 0;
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
    if (ca->logit < cb->logit)
        return 1;
    if (ca->logit > cb->logit)
        return -1;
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

static int32_t sample_token(Q1_Qwen3* m, const float* logits,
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
            /* OOM 回退到贪心 */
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

Q1_Status Q1_Qwen3Generate(Q1_Qwen3* m,
                           const char* prompt,
                           const Q1_Qwen3GenParams* params,
                           Q1_Qwen3TokenCallback on_token,
                           void* user_data,
                           uint32_t* out_generated) {
    g_qwen3_err[0] = '\0';
    if (out_generated)
        *out_generated = 0u;
    if (!m || !prompt)
        return set_err(Q1_EINVAL, "invalid Q1_Qwen3Generate arguments");

    Q1_Qwen3GenParams gp;
    Q1_Qwen3GenParamsInit(&gp);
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

    uint32_t prompt_len = 0;
    (void)Q1_BpeEncode(m->bpe, text, 1, NULL, 0, &prompt_len);
    if (prompt_len == 0) {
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

    st = Q1_Qwen3Forward(m, ids, prompt_len, gp.max_new_tokens > 0 ? logits : NULL);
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
    uint32_t generated = 0;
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
        size_t piece_len  = 0;
        st = Q1_BpeDecodeToken(m->bpe, next, &piece, &piece_len);
        if (st != Q1_OK) {
            free(recent);
            free(logits);
            return set_err(st, "failed to decode token %d", (int)next);
        }

        generated++;
        if (on_token && on_token(next, piece, piece_len, user_data) != 0)
            break;

        if (step + 1u == gp.max_new_tokens || m->pos >= m->cfg.max_seq_len)
            break;

        st = Q1_Qwen3Forward(m, &next, 1u, logits);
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

/* ---------------- 统计查询 ---------------- */

Q1_Status Q1_Qwen3GetStats(const Q1_Qwen3* model, Q1_Qwen3Stats* out_stats) {
    if (!model || !out_stats)
        return Q1_EINVAL;
    *out_stats = model->stats;
    (void)Q1_DeviceGetPerf(model->dev, &out_stats->accel);
    return Q1_OK;
}

void Q1_Qwen3ResetStats(Q1_Qwen3* model) {
    if (!model)
        return;
    uint64_t saved_load = model->stats.load_ns;
    memset(&model->stats, 0, sizeof model->stats);
    model->stats.load_ns = saved_load;
    (void)Q1_DeviceResetPerf(model->dev);
}
