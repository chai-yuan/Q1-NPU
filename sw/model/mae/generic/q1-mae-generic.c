/*
 * q1-mae-generic.c —— 基于 accel/ 自动路由层的纯 ViT MAE 通用推理包 (.so / .a)。
 *
 * 特点：
 * - 实现 model/img2img.h (Q1_TASK_IMG2IMG) 任务契约，required_hw_id = Q1_HW_ID_ANY；
 * - 所有 Q1_0 线性层（含 patch_embed 与 decoder_pred）统一走 Q1_MatMul + Q1_Epilogue
 *   （原生融合 bias / GELU / 残差 ADD），透明兼容 soft、hw/v2 与 hw/v3；
 * - LayerNorm、双向多头自注意力、patchify/unpatchify 与 2D Sin-Cos 位置编码在 CPU 侧完成。
 */

#define _POSIX_C_SOURCE 200809L

#include "../../img2img.h"
#include "../../../util/q1-fp.h"
#include "../../../util/q1-gguf.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAE_GROUP      128u
#define MAE_MAX_LAYERS 64u
#define MAE_MAX_HEADS  64u

static _Thread_local char g_mae_err[256];

static Q1_Status set_err(Q1_Status st, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_mae_err, sizeof g_mae_err, fmt, ap);
    va_end(ap);
    return st;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

/* ---------------- 激活元素读写适配（兼容 F32 / F16 / BF16） ---------------- */

static inline float elem_get(const uint8_t* row_ptr, uint32_t i, Q1_DType dt) {
    if (dt == Q1_DTYPE_F32)
        return ((const float*)row_ptr)[i];
    uint16_t raw = ((const uint16_t*)row_ptr)[i];
    return dt == Q1_DTYPE_F16 ? q1_fp16_to_f32(raw) : q1_bf16_to_f32(raw);
}

static inline void elem_set(uint8_t* row_ptr, uint32_t i, Q1_DType dt, float v) {
    if (dt == Q1_DTYPE_F32) {
        ((float*)row_ptr)[i] = v;
    } else if (dt == Q1_DTYPE_F16) {
        ((uint16_t*)row_ptr)[i] = q1_f32_to_fp16(v);
    } else {
        ((uint16_t*)row_ptr)[i] = q1_f32_to_bf16(v);
    }
}

/* ---------------- 模型数据结构 ---------------- */

typedef struct {
    float* norm1_w;
    float* norm1_b;
    Q1_Weight attn_qkv_w;
    size_t attn_qkv_b_off;

    float* q_norm_w;
    float* q_norm_b;
    float* k_norm_w;
    float* k_norm_b;

    Q1_Weight attn_out_w;
    size_t attn_out_b_off;

    float* norm2_w;
    float* norm2_b;
    Q1_Weight ffn_up_w;
    size_t ffn_up_b_off;
    Q1_Weight ffn_down_w;
    size_t ffn_down_b_off;
} MaeBlock;

struct q1_img2img_ctx {
    Q1_Device dev;
    Q1_Caps caps;
    Q1_DType compute_dtype;
    uint32_t max_batch_len;
    int enable_stats;

    /* GGUF 超参数 */
    uint32_t img_size;
    uint32_t patch_size;
    uint32_t in_chans;
    uint32_t grid_size;
    uint32_t num_patches;
    uint32_t patch_dim;
    uint32_t patch_dim_pad;

    uint32_t enc_dim;
    uint32_t enc_layers;
    uint32_t enc_heads;
    uint32_t enc_ffn_dim;

    uint32_t dec_dim;
    uint32_t dec_layers;
    uint32_t dec_heads;
    uint32_t dec_ffn_dim;

    uint32_t pred_hidden_dim;
    int qk_norm;
    float eps;
    float default_mask_ratio;

    /* 权重 */
    Q1_Weight patch_embed_w;
    size_t patch_embed_b_off;

    MaeBlock* enc_blocks;
    float* enc_norm_w;
    float* enc_norm_b;

    Q1_Weight decoder_embed_w;
    size_t decoder_embed_b_off;
    float* mask_token;

    MaeBlock* dec_blocks;
    float* dec_norm_w;
    float* dec_norm_b;

    Q1_Weight pred_hidden_w;
    size_t pred_hidden_b_off;
    float* pred_hidden_norm_w;
    float* pred_hidden_norm_b;

    Q1_Weight decoder_pred_w;
    size_t decoder_pred_b_off;

    /* 全部线性层 bias 打包存入单一静态设备缓冲（compute_dtype），一次上传复用 */
    Q1_Buffer bias_buf;

    /* 预计算 2D Sin-Cos 位置编码 */
    float* enc_pos_embed;
    float* dec_pos_embed;

    /* 激活工作区 Arena */
    Q1_Buffer ws;
    size_t off_a;
    size_t off_b;
    size_t off_norm;
    size_t off_qkv;
    size_t off_attn;
    size_t slot_a_bytes;
    size_t slot_b_bytes;
    size_t slot_norm_bytes;
    size_t slot_qkv_bytes;
    size_t slot_attn_bytes;

    /* CPU 侧临时缓冲（注意力得分、可见 token 索引、float 图像中转） */
    float* attn_scores;
    float* attn_q;
    float* attn_k;
    float* attn_v;
    uint32_t* vis_ids;
    uint8_t* tmp_mask;
    float* tmp_in_chw;
    float* tmp_out_chw;

    Q1_Img2ImgStats stats;
};

/* ---------------- 2D Sin-Cos 位置编码 ---------------- */

static float* build_2d_sincos_pos_embed(uint32_t dim, uint32_t grid_size) {
    if (dim % 4u != 0u)
        return NULL;
    uint32_t half = dim / 2u;
    uint32_t quarter = half / 2u;
    uint32_t num_pos = grid_size * grid_size;
    float* out = malloc((size_t)num_pos * dim * sizeof(float));
    double* omega = malloc((size_t)quarter * sizeof(double));
    if (!out || !omega) {
        free(out);
        free(omega);
        return NULL;
    }
    for (uint32_t k = 0; k < quarter; k++)
        omega[k] = 1.0 / pow(10000.0, (double)k / (double)quarter);

    for (uint32_t py = 0; py < grid_size; py++) {
        for (uint32_t px = 0; px < grid_size; px++) {
            float* dst = out + ((size_t)py * grid_size + px) * dim;
            for (uint32_t k = 0; k < quarter; k++) {
                double ay = (double)py * omega[k];
                double ax = (double)px * omega[k];
                dst[k]                  = (float)sin(ay);
                dst[quarter + k]        = (float)cos(ay);
                dst[half + k]           = (float)sin(ax);
                dst[half + quarter + k] = (float)cos(ax);
            }
        }
    }
    free(omega);
    return out;
}

/* ---------------- CPU 算子：LayerNorm & 双向多头自注意力 ---------------- */

static void layernorm_rows(const uint8_t* src, size_t src_stride,
                           uint8_t* dst, size_t dst_stride,
                           uint32_t rows, uint32_t dim,
                           const float* w, const float* b, float eps,
                           Q1_DType dt) {
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t* x = src + (size_t)r * src_stride;
        uint8_t* y = dst + (size_t)r * dst_stride;
        double sum = 0.0;
        for (uint32_t i = 0; i < dim; i++)
            sum += (double)elem_get(x, i, dt);
        double mean = sum / (double)dim;
        double var = 0.0;
        for (uint32_t i = 0; i < dim; i++) {
            double d = (double)elem_get(x, i, dt) - mean;
            var += d * d;
        }
        double inv_std = 1.0 / sqrt(var / (double)dim + (double)eps);
        for (uint32_t i = 0; i < dim; i++) {
            double norm = ((double)elem_get(x, i, dt) - mean) * inv_std;
            float val = (float)(norm * (double)w[i] + (double)b[i]);
            elem_set(y, i, dt, val);
        }
    }
}

static void layernorm_vec_inplace(float* v, uint32_t dim,
                                  const float* w, const float* b, float eps) {
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; i++)
        sum += (double)v[i];
    double mean = sum / (double)dim;
    double var = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        double d = (double)v[i] - mean;
        var += d * d;
    }
    double inv_std = 1.0 / sqrt(var / (double)dim + (double)eps);
    for (uint32_t i = 0; i < dim; i++)
        v[i] = (float)(((double)v[i] - mean) * inv_std * (double)w[i] + (double)b[i]);
}

static void bidirectional_mha(struct q1_img2img_ctx* m,
                              const uint8_t* qkv_base, size_t qkv_stride,
                              uint8_t* out_base, size_t out_stride,
                              uint32_t n_tokens, uint32_t dim, uint32_t n_heads,
                              const float* q_norm_w, const float* q_norm_b,
                              const float* k_norm_w, const float* k_norm_b) {
    uint32_t head_dim = dim / n_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    Q1_DType dt = m->compute_dtype;

    for (uint32_t h = 0; h < n_heads; h++) {
        uint32_t h_off = h * head_dim;
        /* 解包该 head 的 Q / K / V 并按需执行 QK-Norm */
        for (uint32_t t = 0; t < n_tokens; t++) {
            const uint8_t* row = qkv_base + (size_t)t * qkv_stride;
            float* qt = m->attn_q + (size_t)t * head_dim;
            float* kt = m->attn_k + (size_t)t * head_dim;
            float* vt = m->attn_v + (size_t)t * head_dim;
            for (uint32_t d = 0; d < head_dim; d++) {
                qt[d] = elem_get(row, h_off + d, dt);
                kt[d] = elem_get(row, dim + h_off + d, dt);
                vt[d] = elem_get(row, 2u * dim + h_off + d, dt);
            }
            if (m->qk_norm) {
                layernorm_vec_inplace(qt, head_dim, q_norm_w, q_norm_b, m->eps);
                layernorm_vec_inplace(kt, head_dim, k_norm_w, k_norm_b, m->eps);
            }
        }

        /* 双向注意力：每个 query t 关注全部 key s in [0, n_tokens) */
        for (uint32_t t = 0; t < n_tokens; t++) {
            const float* qt = m->attn_q + (size_t)t * head_dim;
            float max_s = -INFINITY;
            for (uint32_t s = 0; s < n_tokens; s++) {
                const float* ks = m->attn_k + (size_t)s * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; d++)
                    dot += qt[d] * ks[d];
                dot *= scale;
                m->attn_scores[s] = dot;
                if (dot > max_s)
                    max_s = dot;
            }
            double sum_exp = 0.0;
            for (uint32_t s = 0; s < n_tokens; s++) {
                float e = expf(m->attn_scores[s] - max_s);
                m->attn_scores[s] = e;
                sum_exp += (double)e;
            }
            float inv_sum = (float)(1.0 / sum_exp);
            uint8_t* dst = out_base + (size_t)t * out_stride;
            for (uint32_t d = 0; d < head_dim; d++) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < n_tokens; s++)
                    acc += (m->attn_scores[s] * inv_sum) * m->attn_v[(size_t)s * head_dim + d];
                elem_set(dst, h_off + d, dt, acc);
            }
        }
    }
}

/* ---------------- 线性层封装（自动处理 max_batch_len 切分与计时） ---------------- */

static Q1_Status run_linear(struct q1_img2img_ctx* m,
                            Q1_Weight w,
                            size_t in_off, uint32_t in_cols,
                            size_t out_off, uint32_t out_cols,
                            uint32_t rows,
                            size_t bias_off,
                            Q1_ActType act,
                            Q1_FuseOp fuse,
                            size_t aux_off) {
    Q1_DType dt = m->compute_dtype;
    size_t in_stride = Q1_DefaultStride(in_cols, dt);
    size_t out_stride = Q1_DefaultStride(out_cols, dt);
    uint32_t chunk = (m->max_batch_len > 0u && m->max_batch_len < rows) ? m->max_batch_len : rows;

    uint64_t t0 = m->enable_stats ? now_ns() : 0u;
    for (uint32_t r = 0; r < rows; r += chunk) {
        uint32_t cur = (rows - r < chunk) ? (rows - r) : chunk;
        Q1_View vin = Q1_MakeView(m->ws, dt, in_off + (size_t)r * in_stride, in_stride);
        Q1_View vout = Q1_MakeView(m->ws, dt, out_off + (size_t)r * out_stride, out_stride);

        Q1_Epilogue epi;
        memset(&epi, 0, sizeof epi);
        epi.bias = Q1_MakeView(m->bias_buf, dt, bias_off, 0u);
        epi.act  = act;
        epi.fuse = fuse;
        if (fuse != Q1_FUSE_NONE)
            epi.aux = Q1_MakeView(m->ws, dt, aux_off + (size_t)r * out_stride, out_stride);

        Q1_Status st = Q1_MatMul(m->dev, w, &vin, &vout, cur, &epi);
        if (st != Q1_OK)
            return set_err(st, "Q1_MatMul failed (rows=%u, in=%u, out=%u): %s",
                           cur, in_cols, out_cols, Q1_StatusString(st));
    }
    if (m->enable_stats)
        m->stats.npu_matmul_ns += now_ns() - t0;
    return Q1_OK;
}

/* ---------------- GGUF 加载辅助 ---------------- */

static Q1_Status load_q1_weight(Q1_Device dev, const Q1_Gguf* gguf,
                                uint8_t** scratch, size_t* scratch_cap,
                                uint32_t expected_in, uint32_t expected_out,
                                Q1_Weight* out_w, const char* fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);

    const Q1_GgufTensor* t = Q1_GgufFindTensor(gguf, name);
    if (!t)
        return set_err(Q1_EINVAL, "missing GGUF tensor: %s", name);
    if (t->type != Q1_GGUF_TYPE_Q1_0 || t->rank != 2u ||
        t->dims[0] != expected_in || t->dims[1] != expected_out) {
        return set_err(Q1_EINVAL, "tensor %s mismatch: type=%u dims=[%llu,%llu] expected Q1_0 [%u,%u]",
                       name, t->type, (unsigned long long)t->dims[0], (unsigned long long)t->dims[1],
                       expected_in, expected_out);
    }

    if (t->bytes > *scratch_cap) {
        uint8_t* p = realloc(*scratch, t->bytes);
        if (!p)
            return set_err(Q1_ENOMEM, "OOM allocating %zuB scratch for %s", t->bytes, name);
        *scratch = p;
        *scratch_cap = t->bytes;
    }

    Q1_Status st = Q1_GgufReadTensor(gguf, t, *scratch, *scratch_cap);
    if (st != Q1_OK)
        return set_err(st, "failed reading tensor %s", name);

    Q1_WeightDesc desc;
    desc.format       = Q1_WEIGHT_Q1_0_G128;
    desc.out_features = expected_out;
    desc.in_features  = expected_in;
    desc.data         = *scratch;
    desc.bytes        = t->bytes;

    st = Q1_WeightCreate(dev, &desc, out_w);
    if (st != Q1_OK)
        return set_err(st, "Q1_WeightCreate failed for %s: %s", name, Q1_StatusString(st));
    return Q1_OK;
}

typedef struct {
    uint8_t* base;
    size_t cursor;
    size_t cap;
    size_t align;
    Q1_DType dt;
} BiasPacker;

static Q1_Status pack_bias_from_gguf(BiasPacker* bp, const Q1_Gguf* gguf,
                                     uint32_t expected_elems, size_t* out_off,
                                     const char* fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);

    float* f32 = NULL;
    Q1_Status st = Q1_GgufReadF32Tensor(gguf, &f32, expected_elems, "%s", name);
    if (st != Q1_OK)
        return set_err(st, "failed reading bias tensor %s", name);

    size_t off = Q1_ALIGN_UP(bp->cursor, bp->align);
    size_t need = Q1_DefaultStride(expected_elems, bp->dt);
    if (off + need > bp->cap) {
        free(f32);
        return set_err(Q1_EINVAL, "bias buffer overflow on %s", name);
    }
    uint8_t* dst = bp->base + off;
    memset(dst, 0, need);
    for (uint32_t i = 0; i < expected_elems; i++)
        elem_set(dst, i, bp->dt, f32[i]);
    free(f32);

    *out_off = off;
    bp->cursor = off + need;
    return Q1_OK;
}

static void free_blocks(MaeBlock* blocks, uint32_t count) {
    if (!blocks)
        return;
    for (uint32_t i = 0; i < count; i++) {
        free(blocks[i].norm1_w);
        free(blocks[i].norm1_b);
        Q1_WeightDestroy(blocks[i].attn_qkv_w);
        free(blocks[i].q_norm_w);
        free(blocks[i].q_norm_b);
        free(blocks[i].k_norm_w);
        free(blocks[i].k_norm_b);
        Q1_WeightDestroy(blocks[i].attn_out_w);
        free(blocks[i].norm2_w);
        free(blocks[i].norm2_b);
        Q1_WeightDestroy(blocks[i].ffn_up_w);
        Q1_WeightDestroy(blocks[i].ffn_down_w);
    }
    free(blocks);
}

static void mae_close(Q1_Img2ImgCtx m) {
    if (!m)
        return;
    Q1_WeightDestroy(m->patch_embed_w);
    free_blocks(m->enc_blocks, m->enc_layers);
    free(m->enc_norm_w);
    free(m->enc_norm_b);

    Q1_WeightDestroy(m->decoder_embed_w);
    free(m->mask_token);
    free_blocks(m->dec_blocks, m->dec_layers);
    free(m->dec_norm_w);
    free(m->dec_norm_b);

    Q1_WeightDestroy(m->pred_hidden_w);
    free(m->pred_hidden_norm_w);
    free(m->pred_hidden_norm_b);
    Q1_WeightDestroy(m->decoder_pred_w);

    Q1_BufferFree(m->bias_buf);
    Q1_BufferFree(m->ws);

    free(m->enc_pos_embed);
    free(m->dec_pos_embed);
    free(m->attn_scores);
    free(m->attn_q);
    free(m->attn_k);
    free(m->attn_v);
    free(m->vis_ids);
    free(m->tmp_mask);
    free(m->tmp_in_chw);
    free(m->tmp_out_chw);

    if (m->dev)
        Q1_DeviceClose(m->dev);
    free(m);
}

static Q1_Status load_blocks(struct q1_img2img_ctx* m, const Q1_Gguf* gguf,
                             BiasPacker* bp, uint8_t** scratch, size_t* scratch_cap,
                             const char* role, uint32_t count,
                             uint32_t dim, uint32_t heads, uint32_t ffn_dim,
                             MaeBlock** out_blocks) {
    MaeBlock* blocks = calloc(count, sizeof *blocks);
    if (!blocks)
        return set_err(Q1_ENOMEM, "OOM allocating %s blocks", role);
    *out_blocks = blocks;
    uint32_t head_dim = dim / heads;

    for (uint32_t i = 0; i < count; i++) {
        MaeBlock* b = &blocks[i];
        Q1_Status st;
        if ((st = Q1_GgufReadF32Tensor(gguf, &b->norm1_w, dim, "%s.blk.%u.norm1.weight", role, i)) != Q1_OK ||
            (st = Q1_GgufReadF32Tensor(gguf, &b->norm1_b, dim, "%s.blk.%u.norm1.bias", role, i)) != Q1_OK)
            return set_err(st, "missing %s.blk.%u.norm1", role, i);

        if ((st = load_q1_weight(m->dev, gguf, scratch, scratch_cap, dim, 3u * dim,
                                 &b->attn_qkv_w, "%s.blk.%u.attn_qkv.weight", role, i)) != Q1_OK ||
            (st = pack_bias_from_gguf(bp, gguf, 3u * dim, &b->attn_qkv_b_off,
                                      "%s.blk.%u.attn_qkv.bias", role, i)) != Q1_OK)
            return st;

        if (m->qk_norm) {
            if ((st = Q1_GgufReadF32Tensor(gguf, &b->q_norm_w, head_dim, "%s.blk.%u.attn_q_norm.weight", role, i)) != Q1_OK ||
                (st = Q1_GgufReadF32Tensor(gguf, &b->q_norm_b, head_dim, "%s.blk.%u.attn_q_norm.bias", role, i)) != Q1_OK ||
                (st = Q1_GgufReadF32Tensor(gguf, &b->k_norm_w, head_dim, "%s.blk.%u.attn_k_norm.weight", role, i)) != Q1_OK ||
                (st = Q1_GgufReadF32Tensor(gguf, &b->k_norm_b, head_dim, "%s.blk.%u.attn_k_norm.bias", role, i)) != Q1_OK)
                return set_err(st, "missing %s.blk.%u.attn_qk_norm", role, i);
        }

        if ((st = load_q1_weight(m->dev, gguf, scratch, scratch_cap, dim, dim,
                                 &b->attn_out_w, "%s.blk.%u.attn_out.weight", role, i)) != Q1_OK ||
            (st = pack_bias_from_gguf(bp, gguf, dim, &b->attn_out_b_off,
                                      "%s.blk.%u.attn_out.bias", role, i)) != Q1_OK)
            return st;

        if ((st = Q1_GgufReadF32Tensor(gguf, &b->norm2_w, dim, "%s.blk.%u.norm2.weight", role, i)) != Q1_OK ||
            (st = Q1_GgufReadF32Tensor(gguf, &b->norm2_b, dim, "%s.blk.%u.norm2.bias", role, i)) != Q1_OK)
            return set_err(st, "missing %s.blk.%u.norm2", role, i);

        if ((st = load_q1_weight(m->dev, gguf, scratch, scratch_cap, dim, ffn_dim,
                                 &b->ffn_up_w, "%s.blk.%u.ffn_up.weight", role, i)) != Q1_OK ||
            (st = pack_bias_from_gguf(bp, gguf, ffn_dim, &b->ffn_up_b_off,
                                      "%s.blk.%u.ffn_up.bias", role, i)) != Q1_OK)
            return st;

        if ((st = load_q1_weight(m->dev, gguf, scratch, scratch_cap, ffn_dim, dim,
                                 &b->ffn_down_w, "%s.blk.%u.ffn_down.weight", role, i)) != Q1_OK ||
            (st = pack_bias_from_gguf(bp, gguf, dim, &b->ffn_down_b_off,
                                      "%s.blk.%u.ffn_down.bias", role, i)) != Q1_OK)
            return st;
    }
    return Q1_OK;
}

static size_t bias_slot_bytes(uint32_t elems, Q1_DType dt, size_t align) {
    return Q1_ALIGN_UP(Q1_DefaultStride(elems, dt), align);
}

static Q1_Status mae_open(Q1_Driver drv, const Q1_DrvOps* drv_ops,
                          const char* model_path, const Q1_Img2ImgOptions* opts,
                          Q1_Img2ImgCtx* out_ctx) {
    if (!model_path || !out_ctx)
        return set_err(Q1_EINVAL, "model_path or out_ctx is NULL");
    *out_ctx = NULL;

    uint64_t t_start = now_ns();
    struct q1_img2img_ctx* m = calloc(1, sizeof *m);
    if (!m)
        return set_err(Q1_ENOMEM, "OOM allocating MAE context");

    Q1_Img2ImgOptions local_opts;
    Q1_Img2ImgOptionsInit(&local_opts);
    if (opts)
        local_opts = *opts;

    m->compute_dtype = local_opts.compute_dtype;
    m->max_batch_len = local_opts.max_batch_len;
    m->enable_stats  = local_opts.enable_stats;

    Q1_Status st = Q1_DeviceOpen(drv, drv_ops, &m->dev);
    if (st != Q1_OK) {
        free(m);
        return set_err(st, "Q1_DeviceOpen failed: %s", Q1_StatusString(st));
    }
    st = Q1_DeviceGetCaps(m->dev, &m->caps);
    if (st != Q1_OK) {
        mae_close(m);
        return set_err(st, "Q1_DeviceGetCaps failed");
    }

    if ((m->caps.in_dtypes & Q1_DTYPE_BIT(m->compute_dtype)) == 0u ||
        (m->caps.out_dtypes & Q1_DTYPE_BIT(m->compute_dtype)) == 0u) {
        if ((m->caps.in_dtypes & Q1_DTYPE_BIT(Q1_DTYPE_BF16)) != 0u)
            m->compute_dtype = Q1_DTYPE_BF16;
        else
            m->compute_dtype = Q1_DTYPE_F32;
    }

    Q1_Gguf* gguf = NULL;
    st = Q1_GgufOpen(model_path, &gguf);
    if (st != Q1_OK) {
        mae_close(m);
        return set_err(st, "failed opening GGUF: %s", model_path);
    }

    const char* arch = NULL;
    if (Q1_GgufGetStr(gguf, "general.architecture", &arch) != Q1_OK || strcmp(arch, "mae") != 0) {
        Q1_GgufClose(gguf);
        mae_close(m);
        return set_err(Q1_EINVAL, "expected general.architecture=mae, got %s", arch ? arch : "(none)");
    }

    uint32_t qk_u32 = 1u;
    if (Q1_GgufGetU32(gguf, "mae.img_size", &m->img_size) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.patch_size", &m->patch_size) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.in_chans", &m->in_chans) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.enc_dim", &m->enc_dim) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.enc_layers", &m->enc_layers) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.enc_heads", &m->enc_heads) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.enc_ffn_dim", &m->enc_ffn_dim) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.dec_dim", &m->dec_dim) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.dec_layers", &m->dec_layers) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.dec_heads", &m->dec_heads) != Q1_OK ||
        Q1_GgufGetU32(gguf, "mae.dec_ffn_dim", &m->dec_ffn_dim) != Q1_OK) {
        Q1_GgufClose(gguf);
        mae_close(m);
        return set_err(Q1_EINVAL, "missing required mae.* metadata in GGUF");
    }
    (void)Q1_GgufGetU32(gguf, "mae.pred_hidden_dim", &m->pred_hidden_dim);
    if (Q1_GgufGetU32(gguf, "mae.qk_norm", &qk_u32) == Q1_OK)
        m->qk_norm = (qk_u32 != 0u);
    else
        m->qk_norm = 1;
    if (Q1_GgufGetF32(gguf, "mae.layer_norm_eps", &m->eps) != Q1_OK)
        m->eps = 1e-6f;
    if (Q1_GgufGetF32(gguf, "mae.default_mask_ratio", &m->default_mask_ratio) != Q1_OK)
        m->default_mask_ratio = 0.5f;

    if (m->img_size == 0u || m->patch_size == 0u || m->img_size % m->patch_size != 0u ||
        m->in_chans != 3u ||
        m->enc_layers == 0u || m->enc_layers > MAE_MAX_LAYERS ||
        m->dec_layers == 0u || m->dec_layers > MAE_MAX_LAYERS ||
        m->enc_heads == 0u || m->enc_heads > MAE_MAX_HEADS || m->enc_dim % m->enc_heads != 0u ||
        m->dec_heads == 0u || m->dec_heads > MAE_MAX_HEADS || m->dec_dim % m->dec_heads != 0u ||
        m->enc_dim % MAE_GROUP != 0u || m->enc_ffn_dim % MAE_GROUP != 0u ||
        m->dec_dim % MAE_GROUP != 0u || m->dec_ffn_dim % MAE_GROUP != 0u ||
        (m->pred_hidden_dim > 0u && m->pred_hidden_dim % MAE_GROUP != 0u)) {
        Q1_GgufClose(gguf);
        mae_close(m);
        return set_err(Q1_EINVAL, "invalid MAE dimensions in GGUF");
    }

    m->grid_size     = m->img_size / m->patch_size;
    m->num_patches   = m->grid_size * m->grid_size;
    m->patch_dim     = m->in_chans * m->patch_size * m->patch_size;
    m->patch_dim_pad = (uint32_t)Q1_ALIGN_UP(m->patch_dim, MAE_GROUP);

    /* 计算总 bias 缓冲大小并一次性分配 */
    size_t align = m->caps.align_bytes ? m->caps.align_bytes : Q1_ALIGN;
    Q1_DType dt = m->compute_dtype;
    size_t total_bias = 0u;
    total_bias += bias_slot_bytes(m->enc_dim, dt, align);
    total_bias += (size_t)m->enc_layers * (
        bias_slot_bytes(3u * m->enc_dim, dt, align) +
        bias_slot_bytes(m->enc_dim, dt, align) +
        bias_slot_bytes(m->enc_ffn_dim, dt, align) +
        bias_slot_bytes(m->enc_dim, dt, align));
    total_bias += bias_slot_bytes(m->dec_dim, dt, align);
    total_bias += (size_t)m->dec_layers * (
        bias_slot_bytes(3u * m->dec_dim, dt, align) +
        bias_slot_bytes(m->dec_dim, dt, align) +
        bias_slot_bytes(m->dec_ffn_dim, dt, align) +
        bias_slot_bytes(m->dec_dim, dt, align));
    if (m->pred_hidden_dim > 0u)
        total_bias += bias_slot_bytes(m->pred_hidden_dim, dt, align);
    total_bias += bias_slot_bytes(m->patch_dim, dt, align);

    st = Q1_BufferAlloc(m->dev, total_bias, &m->bias_buf);
    if (st != Q1_OK) {
        Q1_GgufClose(gguf);
        mae_close(m);
        return set_err(st, "failed allocating %zuB bias buffer", total_bias);
    }

    BiasPacker bp = {
        .base   = (uint8_t*)Q1_BufferPtr(m->bias_buf),
        .cursor = 0u,
        .cap    = total_bias,
        .align  = align,
        .dt     = dt
    };

    uint8_t* scratch = NULL;
    size_t scratch_cap = 0u;

    /* 加载全部权重 */
    if ((st = load_q1_weight(m->dev, gguf, &scratch, &scratch_cap, m->patch_dim_pad, m->enc_dim,
                             &m->patch_embed_w, "patch_embed.weight")) != Q1_OK ||
        (st = pack_bias_from_gguf(&bp, gguf, m->enc_dim, &m->patch_embed_b_off, "patch_embed.bias")) != Q1_OK)
        goto fail_load;

    if ((st = load_blocks(m, gguf, &bp, &scratch, &scratch_cap, "enc",
                          m->enc_layers, m->enc_dim, m->enc_heads, m->enc_ffn_dim,
                          &m->enc_blocks)) != Q1_OK)
        goto fail_load;

    if ((st = Q1_GgufReadF32Tensor(gguf, &m->enc_norm_w, m->enc_dim, "enc_norm.weight")) != Q1_OK ||
        (st = Q1_GgufReadF32Tensor(gguf, &m->enc_norm_b, m->enc_dim, "enc_norm.bias")) != Q1_OK)
        goto fail_load;

    if ((st = load_q1_weight(m->dev, gguf, &scratch, &scratch_cap, m->enc_dim, m->dec_dim,
                             &m->decoder_embed_w, "decoder_embed.weight")) != Q1_OK ||
        (st = pack_bias_from_gguf(&bp, gguf, m->dec_dim, &m->decoder_embed_b_off, "decoder_embed.bias")) != Q1_OK)
        goto fail_load;

    if ((st = Q1_GgufReadF32Tensor(gguf, &m->mask_token, m->dec_dim, "mask_token")) != Q1_OK)
        goto fail_load;

    if ((st = load_blocks(m, gguf, &bp, &scratch, &scratch_cap, "dec",
                          m->dec_layers, m->dec_dim, m->dec_heads, m->dec_ffn_dim,
                          &m->dec_blocks)) != Q1_OK)
        goto fail_load;

    if ((st = Q1_GgufReadF32Tensor(gguf, &m->dec_norm_w, m->dec_dim, "dec_norm.weight")) != Q1_OK ||
        (st = Q1_GgufReadF32Tensor(gguf, &m->dec_norm_b, m->dec_dim, "dec_norm.bias")) != Q1_OK)
        goto fail_load;

    uint32_t pred_in_dim = m->dec_dim;
    if (m->pred_hidden_dim > 0u) {
        if ((st = load_q1_weight(m->dev, gguf, &scratch, &scratch_cap, m->dec_dim, m->pred_hidden_dim,
                                 &m->pred_hidden_w, "pred_hidden.fc.weight")) != Q1_OK ||
            (st = pack_bias_from_gguf(&bp, gguf, m->pred_hidden_dim, &m->pred_hidden_b_off,
                                      "pred_hidden.fc.bias")) != Q1_OK ||
            (st = Q1_GgufReadF32Tensor(gguf, &m->pred_hidden_norm_w, m->pred_hidden_dim,
                                       "pred_hidden.norm.weight")) != Q1_OK ||
            (st = Q1_GgufReadF32Tensor(gguf, &m->pred_hidden_norm_b, m->pred_hidden_dim,
                                       "pred_hidden.norm.bias")) != Q1_OK)
            goto fail_load;
        pred_in_dim = m->pred_hidden_dim;
    }

    if ((st = load_q1_weight(m->dev, gguf, &scratch, &scratch_cap, pred_in_dim, m->patch_dim,
                             &m->decoder_pred_w, "decoder_pred.weight")) != Q1_OK ||
        (st = pack_bias_from_gguf(&bp, gguf, m->patch_dim, &m->decoder_pred_b_off, "decoder_pred.bias")) != Q1_OK)
        goto fail_load;

    free(scratch);
    Q1_GgufClose(gguf);
    gguf = NULL;

    st = Q1_BufferSync(m->bias_buf, 0u, total_bias, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) {
        mae_close(m);
        return set_err(st, "failed syncing bias buffer to device");
    }

    /* 预计算 2D Sin-Cos 位置编码 */
    m->enc_pos_embed = build_2d_sincos_pos_embed(m->enc_dim, m->grid_size);
    m->dec_pos_embed = build_2d_sincos_pos_embed(m->dec_dim, m->grid_size);
    if (!m->enc_pos_embed || !m->dec_pos_embed) {
        mae_close(m);
        return set_err(Q1_ENOMEM, "OOM building 2D pos embed");
    }

    /* 分配设备激活工作区 Arena */
    uint32_t max_dim = m->enc_dim > m->dec_dim ? m->enc_dim : m->dec_dim;
    uint32_t max_hidden = max_dim > m->pred_hidden_dim ? max_dim : m->pred_hidden_dim;
    uint32_t max_a_cols = max_hidden > m->patch_dim_pad ? max_hidden : m->patch_dim_pad;
    uint32_t max_b_cols = max_hidden > m->patch_dim ? max_hidden : m->patch_dim;
    uint32_t max_ffn = m->enc_ffn_dim > m->dec_ffn_dim ? m->enc_ffn_dim : m->dec_ffn_dim;
    uint32_t max_qkv_cols = (3u * max_dim) > max_ffn ? (3u * max_dim) : max_ffn;

    m->slot_a_bytes    = (size_t)m->num_patches * Q1_DefaultStride(max_a_cols, dt);
    m->slot_b_bytes    = (size_t)m->num_patches * Q1_DefaultStride(max_b_cols, dt);
    m->slot_norm_bytes = (size_t)m->num_patches * Q1_DefaultStride(max_hidden, dt);
    m->slot_qkv_bytes  = (size_t)m->num_patches * Q1_DefaultStride(max_qkv_cols, dt);
    m->slot_attn_bytes = (size_t)m->num_patches * Q1_DefaultStride(max_dim, dt);

    size_t ws_cur = 0u;
    m->off_a    = ws_cur; ws_cur = Q1_ALIGN_UP(ws_cur + m->slot_a_bytes, align);
    m->off_b    = ws_cur; ws_cur = Q1_ALIGN_UP(ws_cur + m->slot_b_bytes, align);
    m->off_norm = ws_cur; ws_cur = Q1_ALIGN_UP(ws_cur + m->slot_norm_bytes, align);
    m->off_qkv  = ws_cur; ws_cur = Q1_ALIGN_UP(ws_cur + m->slot_qkv_bytes, align);
    m->off_attn = ws_cur; ws_cur = Q1_ALIGN_UP(ws_cur + m->slot_attn_bytes, align);

    st = Q1_BufferAlloc(m->dev, ws_cur, &m->ws);
    if (st != Q1_OK) {
        mae_close(m);
        return set_err(st, "failed allocating %zuB workspace buffer", ws_cur);
    }

    uint32_t enc_hd = m->enc_dim / m->enc_heads;
    uint32_t dec_hd = m->dec_dim / m->dec_heads;
    uint32_t max_hd = enc_hd > dec_hd ? enc_hd : dec_hd;
    size_t img_elems = (size_t)m->in_chans * m->img_size * m->img_size;

    m->attn_scores = malloc((size_t)m->num_patches * sizeof(float));
    m->attn_q      = malloc((size_t)m->num_patches * max_hd * sizeof(float));
    m->attn_k      = malloc((size_t)m->num_patches * max_hd * sizeof(float));
    m->attn_v      = malloc((size_t)m->num_patches * max_hd * sizeof(float));
    m->vis_ids     = malloc((size_t)m->num_patches * sizeof(uint32_t));
    m->tmp_mask    = malloc((size_t)m->num_patches * sizeof(uint8_t));
    m->tmp_in_chw  = malloc(img_elems * sizeof(float));
    m->tmp_out_chw = malloc(img_elems * sizeof(float));
    if (!m->attn_scores || !m->attn_q || !m->attn_k || !m->attn_v ||
        !m->vis_ids || !m->tmp_mask || !m->tmp_in_chw || !m->tmp_out_chw) {
        mae_close(m);
        return set_err(Q1_ENOMEM, "OOM allocating CPU scratch buffers");
    }

    m->stats.load_ns = now_ns() - t_start;
    *out_ctx = m;
    return Q1_OK;

fail_load:
    free(scratch);
    Q1_GgufClose(gguf);
    mae_close(m);
    return st;
}

/* ---------------- Transformer Block 通用前向 ---------------- */

static Q1_Status run_vit_blocks(struct q1_img2img_ctx* m,
                                const MaeBlock* blocks, uint32_t n_layers,
                                uint32_t n_tokens, uint32_t dim, uint32_t heads, uint32_t ffn_dim,
                                size_t* io_cur_off, size_t* io_alt_off) {
    Q1_DType dt = m->compute_dtype;
    uint8_t* ws_base = (uint8_t*)Q1_BufferPtr(m->ws);
    size_t dim_stride = Q1_DefaultStride(dim, dt);
    size_t qkv_stride = Q1_DefaultStride(3u * dim, dt);
    size_t tok_dim_bytes = (size_t)n_tokens * dim_stride;
    size_t tok_qkv_bytes = (size_t)n_tokens * qkv_stride;

    for (uint32_t l = 0; l < n_layers; l++) {
        const MaeBlock* blk = &blocks[l];
        size_t cur_off = *io_cur_off;
        size_t alt_off = *io_alt_off;

        /* 1. norm1: cur -> norm */
        Q1_Status st = Q1_BufferSync(m->ws, cur_off, tok_dim_bytes, Q1_SYNC_FROM_DEVICE);
        if (st != Q1_OK) return st;
        uint64_t t0 = m->enable_stats ? now_ns() : 0u;
        layernorm_rows(ws_base + cur_off, dim_stride, ws_base + m->off_norm, dim_stride,
                       n_tokens, dim, blk->norm1_w, blk->norm1_b, m->eps, dt);
        if (m->enable_stats) m->stats.cpu_norm_act_ns += now_ns() - t0;
        st = Q1_BufferSync(m->ws, m->off_norm, tok_dim_bytes, Q1_SYNC_TO_DEVICE);
        if (st != Q1_OK) return st;

        /* 2. wqkv: norm -> qkv */
        st = run_linear(m, blk->attn_qkv_w, m->off_norm, dim, m->off_qkv, 3u * dim,
                        n_tokens, blk->attn_qkv_b_off, Q1_ACT_NONE, Q1_FUSE_NONE, 0u);
        if (st != Q1_OK) return st;

        /* 3. bidirectional MHA: qkv -> attn */
        st = Q1_BufferSync(m->ws, m->off_qkv, tok_qkv_bytes, Q1_SYNC_FROM_DEVICE);
        if (st != Q1_OK) return st;
        t0 = m->enable_stats ? now_ns() : 0u;
        bidirectional_mha(m, ws_base + m->off_qkv, qkv_stride,
                          ws_base + m->off_attn, dim_stride,
                          n_tokens, dim, heads,
                          blk->q_norm_w, blk->q_norm_b, blk->k_norm_w, blk->k_norm_b);
        if (m->enable_stats) m->stats.cpu_attn_ns += now_ns() - t0;
        st = Q1_BufferSync(m->ws, m->off_attn, tok_dim_bytes, Q1_SYNC_TO_DEVICE);
        if (st != Q1_OK) return st;

        /* 4. wo + residual add: attn -> alt (alt = wo(attn) + cur) */
        st = run_linear(m, blk->attn_out_w, m->off_attn, dim, alt_off, dim,
                        n_tokens, blk->attn_out_b_off, Q1_ACT_NONE, Q1_FUSE_ADD, cur_off);
        if (st != Q1_OK) return st;

        /* swap cur <-> alt */
        size_t tmp = cur_off; cur_off = alt_off; alt_off = tmp;

        /* 5. norm2: cur -> norm */
        st = Q1_BufferSync(m->ws, cur_off, tok_dim_bytes, Q1_SYNC_FROM_DEVICE);
        if (st != Q1_OK) return st;
        t0 = m->enable_stats ? now_ns() : 0u;
        layernorm_rows(ws_base + cur_off, dim_stride, ws_base + m->off_norm, dim_stride,
                       n_tokens, dim, blk->norm2_w, blk->norm2_b, m->eps, dt);
        if (m->enable_stats) m->stats.cpu_norm_act_ns += now_ns() - t0;
        st = Q1_BufferSync(m->ws, m->off_norm, tok_dim_bytes, Q1_SYNC_TO_DEVICE);
        if (st != Q1_OK) return st;

        /* 6. fc1 + GELU: norm -> qkv (reused as ffn_hidden) */
        st = run_linear(m, blk->ffn_up_w, m->off_norm, dim, m->off_qkv, ffn_dim,
                        n_tokens, blk->ffn_up_b_off, Q1_ACT_GELU, Q1_FUSE_NONE, 0u);
        if (st != Q1_OK) return st;

        /* 7. fc2 + residual add: qkv -> alt (alt = fc2(h) + cur) */
        st = run_linear(m, blk->ffn_down_w, m->off_qkv, ffn_dim, alt_off, dim,
                        n_tokens, blk->ffn_down_b_off, Q1_ACT_NONE, Q1_FUSE_ADD, cur_off);
        if (st != Q1_OK) return st;

        /* swap cur <-> alt */
        *io_cur_off = alt_off;
        *io_alt_off = cur_off;
    }
    return Q1_OK;
}

/* ---------------- 核心前向：forward_f32 ---------------- */

static Q1_Status mae_forward_f32(Q1_Img2ImgCtx m,
                                 const float* in_chw, const uint8_t* mask, uint32_t mask_len,
                                 float* out_chw) {
    if (!m || !in_chw || !out_chw)
        return set_err(Q1_EINVAL, "NULL argument to forward_f32");
    if (mask != NULL && mask_len != m->num_patches)
        return set_err(Q1_EINVAL, "mask_len=%u != expected %u", mask_len, m->num_patches);
    if (mask == NULL && mask_len != 0u)
        return set_err(Q1_EINVAL, "mask is NULL but mask_len=%u", mask_len);

    uint64_t t_infer0 = m->enable_stats ? now_ns() : 0u;
    Q1_DType dt = m->compute_dtype;
    uint8_t* ws_base = (uint8_t*)Q1_BufferPtr(m->ws);
    uint32_t H = m->img_size;
    uint32_t W = m->img_size;
    uint32_t P = m->patch_size;
    uint32_t G = m->grid_size;
    uint32_t L = m->num_patches;

    /* 1. 收集可见 patch 列表（升序保持确定性） */
    uint32_t n_vis = 0u;
    for (uint32_t i = 0; i < L; i++) {
        if (!mask || mask[i] == 0u)
            m->vis_ids[n_vis++] = i;
    }
    if (n_vis == 0u)
        return set_err(Q1_EINVAL, "all patches are masked (n_vis == 0)");

    /* 2. Patchify 仅打包可见 patch 到 off_a [n_vis][patch_dim_pad] */
    size_t patch_in_stride = Q1_DefaultStride(m->patch_dim_pad, dt);
    uint64_t t0 = m->enable_stats ? now_ns() : 0u;
    for (uint32_t k = 0; k < n_vis; k++) {
        uint32_t idx = m->vis_ids[k];
        uint32_t py = idx / G;
        uint32_t px = idx % G;
        uint8_t* row = ws_base + m->off_a + (size_t)k * patch_in_stride;
        uint32_t col = 0u;
        for (uint32_t dy = 0; dy < P; dy++) {
            uint32_t y = py * P + dy;
            for (uint32_t dx = 0; dx < P; dx++) {
                uint32_t x = px * P + dx;
                for (uint32_t c = 0; c < 3u; c++) {
                    float v = in_chw[((size_t)c * H + y) * W + x];
                    elem_set(row, col++, dt, v);
                }
            }
        }
        while (col < m->patch_dim_pad)
            elem_set(row, col++, dt, 0.0f);
    }
    if (m->enable_stats) m->stats.cpu_io_ns += now_ns() - t0;

    Q1_Status st = Q1_BufferSync(m->ws, m->off_a, (size_t)n_vis * patch_in_stride, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) return st;

    /* 3. patch_embed: off_a -> off_b */
    st = run_linear(m, m->patch_embed_w, m->off_a, m->patch_dim_pad, m->off_b, m->enc_dim,
                    n_vis, m->patch_embed_b_off, Q1_ACT_NONE, Q1_FUSE_NONE, 0u);
    if (st != Q1_OK) return st;

    /* 4. 加上 enc_pos_embed（原地更新 off_b） */
    size_t enc_stride = Q1_DefaultStride(m->enc_dim, dt);
    st = Q1_BufferSync(m->ws, m->off_b, (size_t)n_vis * enc_stride, Q1_SYNC_FROM_DEVICE);
    if (st != Q1_OK) return st;
    t0 = m->enable_stats ? now_ns() : 0u;
    for (uint32_t k = 0; k < n_vis; k++) {
        uint32_t orig_idx = m->vis_ids[k];
        uint8_t* row = ws_base + m->off_b + (size_t)k * enc_stride;
        const float* pe = m->enc_pos_embed + (size_t)orig_idx * m->enc_dim;
        for (uint32_t d = 0; d < m->enc_dim; d++)
            elem_set(row, d, dt, elem_get(row, d, dt) + pe[d]);
    }
    if (m->enable_stats) m->stats.cpu_io_ns += now_ns() - t0;
    st = Q1_BufferSync(m->ws, m->off_b, (size_t)n_vis * enc_stride, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) return st;

    /* 5. Encoder blocks */
    size_t cur_off = m->off_b;
    size_t alt_off = m->off_a;
    st = run_vit_blocks(m, m->enc_blocks, m->enc_layers, n_vis,
                        m->enc_dim, m->enc_heads, m->enc_ffn_dim, &cur_off, &alt_off);
    if (st != Q1_OK) return st;

    /* 6. enc_norm: cur -> norm */
    st = Q1_BufferSync(m->ws, cur_off, (size_t)n_vis * enc_stride, Q1_SYNC_FROM_DEVICE);
    if (st != Q1_OK) return st;
    t0 = m->enable_stats ? now_ns() : 0u;
    layernorm_rows(ws_base + cur_off, enc_stride, ws_base + m->off_norm, enc_stride,
                   n_vis, m->enc_dim, m->enc_norm_w, m->enc_norm_b, m->eps, dt);
    if (m->enable_stats) m->stats.cpu_norm_act_ns += now_ns() - t0;
    st = Q1_BufferSync(m->ws, m->off_norm, (size_t)n_vis * enc_stride, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) return st;

    /* 7. decoder_embed: norm -> off_b [n_vis][dec_dim] */
    st = run_linear(m, m->decoder_embed_w, m->off_norm, m->enc_dim, m->off_b, m->dec_dim,
                    n_vis, m->decoder_embed_b_off, Q1_ACT_NONE, Q1_FUSE_NONE, 0u);
    if (st != Q1_OK) return st;

    /* 8. 恢复全序列 off_a [L][dec_dim]：可见位置拷入 latent，遮挡位置填 mask_token，并加 dec_pos_embed */
    size_t dec_stride = Q1_DefaultStride(m->dec_dim, dt);
    st = Q1_BufferSync(m->ws, m->off_b, (size_t)n_vis * dec_stride, Q1_SYNC_FROM_DEVICE);
    if (st != Q1_OK) return st;
    t0 = m->enable_stats ? now_ns() : 0u;
    for (uint32_t i = 0; i < L; i++) {
        uint8_t* dst = ws_base + m->off_a + (size_t)i * dec_stride;
        const float* pe = m->dec_pos_embed + (size_t)i * m->dec_dim;
        for (uint32_t d = 0; d < m->dec_dim; d++)
            elem_set(dst, d, dt, m->mask_token[d] + pe[d]);
    }
    for (uint32_t k = 0; k < n_vis; k++) {
        uint32_t orig_idx = m->vis_ids[k];
        const uint8_t* src = ws_base + m->off_b + (size_t)k * dec_stride;
        uint8_t* dst = ws_base + m->off_a + (size_t)orig_idx * dec_stride;
        const float* pe = m->dec_pos_embed + (size_t)orig_idx * m->dec_dim;
        for (uint32_t d = 0; d < m->dec_dim; d++)
            elem_set(dst, d, dt, elem_get(src, d, dt) + pe[d]);
    }
    if (m->enable_stats) m->stats.cpu_io_ns += now_ns() - t0;
    st = Q1_BufferSync(m->ws, m->off_a, (size_t)L * dec_stride, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) return st;

    /* 9. Decoder blocks */
    cur_off = m->off_a;
    alt_off = m->off_b;
    st = run_vit_blocks(m, m->dec_blocks, m->dec_layers, L,
                        m->dec_dim, m->dec_heads, m->dec_ffn_dim, &cur_off, &alt_off);
    if (st != Q1_OK) return st;

    /* 10. dec_norm: cur -> norm */
    st = Q1_BufferSync(m->ws, cur_off, (size_t)L * dec_stride, Q1_SYNC_FROM_DEVICE);
    if (st != Q1_OK) return st;
    t0 = m->enable_stats ? now_ns() : 0u;
    layernorm_rows(ws_base + cur_off, dec_stride, ws_base + m->off_norm, dec_stride,
                   L, m->dec_dim, m->dec_norm_w, m->dec_norm_b, m->eps, dt);
    if (m->enable_stats) m->stats.cpu_norm_act_ns += now_ns() - t0;
    st = Q1_BufferSync(m->ws, m->off_norm, (size_t)L * dec_stride, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK) return st;

    /* 11. 可选 pred_hidden: fc + GELU -> LayerNorm */
    uint32_t pred_in_dim = m->dec_dim;
    if (m->pred_hidden_dim > 0u) {
        size_t ph_stride = Q1_DefaultStride(m->pred_hidden_dim, dt);
        st = run_linear(m, m->pred_hidden_w, m->off_norm, m->dec_dim, m->off_b, m->pred_hidden_dim,
                        L, m->pred_hidden_b_off, Q1_ACT_GELU, Q1_FUSE_NONE, 0u);
        if (st != Q1_OK) return st;

        st = Q1_BufferSync(m->ws, m->off_b, (size_t)L * ph_stride, Q1_SYNC_FROM_DEVICE);
        if (st != Q1_OK) return st;
        t0 = m->enable_stats ? now_ns() : 0u;
        layernorm_rows(ws_base + m->off_b, ph_stride, ws_base + m->off_norm, ph_stride,
                       L, m->pred_hidden_dim, m->pred_hidden_norm_w, m->pred_hidden_norm_b, m->eps, dt);
        if (m->enable_stats) m->stats.cpu_norm_act_ns += now_ns() - t0;
        st = Q1_BufferSync(m->ws, m->off_norm, (size_t)L * ph_stride, Q1_SYNC_TO_DEVICE);
        if (st != Q1_OK) return st;
        pred_in_dim = m->pred_hidden_dim;
    }

    /* 12. decoder_pred: norm -> off_b [L][patch_dim] */
    size_t patch_out_stride = Q1_DefaultStride(m->patch_dim, dt);
    st = run_linear(m, m->decoder_pred_w, m->off_norm, pred_in_dim, m->off_b, m->patch_dim,
                    L, m->decoder_pred_b_off, Q1_ACT_NONE, Q1_FUSE_NONE, 0u);
    if (st != Q1_OK) return st;

    /* 13. Unpatchify off_b -> out_chw */
    st = Q1_BufferSync(m->ws, m->off_b, (size_t)L * patch_out_stride, Q1_SYNC_FROM_DEVICE);
    if (st != Q1_OK) return st;
    t0 = m->enable_stats ? now_ns() : 0u;
    for (uint32_t idx = 0; idx < L; idx++) {
        uint32_t py = idx / G;
        uint32_t px = idx % G;
        const uint8_t* row = ws_base + m->off_b + (size_t)idx * patch_out_stride;
        uint32_t col = 0u;
        for (uint32_t dy = 0; dy < P; dy++) {
            uint32_t y = py * P + dy;
            for (uint32_t dx = 0; dx < P; dx++) {
                uint32_t x = px * P + dx;
                for (uint32_t c = 0; c < 3u; c++)
                    out_chw[((size_t)c * H + y) * W + x] = elem_get(row, col++, dt);
            }
        }
    }
    if (m->enable_stats) {
        uint64_t t_end = now_ns();
        m->stats.cpu_io_ns += t_end - t0;
        m->stats.infer_ns  += t_end - t_infer0;
        m->stats.infer_count += 1u;
    }
    return Q1_OK;
}

/* ---------------- 确定性随机掩码与高层 run() ---------------- */

static uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static void generate_random_mask(uint8_t* mask, uint32_t* perm, uint32_t n,
                                 float mask_ratio, uint64_t seed) {
    if (mask_ratio <= 0.0f) {
        memset(mask, 0, n);
        return;
    }
    if (mask_ratio > 0.999f)
        mask_ratio = 0.999f;
    uint32_t n_keep = (uint32_t)llround((double)n * (1.0 - (double)mask_ratio));
    if (n_keep < 1u)
        n_keep = 1u;
    if (n_keep > n)
        n_keep = n;

    for (uint32_t i = 0; i < n; i++)
        perm[i] = i;
    uint64_t st = seed;
    for (uint32_t i = n - 1u; i > 0u; i--) {
        uint32_t j = (uint32_t)(splitmix64(&st) % (uint64_t)(i + 1u));
        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    memset(mask, 1, n);
    for (uint32_t i = 0; i < n_keep; i++)
        mask[perm[i]] = 0u;
}

static inline uint8_t f32_to_u8_pixel(float v) {
    if (v < -1.0f) v = -1.0f;
    if (v > 1.0f) v = 1.0f;
    int iv = (int)lrintf((v + 1.0f) * 127.5f);
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return (uint8_t)iv;
}

static Q1_Status mae_run(Q1_Img2ImgCtx m, const Q1_ImageView* input,
                         const Q1_Img2ImgRunParams* params, Q1_ImageBuf* output,
                         uint8_t* out_used_mask) {
    if (!m || !input || !output || !input->data || !output->data)
        return set_err(Q1_EINVAL, "NULL input or output in mae_run");
    if (input->width != m->img_size || input->height != m->img_size || input->channels != m->in_chans ||
        output->width != m->img_size || output->height != m->img_size || output->channels != m->in_chans)
        return set_err(Q1_EINVAL, "image geometry mismatch (expected %ux%ux%u)",
                       m->img_size, m->img_size, m->in_chans);

    Q1_Img2ImgRunParams p;
    Q1_Img2ImgRunParamsInit(&p);
    if (params)
        p = *params;

    const uint8_t* mask_ptr = NULL;
    if (p.mask != NULL) {
        if (p.mask_len != m->num_patches)
            return set_err(Q1_EINVAL, "mask_len=%u != expected %u", p.mask_len, m->num_patches);
        mask_ptr = p.mask;
    } else {
        if (p.mask_ratio < 0.0f || p.mask_ratio >= 1.0f)
            return set_err(Q1_EINVAL, "mask_ratio must be in [0, 1), got %.3f", p.mask_ratio);
        generate_random_mask(m->tmp_mask, m->vis_ids, m->num_patches, p.mask_ratio, p.seed);
        mask_ptr = m->tmp_mask;
    }

    if (out_used_mask)
        memcpy(out_used_mask, mask_ptr, m->num_patches);

    uint32_t H = m->img_size;
    uint32_t W = m->img_size;
    size_t hw = (size_t)H * W;
    const float* in_chw = NULL;
    if (input->format == Q1_PIX_RGB_F32_CHW) {
        in_chw = (const float*)input->data;
    } else if (input->format == Q1_PIX_RGB8_HWC) {
        const uint8_t* src = (const uint8_t*)input->data;
        for (size_t i = 0; i < hw; i++) {
            m->tmp_in_chw[0u * hw + i] = (float)src[i * 3u + 0u] * (2.0f / 255.0f) - 1.0f;
            m->tmp_in_chw[1u * hw + i] = (float)src[i * 3u + 1u] * (2.0f / 255.0f) - 1.0f;
            m->tmp_in_chw[2u * hw + i] = (float)src[i * 3u + 2u] * (2.0f / 255.0f) - 1.0f;
        }
        in_chw = m->tmp_in_chw;
    } else {
        return set_err(Q1_EINVAL, "unsupported input pixel format %d", (int)input->format);
    }

    float* out_chw = (output->format == Q1_PIX_RGB_F32_CHW) ? (float*)output->data : m->tmp_out_chw;
    Q1_Status st = mae_forward_f32(m, in_chw, mask_ptr, m->num_patches, out_chw);
    if (st != Q1_OK)
        return st;

    if (p.composite_visible) {
        uint32_t P = m->patch_size;
        uint32_t G = m->grid_size;
        for (uint32_t idx = 0; idx < m->num_patches; idx++) {
            if (mask_ptr[idx] != 0u)
                continue;
            uint32_t py = idx / G;
            uint32_t px = idx % G;
            for (uint32_t dy = 0; dy < P; dy++) {
                uint32_t y = py * P + dy;
                for (uint32_t dx = 0; dx < P; dx++) {
                    uint32_t x = px * P + dx;
                    for (uint32_t c = 0; c < 3u; c++) {
                        size_t off = ((size_t)c * H + y) * W + x;
                        out_chw[off] = in_chw[off];
                    }
                }
            }
        }
    }

    if (output->format == Q1_PIX_RGB8_HWC) {
        uint8_t* dst = (uint8_t*)output->data;
        for (size_t i = 0; i < hw; i++) {
            dst[i * 3u + 0u] = f32_to_u8_pixel(out_chw[0u * hw + i]);
            dst[i * 3u + 1u] = f32_to_u8_pixel(out_chw[1u * hw + i]);
            dst[i * 3u + 2u] = f32_to_u8_pixel(out_chw[2u * hw + i]);
        }
    } else if (output->format != Q1_PIX_RGB_F32_CHW) {
        return set_err(Q1_EINVAL, "unsupported output pixel format %d", (int)output->format);
    }

    return Q1_OK;
}

static void mae_get_config(const Q1_Img2ImgCtx m, Q1_Img2ImgConfig* out_cfg) {
    if (!m || !out_cfg)
        return;
    out_cfg->in_width         = m->img_size;
    out_cfg->in_height        = m->img_size;
    out_cfg->in_channels      = m->in_chans;
    out_cfg->out_width        = m->img_size;
    out_cfg->out_height       = m->img_size;
    out_cfg->out_channels     = m->in_chans;
    out_cfg->mask_granularity = m->patch_size;
    out_cfg->mask_len         = m->num_patches;
    out_cfg->supports_mask    = 1;
    out_cfg->compute_dtype    = m->compute_dtype;
}

static Q1_Status mae_get_stats(const Q1_Img2ImgCtx m, Q1_Img2ImgStats* out_stats) {
    if (!m || !out_stats)
        return Q1_EINVAL;
    *out_stats = m->stats;
    return Q1_DeviceGetPerf(m->dev, &out_stats->accel);
}

static void mae_reset_stats(Q1_Img2ImgCtx m) {
    if (!m)
        return;
    uint64_t load_ns = m->stats.load_ns;
    memset(&m->stats, 0, sizeof m->stats);
    m->stats.load_ns = load_ns;
    (void)Q1_DeviceResetPerf(m->dev);
}

static const char* mae_last_error(void) {
    return g_mae_err;
}

static const Q1_Img2ImgOps g_mae_generic_ops = {
    .open        = mae_open,
    .close       = mae_close,
    .get_config  = mae_get_config,
    .run         = mae_run,
    .forward_f32 = mae_forward_f32,
    .get_stats   = mae_get_stats,
    .reset_stats = mae_reset_stats,
    .last_error  = mae_last_error
};

static const Q1_ModelPkg g_mae_generic_pkg = {
    .abi_version    = Q1_MODEL_ABI_VERSION,
    .task_kind      = Q1_TASK_IMG2IMG,
    .pkg_name       = "mae_generic",
    .model_family   = "mae",
    .required_hw_id = Q1_HW_ID_ANY,
    .ops            = &g_mae_generic_ops
};

const Q1_ModelPkg* q1_model_pkg_get(void) {
    return &g_mae_generic_pkg;
}
