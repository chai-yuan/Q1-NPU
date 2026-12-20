/* 与 FP64 GQA 对拍真实 RTL。覆盖分块尾、非整组、增量写入、回退位置和跨页归一化。 */
#define _POSIX_C_SOURCE 200809L
#include "../model/qwen3/q1v4/q1-qwen3-kernels.h"
#include "../util/q1-fp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            fprintf(stderr, "FAIL L%d: %s\n", __LINE__, #expr);                                                        \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)
enum { HD = 128, H = 6, HK = 2, SEQ = 1027, ROWS = 3, STRIDE = H * 144 };
static uint16_t q[ROWS][H][HD], k[SEQ][HK][HD], v[SEQ][HK][HD];

static float sample(void) {
    static uint32_t state = 777;
    state = state * 1664525u + 1013904223u;
    return ((int)(state >> 16) - 32768) / 19000.0f;
}

static void check_output(const uint8_t* out, unsigned row, unsigned len) {
    for (unsigned h = 0; h < H; h++) {
        unsigned j = h / (H / HK);
        double scores[SEQ] = {0}, mx = -INFINITY, sum = 0;
        for (unsigned t = 0; t < len; t++) {
            for (unsigned i = 0; i < HD; i++)
                scores[t] += (double)q1_bf16_to_f32(q[row][h][i]) * q1_bf16_to_f32(k[t][j][i]);
            scores[t] /= sqrt(HD);
            mx = fmax(mx, scores[t]);
        }
        for (unsigned t = 0; t < len; t++)
            sum += scores[t] = exp(scores[t] - mx);
        const uint8_t* b = out + row * STRIDE + h * 144;
        double scale = q1_bf16_to_f32(b[0] | b[1] << 8);
        double xx = 0, xy = 0, yy = 0;
        for (unsigned i = 0; i < HD; i++) {
            double x = 0, y = scale * (int8_t)b[16 + i];
            for (unsigned t = 0; t < len; t++)
                x += scores[t] / sum * q1_bf16_to_f32(v[t][j][i]);
            xx += x * x;
            xy += x * y;
            yy += y * y;
        }
        double cos_sim = xy / sqrt(xx * yy), rel = sqrt((xx + yy - 2 * xy) / xx);
        if (!(cos_sim > 0.997 && rel < 0.08))
            fprintf(stderr, "T=%u h=%u cosine=%f relative=%f\n", len, h, cos_sim, rel);
        CHECK(cos_sim > 0.997 && rel < 0.08);
    }
}

static void test_attention(Q1_V4LinearCtx* lin, unsigned first) {
    Q1_LlmConfig cfg = {.n_layers = 1,
                        .n_heads = H,
                        .n_kv_heads = HK,
                        .hidden_size = H * HD,
                        .head_dim = HD,
                        .max_seq_len = SEQ,
                        .max_batch_len = ROWS};
    Qwen3V4Attention a = {0};
    char error[256];
    CHECK(qwen3_v4_attn_init(&a, lin, &cfg, first, error, sizeof error) == Q1_OK && a.kv);
    Q1_DrvMem out;
    CHECK(Q1_DrvMemAlloc(lin->drv, ROWS * STRIDE, &out) == Q1_OK);
    for (unsigned step = 0; step < 3; step++) {
        unsigned pos = first - 1 + (step == 0 ? 0 : step == 1 ? ROWS : 1);
        unsigned rows = step == 0 ? ROWS : 1;
        if (step == 2) {
            for (unsigned j = 0; j < HK; j++)
                for (unsigned i = 0; i < HD; i++) {
                    k[pos][j][i] = q[0][j * 3][i];
                    v[pos][j][i] = q1_f32_to_bf16(sample());
                }
        }
        Q1_Perf perf = {0};
        unsigned from = step == 0 ? 0 : pos;
        CHECK(qwen3_v4_attn_run(&a, lin, &cfg, 0, pos, rows, &q[0][0][0], &k[from][0][0], &v[from][0][0], out, 0,
                                STRIDE, &perf) == Q1_OK);
        CHECK(perf.submit_calls == 1 && perf.logical_macs == (uint64_t)H * HD * rows * (2 * pos + rows + 1));
        CHECK(Q1_DrvMemSync(out, 0, rows * STRIDE, Q1_SYNC_FROM_DEVICE) == Q1_OK);
        for (unsigned r = 0; r < rows; r++)
            check_output(Q1_DrvMemPtr(out), r, pos + r + 1);
    }
    Q1_DrvMemFree(out);
    qwen3_v4_attn_free(&a, lin);
    printf("PASS GQA first=%u: causal prefill, decode, overwrite, FP64 reference\n", first);
}

/* 设备能容纳两层但放不下四层时，初始化必须失败，不能尝试减少硬件层数。 */
static Q1_Status limited_alloc(Q1_Driver drv, size_t bytes, Q1_DrvMem* out) {
    if (bytes > 2 * 1024 * HK * 260) {
        *out = NULL;
        return Q1_ENOMEM;
    }
    return Q1_DrvMemAlloc(drv, bytes, out);
}

static void test_kv_oom(Q1_Driver drv) {
    Q1_DrvOps ops = *Q1_DrvGetOps();
    ops.mem_alloc = limited_alloc;
    Q1_V4LinearCtx lin;
    CHECK(q1_v4_linear_ctx_init(&lin, drv, &ops, Q1_V4_PWL_SILU, NULL, NULL) == Q1_OK);
    Q1_LlmConfig cfg = {.n_layers = 4, .n_heads = H, .n_kv_heads = HK, .head_dim = HD,
                        .max_seq_len = 1024, .max_batch_len = ROWS};
    Qwen3V4Attention a = {0};
    char error[256] = {0};
    CHECK(qwen3_v4_attn_init(&a, &lin, &cfg, 65, error, sizeof error) == Q1_ENOMEM);
    CHECK(!a.kv && !a.scratch && strstr(error, "KV8 cache allocation failed"));
    CHECK(qwen3_v4_attn_init(&a, &lin, &cfg, 0, error, sizeof error) == Q1_OK && !a.kv);
    q1_v4_linear_ctx_free(&lin);
    printf("PASS KV8 allocation failure: %s\n", error);
}

static double relative_l2(const float* ref, const float* logits) {
    double err = 0, norm = 0;
    for (unsigned j = 0; j < 256; j++) {
        err += (ref[j] - logits[j]) * (ref[j] - logits[j]);
        norm += ref[j] * ref[j];
    }
    CHECK(norm > 0);
    return sqrt(err / norm);
}

static void test_model(Q1_Driver drv, const char* path) {
    const Q1_LlmOps* ops = q1_model_pkg_get()->ops;
    const char* modes[] = {"0", "hybrid", "1"};
    int32_t tokens[19];
    for (int i = 0; i < 19; i++)
        tokens[i] = (i * 35 + 9) % 256;
    float ref[256], prefill[256], logits[256], replay[256];
    for (unsigned i = 0; i < 3; i++) {
        CHECK(setenv("Q1_V4_FUSED", modes[i], 1) == 0);
        CHECK(setenv("Q1_V4_ATTN_MIN", "3", 1) == 0);
        Q1_LlmOptions opts;
        Q1_LlmOptionsInit(&opts);
        opts.max_seq_len = 32;
        Q1_LlmCtx model;
        CHECK(ops->open(drv, Q1_DrvGetOps(), path, &opts, &model) == Q1_OK);
        CHECK(ops->forward(model, tokens, 18, logits) == Q1_OK);
        if (!i)
            memcpy(prefill, logits, sizeof prefill);
        double prefill_err = relative_l2(prefill, logits);
        CHECK(prefill_err < 0.10);
        ops->reset_stats(model);
        CHECK(ops->forward(model, tokens + 18, 1, logits) == Q1_OK);
        Q1_LlmStats stats;
        CHECK(ops->get_stats(model, &stats) == Q1_OK);
        CHECK(stats.perf.submit_calls == (i == 0 ? 8 : i == 1 ? 5 : 4));
        if (!i)
            memcpy(ref, logits, sizeof ref);
        double decode_err = relative_l2(ref, logits);
        printf("Qwen3 %s: logits relative L2 prefill=%.5f decode=%.5f, decode submits=%lu\n", modes[i], prefill_err,
               decode_err, (unsigned long)stats.perf.submit_calls);
        CHECK(decode_err < 0.10);
        /* 截断到 CPU/KV8 切换前，覆盖旧尾部；重置后相同新前缀必须逐位一致。 */
        CHECK(ops->truncate(model, 1) == Q1_OK);
        CHECK(ops->forward(model, tokens + 5, 4, replay) == Q1_OK);
        ops->reset(model);
        CHECK(ops->forward(model, tokens, 1, NULL) == Q1_OK);
        CHECK(ops->forward(model, tokens + 5, 4, logits) == Q1_OK);
        CHECK(memcmp(replay, logits, sizeof replay) == 0);
        ops->close(model);
    }
}

int main(int argc, char** argv) {
    Q1_Driver drv;
    Q1_V4LinearCtx lin;
    CHECK(Q1_DrvOpen(0, &drv) == Q1_OK);
    test_kv_oom(drv);
    CHECK(q1_v4_linear_ctx_init(&lin, drv, Q1_DrvGetOps(), Q1_V4_PWL_SILU, NULL, NULL) == Q1_OK);
    CHECK(q1_v4_linear_ensure_hw_ready(&lin) == Q1_OK);
    CHECK(qwen3_v4_program(&lin) == Q1_OK);
    for (unsigned r = 0; r < ROWS; r++)
        for (unsigned h = 0; h < H; h++)
            for (unsigned i = 0; i < HD; i++)
                q[r][h][i] = q1_f32_to_bf16(sample());
    for (unsigned t = 0; t < SEQ; t++)
        for (unsigned j = 0; j < HK; j++)
            for (unsigned i = 0; i < HD; i++) {
                k[t][j][i] = q1_f32_to_bf16(sample());
                v[t][j][i] = q1_f32_to_bf16(sample() * (1 + t % 4));
            }
    test_attention(&lin, 1);
    test_attention(&lin, 127);
    test_attention(&lin, 1024);
    q1_v4_linear_ctx_free(&lin);
    if (argc == 2)
        test_model(drv, argv[1]);
    CHECK(Q1_DrvClose(drv) == Q1_OK);
    return 0;
}
