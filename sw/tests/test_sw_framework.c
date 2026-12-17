/*
 * test_sw_framework.c —— Q1-NPU 软件栈框架单元测试（纯软件，零硬件/仿真依赖）。
 *
 * 覆盖范围：
 * 1. driver/：Q1_DrvGetOps() 虚表完整性检查；
 * 2. util/q1-fp：FP16 / BF16 精确位转换；
 * 3. util/q1-quant：格式 Trait 表查询、字节数校验、行反量化、
 *    Q1_0 (LUT4 / LUT8) 与浮点权重混合精度线性层 + 后处理精度验证；
 * 4. util/q1-gguf：合成 GGUF v3 读写闭环（含元数据 + 混合格式张量）；
 * 5. model/：动态加载全部推理包 .so，校验 ABI 版本、任务类型与 required_hw_id 契约。
 */

#define _POSIX_C_SOURCE 200809L

#include "../driver/q1-driver.h"
#include "../model/img2img.h"
#include "../model/llm.h"
#include "../util/q1-fp.h"
#include "../util/q1-gguf.h"
#include "../util/q1-quant.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

/* ---------------- 1. 驱动虚表完整性 ---------------- */

static void test_driver_ops(void) {
    const Q1_DrvOps* ops = Q1_DrvGetOps();
    CHECK(ops != NULL);
    CHECK(ops->get_info != NULL);
    CHECK(ops->mem_alloc != NULL);
    CHECK(ops->mem_free != NULL);
    CHECK(ops->mem_ptr != NULL);
    CHECK(ops->mem_phy_addr != NULL);
    CHECK(ops->mem_size != NULL);
    CHECK(ops->mem_sync != NULL);
    CHECK(ops->submit != NULL);
    CHECK(ops->perf_read != NULL);
    CHECK(ops->perf_reset != NULL);
    CHECK(ops->last_error != NULL);
    CHECK(ops->last_error(NULL) == 0u);
    printf("[PASS] driver ops table\n");
}

/* ---------------- 2. FP16 / BF16 转换 ---------------- */

static void test_fp_conv(void) {
    const float vals[] = { 0.0f, -0.0f, 1.0f, -2.5f, 0.125f, 42.25f, -128.0f };
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
        float f = vals[i];
        float fh = q1_fp16_to_f32(q1_f32_to_fp16(f));
        float fb = q1_bf16_to_f32(q1_f32_to_bf16(f));
        CHECK(fabsf(fh - f) <= 1e-3f);
        CHECK(fabsf(fb - f) <= 0.5f);
    }
    printf("[PASS] util/q1-fp conversions\n");
}

/* ---------------- 3. util/q1-quant Trait 表与纯软线性层 ---------------- */

static void fill_q1_0_matrix(uint8_t* dst, uint32_t N, uint32_t K, uint32_t seed) {
    uint32_t groups = K / 128u;
    uint32_t s = seed;
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t g = 0; g < groups; g++) {
            uint8_t* blk = dst + ((size_t)n * groups + g) * 18u;
            s = s * 1664525u + 1013904223u;
            float scale = 0.05f + 0.01f * (float)((s >> 16) & 0x1Fu);
            uint16_t hs = q1_f32_to_fp16(scale);
            blk[0] = (uint8_t)(hs & 0xFFu);
            blk[1] = (uint8_t)(hs >> 8);
            for (uint32_t b = 0; b < 16u; b++) {
                s = s * 1664525u + 1013904223u;
                blk[2u + b] = (uint8_t)(s >> 24);
            }
        }
    }
}

static void ref_q1_0_linear(const uint8_t* raw_q1, uint32_t M, uint32_t N, uint32_t K,
                            const float* x, const float* bias, Q1_SoftAct act,
                            Q1_SoftFuse fuse, const float* aux, float* y) {
    uint32_t groups = K / 128u;
    float* w_row = malloc((size_t)K * sizeof(float));
    int8_t* x_q = malloc((size_t)K * sizeof(int8_t));
    float* x_s = malloc((size_t)groups * sizeof(float));
    CHECK(w_row && x_q && x_s);

    for (uint32_t m = 0; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        for (uint32_t g = 0; g < groups; g++) {
            float absmax = 0.0f;
            for (uint32_t i = 0; i < 128u; i++) {
                float a = fabsf(xm[g * 128u + i]);
                if (a > absmax) absmax = a;
            }
            if (!(absmax > 0.0f)) {
                memset(x_q + g * 128u, 0, 128u);
                x_s[g] = 0.0f;
            } else {
                x_s[g] = absmax / 127.0f;
                float inv = 127.0f / absmax;
                for (uint32_t i = 0; i < 128u; i++) {
                    int32_t qi = (int32_t)(xm[g * 128u + i] * inv);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    x_q[g * 128u + i] = (int8_t)qi;
                }
            }
        }

        for (uint32_t n = 0; n < N; n++) {
            const uint8_t* wn = raw_q1 + (size_t)n * groups * 18u;
            float acc = 0.0f;
            for (uint32_t g = 0; g < groups; g++) {
                const uint8_t* blk = wn + (size_t)g * 18u;
                uint16_t hs = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                float ws = q1_fp16_to_f32(hs);
                int32_t dot = 0;
                for (uint32_t i = 0; i < 128u; i++) {
                    int sgn = ((blk[2u + (i >> 3)] >> (i & 7u)) & 1u) ? 1 : -1;
                    dot += sgn * (int32_t)x_q[g * 128u + i];
                }
                acc += ((float)dot * ws) * x_s[g];
            }
            if (bias) acc += bias[n];
            if (act == Q1_SOFT_ACT_SILU)
                acc = acc / (1.0f + expf(-acc));
            else if (act == Q1_SOFT_ACT_GELU)
                acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865475244f));
            else if (act == Q1_SOFT_ACT_RELU)
                acc = acc > 0.0f ? acc : 0.0f;
            if (fuse == Q1_SOFT_FUSE_ADD && aux)
                acc += aux[(size_t)m * N + n];
            else if (fuse == Q1_SOFT_FUSE_MUL && aux)
                acc *= aux[(size_t)m * N + n];
            y[(size_t)m * N + n] = acc;
        }
    }
    free(w_row);
    free(x_q);
    free(x_s);
}

static void test_quant_traits_and_linear(void) {
    /* Trait 查询与字节数计算 */
    const Q1_QuantInfo* qi = Q1_QuantFind(Q1_GGUF_TYPE_Q1_0);
    CHECK(qi != NULL && qi->group_size == 128u && qi->block_bytes == 18u && qi->is_quant == 1);
    CHECK(Q1_QuantFind(Q1_GGUF_TYPE_F32) != NULL);
    CHECK(Q1_QuantFind(Q1_GGUF_TYPE_F16) != NULL);
    CHECK(Q1_QuantFind(Q1_GGUF_TYPE_BF16) != NULL);
    CHECK(Q1_QuantFind(9999u) == NULL);

    size_t row_bytes = 0u;
    CHECK(Q1_QuantRowBytes(Q1_GGUF_TYPE_Q1_0, 256u, &row_bytes) == Q1_OK && row_bytes == 36u);
    CHECK(Q1_QuantRowBytes(Q1_GGUF_TYPE_Q1_0, 100u, &row_bytes) == Q1_EINVAL);
    CHECK(Q1_QuantRowBytes(9999u, 128u, &row_bytes) == Q1_ENOTSUP);

    /* Q1_0 行反量化检验 */
    uint8_t q1_blk[18];
    uint16_t hs = q1_f32_to_fp16(0.5f);
    q1_blk[0] = (uint8_t)(hs & 0xFFu);
    q1_blk[1] = (uint8_t)(hs >> 8);
    for (uint32_t b = 0; b < 16u; b++) q1_blk[2u + b] = 0xAAu; /* 奇数位 +1, 偶数位 -1 */
    float deq[128];
    CHECK(Q1_QuantDequantRow(Q1_GGUF_TYPE_Q1_0, q1_blk, deq, 128u) == Q1_OK);
    for (uint32_t i = 0; i < 128u; i++)
        CHECK(fabsf(deq[i] - ((i & 1u) ? 0.5f : -0.5f)) < 1e-6f);

    /* 分别覆盖 N=16 (LUT4 路径) 与 N=40 (LUT8 路径) + bias + SiLU + ADD */
    const uint32_t test_ns[] = { 16u, 40u };
    Q1_SoftScratch scratch;
    memset(&scratch, 0, sizeof scratch);

    for (size_t ti = 0; ti < 2u; ti++) {
        uint32_t M = 3u, N = test_ns[ti], K = 256u;
        size_t w_bytes = (size_t)N * (K / 128u) * 18u;
        uint8_t* raw_w = malloc(w_bytes);
        float* x       = malloc((size_t)M * K * sizeof(float));
        float* bias    = malloc((size_t)N * sizeof(float));
        float* aux     = malloc((size_t)M * N * sizeof(float));
        float* y_got   = malloc((size_t)M * N * sizeof(float));
        float* y_ref   = malloc((size_t)M * N * sizeof(float));
        CHECK(raw_w && x && bias && aux && y_got && y_ref);

        fill_q1_0_matrix(raw_w, N, K, 1234u + (uint32_t)ti);
        for (uint32_t i = 0; i < M * K; i++) x[i] = sinf((float)i * 0.13f);
        for (uint32_t i = 0; i < N; i++)     bias[i] = 0.02f * (float)i - 0.3f;
        for (uint32_t i = 0; i < M * N; i++) aux[i] = cosf((float)i * 0.07f);

        Q1_SoftWeight w;
        CHECK(Q1_SoftWeightInit(&w, Q1_GGUF_TYPE_Q1_0, K, N, raw_w, w_bytes) == Q1_OK);

        Q1_SoftPostOp post = { bias, Q1_SOFT_ACT_SILU, Q1_SOFT_FUSE_ADD, aux, (size_t)N * sizeof(float) };
        Q1_Perf perf;
        memset(&perf, 0, sizeof perf);
        CHECK(Q1_SoftLinear(&scratch, &w, x, Q1_DTYPE_F32, (size_t)K * sizeof(float),
                            y_got, Q1_DTYPE_F32, (size_t)N * sizeof(float),
                            M, &post, &perf) == Q1_OK);
        CHECK(perf.matmul_ops == 1u);
        CHECK(perf.logical_macs == (uint64_t)M * N * K);

        ref_q1_0_linear(raw_w, M, N, K, x, bias, Q1_SOFT_ACT_SILU, Q1_SOFT_FUSE_ADD, aux, y_ref);
        for (uint32_t i = 0; i < M * N; i++)
            CHECK(fabsf(y_got[i] - y_ref[i]) < 1e-4f);

        Q1_SoftWeightFree(&w);
        free(raw_w); free(x); free(bias); free(aux); free(y_got); free(y_ref);
    }

    /* 混合精度验证：BF16 权重通过同一套 Q1_SoftWeight / Q1_SoftLinear 执行 */
    {
        uint32_t M = 2u, N = 5u, K = 8u;
        uint16_t w_bf16[40];
        float x[16], y_got[10];
        for (uint32_t i = 0; i < 40u; i++) w_bf16[i] = q1_f32_to_bf16((float)((int)i - 20) * 0.25f);
        for (uint32_t i = 0; i < 16u; i++) x[i] = (float)((int)i - 8) * 0.5f;

        Q1_SoftWeight w;
        CHECK(Q1_SoftWeightInit(&w, Q1_GGUF_TYPE_BF16, K, N, w_bf16, sizeof w_bf16) == Q1_OK);
        CHECK(Q1_SoftLinear(&scratch, &w, x, Q1_DTYPE_F32, (size_t)K * sizeof(float),
                            y_got, Q1_DTYPE_F32, (size_t)N * sizeof(float),
                            M, NULL, NULL) == Q1_OK);
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t n = 0; n < N; n++) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; k++)
                    ref += x[m * K + k] * q1_bf16_to_f32(w_bf16[n * K + k]);
                CHECK(fabsf(y_got[m * N + n] - ref) < 1e-5f);
            }
        }
        Q1_SoftWeightFree(&w);
    }

    Q1_SoftScratchFree(&scratch);
    printf("[PASS] util/q1-quant traits & soft linear\n");
}

/* ---------------- 4. util/q1-gguf 合成文件闭环 ---------------- */

static void wr_u32(FILE* f, uint32_t v) { CHECK(fwrite(&v, 4, 1, f) == 1); }
static void wr_u64(FILE* f, uint64_t v) { CHECK(fwrite(&v, 8, 1, f) == 1); }
static void wr_str(FILE* f, const char* s) {
    uint64_t len = (uint64_t)strlen(s);
    wr_u64(f, len);
    CHECK(fwrite(s, 1, (size_t)len, f) == (size_t)len);
}

static void test_gguf_roundtrip(void) {
    const char* path = "/tmp/q1_sw_framework_test.gguf";
    FILE* f = fopen(path, "wb");
    CHECK(f != NULL);

    /* GGUF v3 header: magic, version=3, n_tensors=2, n_kv=2 */
    CHECK(fwrite("GGUF", 1, 4, f) == 4);
    wr_u32(f, 3u);
    wr_u64(f, 2u);
    wr_u64(f, 2u);

    /* KV 0: general.architecture = "qwen3" (type 8 = STRING) */
    wr_str(f, "general.architecture");
    wr_u32(f, 8u);
    wr_str(f, "qwen3");

    /* KV 1: test.magic = 42 (type 4 = U32) */
    wr_str(f, "test.magic");
    wr_u32(f, 4u);
    wr_u32(f, 42u);

    /* Tensor 0: norm.weight F32 [4], offset 0 (16 bytes) */
    wr_str(f, "norm.weight");
    wr_u32(f, 1u);
    wr_u64(f, 4u);
    wr_u32(f, Q1_GGUF_TYPE_F32);
    wr_u64(f, 0u);

    /* Tensor 1: proj.weight Q1_0 [128, 2], offset 32 (36 bytes) */
    wr_str(f, "proj.weight");
    wr_u32(f, 2u);
    wr_u64(f, 128u);
    wr_u64(f, 2u);
    wr_u32(f, Q1_GGUF_TYPE_Q1_0);
    wr_u64(f, 32u);

    /* Pad header to 32-byte alignment */
    long cur = ftell(f);
    CHECK(cur > 0);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    for (size_t i = 0; i < pad; i++) fputc(0, f);

    /* Payload: norm.weight (16B) + 16B pad + proj.weight (36B) */
    const float norm_vals[4] = { 1.0f, 2.0f, -3.5f, 4.25f };
    CHECK(fwrite(norm_vals, sizeof(float), 4, f) == 4);
    uint8_t zeros[16] = {0};
    CHECK(fwrite(zeros, 1, 16, f) == 16);

    uint8_t proj_raw[36];
    fill_q1_0_matrix(proj_raw, 2u, 128u, 77u);
    CHECK(fwrite(proj_raw, 1, sizeof proj_raw, f) == sizeof proj_raw);
    fclose(f);

    Q1_Gguf* g = NULL;
    CHECK(Q1_GgufOpen(path, &g) == Q1_OK);

    const char* arch = NULL;
    uint32_t magic = 0u;
    CHECK(Q1_GgufGetStr(g, "general.architecture", &arch) == Q1_OK && strcmp(arch, "qwen3") == 0);
    CHECK(Q1_GgufGetU32(g, "test.magic", &magic) == Q1_OK && magic == 42u);

    float* got_norm = NULL;
    CHECK(Q1_GgufReadF32Tensor(g, &got_norm, 4u, "norm.weight") == Q1_OK);
    for (int i = 0; i < 4; i++)
        CHECK(got_norm[i] == norm_vals[i]);
    free(got_norm);

    const Q1_GgufTensor* tp = Q1_GgufFindTensor(g, "proj.weight");
    CHECK(tp != NULL && tp->type == Q1_GGUF_TYPE_Q1_0 && tp->bytes == 36u);
    uint8_t got_proj[36];
    CHECK(Q1_GgufReadTensor(g, tp, got_proj, sizeof got_proj) == Q1_OK);
    CHECK(memcmp(got_proj, proj_raw, sizeof proj_raw) == 0);

    Q1_GgufClose(g);
    unlink(path);
    printf("[PASS] util/q1-gguf synthetic roundtrip\n");
}

/* ---------------- 5. 模型推理包 .so ABI 契约校验 ---------------- */

static void check_pkg_so(const char* path,
                         const char* expect_name,
                         const char* expect_family,
                         Q1_TaskKind expect_task,
                         uint32_t expect_hw_id) {
    void* dl = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "dlopen('%s') failed: %s\n", path, dlerror());
        exit(1);
    }
    void* sym = dlsym(dl, Q1_MODEL_PKG_SYMBOL);
    CHECK(sym != NULL);

    Q1_ModelPkgGetFn fn = NULL;
    memcpy(&fn, &sym, sizeof fn);
    const Q1_ModelPkg* pkg = fn();
    CHECK(pkg != NULL);
    CHECK(pkg->abi_version == Q1_MODEL_ABI_VERSION);
    CHECK(pkg->task_kind == expect_task);
    CHECK(pkg->pkg_name && strcmp(pkg->pkg_name, expect_name) == 0);
    CHECK(pkg->model_family && strcmp(pkg->model_family, expect_family) == 0);
    CHECK(pkg->required_hw_id == expect_hw_id);
    CHECK(pkg->ops != NULL);

    if (expect_task == Q1_TASK_LLM) {
        const Q1_LlmOps* ops = (const Q1_LlmOps*)pkg->ops;
        CHECK(ops->open && ops->close && ops->forward && ops->generate &&
              ops->get_config && ops->get_stats && ops->last_error);
    } else if (expect_task == Q1_TASK_IMG2IMG) {
        const Q1_Img2ImgOps* ops = (const Q1_Img2ImgOps*)pkg->ops;
        CHECK(ops->open && ops->close && ops->run && ops->forward_f32 &&
              ops->get_config && ops->get_stats && ops->last_error);
    }

    dlclose(dl);
}

static void test_model_packages(void) {
    check_pkg_so("build/models/q1_qwen3_soft.so", "qwen3_soft", "qwen3", Q1_TASK_LLM, Q1_HW_ID_SOFT);
    check_pkg_so("build/models/q1_qwen3_q1v3.so", "qwen3_q1v3", "qwen3", Q1_TASK_LLM, Q1_HW_ID_V3);
    check_pkg_so("build/models/q1_mae_soft.so",   "mae_soft",   "mae",   Q1_TASK_IMG2IMG, Q1_HW_ID_SOFT);
    printf("[PASS] model plugin .so ABI & platform contracts\n");
}

int main(void) {
    test_driver_ops();
    test_fp_conv();
    test_quant_traits_and_linear();
    test_gguf_roundtrip();
    test_model_packages();
    printf("All Q1-NPU software framework tests passed.\n");
    return 0;
}
