/*
 * q1-infer.c —— Q1-NPU 插件化推理与性能剖析宿主工具。
 *
 * 用法：
 *   ./q1-infer PKG.so MODEL.gguf [options]
 *   ./q1-infer build/models/q1_qwen3_soft.so qwen3-zh-nano-sft.gguf --stats
 *   ./q1-infer build/models/q1_qwen3_q1v3.so qwen3-zh-nano-sft.gguf --stats
 *   ./q1-infer build/models/q1_mae_soft.so mae.gguf --input in.jpg --output out.png --grid cmp.png --stats
 *
 * 设计特点：
 * 1. 推理包 (.so) 通过 model/model.h 声明目标平台 required_hw_id：
 *    - Q1_HW_ID_SOFT(0)：纯 C 软件平台，宿主不打开硬件驱动；
 *    - 非 0（如 Q1_HW_ID_V3 / Q1_HW_ID_V4）：宿主自动打开底层驱动、校验 CORE_ID 匹配，
 *      并将 (Q1_Driver, const Q1_DrvOps*) 注入推理包；
 * 2. 按 task_kind 自动路由至 model/llm.h (Q1_TASK_LLM) 或 model/img2img.h (Q1_TASK_IMG2IMG)。
 */

#define _POSIX_C_SOURCE 200809L

#include "driver/q1-driver.h"
#include "model/img2img.h"
#include "model/llm.h"
#include "util/q1-format.h"
#include "util/q1-gguf.h"
#include "util/q1-imgio.h"

#ifndef Q1_INFER_STATIC_SOFT
#include <dlfcn.h>
#endif
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef Q1_SW_VERSION
#define Q1_SW_VERSION "dev"
#endif

#ifdef Q1_INFER_STATIC_SOFT
extern const Q1_ModelPkg* q1_pkg_qwen3_soft_get(void);
extern const Q1_ModelPkg* q1_pkg_mae_soft_get(void);

static const Q1_ModelPkgGetFn g_static_soft_pkgs[] = {
    q1_pkg_qwen3_soft_get,
    q1_pkg_mae_soft_get
};
#endif

typedef struct {
    const char* pkg_path;
    const char* model_path;
    const char* backend;
    /* LLM options */
    const char* prompt;
    const char* ids_path;
    uint32_t steps;
    uint32_t ctx_len;
    uint32_t batch_len;
    Q1_DType dtype;
    float temp;
    float top_p;
    uint32_t top_k;
    float rep_penalty;
    uint64_t seed;
    int chat;
    /* Img2Img options */
    const char* input_path;
    const char* output_path;
    const char* grid_path;
    float mask_ratio;
    int composite_visible;
    int kitty;
    uint32_t kitty_cols;
    int show_stats;
    int check_only;
    int list_pkgs;
} CliArgs;

static const char* task_kind_name(Q1_TaskKind kind) {
    switch (kind) {
    case Q1_TASK_LLM:     return "llm";
    case Q1_TASK_IMG2IMG: return "img2img";
    default:              return "unknown";
    }
}

static void print_usage(const char* prog) {
    fprintf(stderr,
#ifdef Q1_INFER_STATIC_SOFT
            "Usage: %s [MODEL_FAMILY|PKG_NAME] MODEL.gguf [options]\n"
            "       %s --list\n"
            "  (Pure-CPU static build: omits PKG to auto-detect from GGUF general.architecture)\n"
#else
            "Usage: %s PKG.so MODEL.gguf [options]\n"
#endif
            "Common options:\n"
            "  --check               Validate GGUF by loading model without running inference\n"
#ifdef Q1_INFER_STATIC_SOFT
            "  --list                List built-in pure-CPU model packages and exit\n"
#else
            "  --backend auto|remote Hardware transport (default: auto by package required_hw_id)\n"
#endif
            "  --batch N             Max GEMM batch size (default: auto)\n"
            "  --dtype f32|bf16|f16  Activation/output dtype (default: bf16)\n"
            "  --seed N              RNG seed (default: 42)\n"
            "  --stats               Print stage breakdown & hardware cycle stats\n"
            "LLM options (Q1_TASK_LLM):\n"
            "  --prompt TEXT         Input prompt text (default: \"春天\")\n"
            "  --ids FILE            Read whitespace-separated token IDs from file\n"
            "  --steps N             Max new tokens to generate (default: 40)\n"
            "  --ctx N               KV cache capacity (default: auto, min(train_ctx, 1024))\n"
            "  --chat                Wrap prompt with model chat template\n"
            "  --temp FLOAT          Sampling temperature, 0 for greedy (default: 0)\n"
            "  --top-k N             Top-K cutoff when temp > 0, 0 to disable (default: 40)\n"
            "  --top-p FLOAT         Nucleus top-p when temp > 0 (default: 0.9)\n"
            "  --rep-penalty FLOAT   Repetition penalty, 1.0 to disable (default: 1.1)\n"
            "Img2Img options (Q1_TASK_IMG2IMG):\n"
            "  --input FILE          Input image (PNG/JPG/BMP/PPM)\n"
            "  --output FILE         Save output image to path (optional; omitted = no file saved)\n"
            "  --grid FILE           Save side-by-side Original|Masked|Output image (optional)\n"
            "  --kitty               Display image in terminal via Kitty Graphics Protocol\n"
            "  --kitty-cols N        Kitty display width in terminal columns (default: auto)\n"
            "  --mask-ratio FLOAT    Random patch mask ratio in [0, 1) (default: 0.5)\n"
            "  --no-composite        Output pure model prediction without visible-patch copy\n",
#ifdef Q1_INFER_STATIC_SOFT
            prog, prog);
#else
            prog);
#endif
}

static int parse_u32(const char* s, uint32_t* out) {
    if (!s || !*s)
        return 0;
    errno = 0;
    char* end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || *end != '\0' || v > UINT32_MAX)
        return 0;
    *out = (uint32_t)v;
    return 1;
}

static int parse_args(int argc, char** argv, CliArgs* a) {
    memset(a, 0, sizeof *a);
    a->steps             = 40u;
    a->ctx_len           = 0u;
    a->dtype             = Q1_DTYPE_BF16;
    a->temp              = 0.0f;
    a->top_p             = 0.9f;
    a->top_k             = 40u;
    a->rep_penalty       = 1.1f;
    a->seed              = 42ull;
    a->mask_ratio        = 0.5f;
    a->composite_visible = 1;

    const char* env_be = getenv("Q1_BACKEND");
    a->backend = (env_be && *env_be) ? env_be : "auto";

    const char* pos_args[2] = { NULL, NULL };
    int pos_count = 0;

    for (int i = 1; i < argc; i++) {
        const char* arg = argv[i];
        if (strcmp(arg, "--check") == 0) {
            a->check_only = 1;
        } else if (strcmp(arg, "--list") == 0) {
            a->list_pkgs = 1;
        } else if (strcmp(arg, "--chat") == 0) {
            a->chat = 1;
        } else if (strcmp(arg, "--stats") == 0) {
            a->show_stats = 1;
        } else if (strcmp(arg, "--no-composite") == 0) {
            a->composite_visible = 0;
        } else if (strcmp(arg, "--kitty") == 0) {
            a->kitty = 1;
        } else if (strcmp(arg, "--kitty-cols") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &a->kitty_cols)) return 0;
        } else if (strcmp(arg, "--backend") == 0 && i + 1 < argc) {
            a->backend = argv[++i];
        } else if (strcmp(arg, "--prompt") == 0 && i + 1 < argc) {
            a->prompt = argv[++i];
        } else if (strcmp(arg, "--ids") == 0 && i + 1 < argc) {
            a->ids_path = argv[++i];
        } else if (strcmp(arg, "--input") == 0 && i + 1 < argc) {
            a->input_path = argv[++i];
        } else if (strcmp(arg, "--output") == 0 && i + 1 < argc) {
            a->output_path = argv[++i];
        } else if (strcmp(arg, "--grid") == 0 && i + 1 < argc) {
            a->grid_path = argv[++i];
        } else if (strcmp(arg, "--mask-ratio") == 0 && i + 1 < argc) {
            char* end = NULL;
            a->mask_ratio = strtof(argv[++i], &end);
            if (!end || *end != '\0') return 0;
        } else if (strcmp(arg, "--steps") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &a->steps)) return 0;
        } else if (strcmp(arg, "--ctx") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &a->ctx_len) || a->ctx_len == 0) return 0;
        } else if (strcmp(arg, "--batch") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &a->batch_len)) return 0;
        } else if (strcmp(arg, "--dtype") == 0 && i + 1 < argc) {
            const char* dt = argv[++i];
            if (strcmp(dt, "f32") == 0)       a->dtype = Q1_DTYPE_F32;
            else if (strcmp(dt, "bf16") == 0) a->dtype = Q1_DTYPE_BF16;
            else if (strcmp(dt, "f16") == 0)  a->dtype = Q1_DTYPE_F16;
            else return 0;
        } else if (strcmp(arg, "--temp") == 0 && i + 1 < argc) {
            char* end = NULL;
            a->temp = strtof(argv[++i], &end);
            if (!end || *end != '\0') return 0;
        } else if (strcmp(arg, "--top-k") == 0 && i + 1 < argc) {
            if (!parse_u32(argv[++i], &a->top_k)) return 0;
        } else if (strcmp(arg, "--top-p") == 0 && i + 1 < argc) {
            char* end = NULL;
            a->top_p = strtof(argv[++i], &end);
            if (!end || *end != '\0') return 0;
        } else if (strcmp(arg, "--rep-penalty") == 0 && i + 1 < argc) {
            char* end = NULL;
            a->rep_penalty = strtof(argv[++i], &end);
            if (!end || *end != '\0') return 0;
        } else if (strcmp(arg, "--seed") == 0 && i + 1 < argc) {
            uint32_t s32 = 0;
            if (!parse_u32(argv[++i], &s32)) return 0;
            a->seed = (uint64_t)s32;
        } else if (arg[0] != '-') {
            if (pos_count < 2)
                pos_args[pos_count++] = arg;
            else
                return 0;
        } else {
            return 0;
        }
    }

#ifdef Q1_INFER_STATIC_SOFT
    if (a->list_pkgs)
        return pos_count == 0;
    if (pos_count == 1) {
        a->pkg_path   = NULL;
        a->model_path = pos_args[0];
    } else if (pos_count == 2) {
        a->pkg_path   = pos_args[0];
        a->model_path = pos_args[1];
    } else {
        return 0;
    }
    return a->model_path != NULL && !(a->prompt && a->ids_path);
#else
    if (a->list_pkgs)
        return 0;
    if (pos_count != 2)
        return 0;
    a->pkg_path   = pos_args[0];
    a->model_path = pos_args[1];
    return a->pkg_path != NULL && a->model_path != NULL && !(a->prompt && a->ids_path);
#endif
}

static void print_gguf_check_summary(const char* model_path) {
    Q1_Gguf* gguf = NULL;
    if (Q1_GgufOpen(model_path, &gguf) != Q1_OK)
        return;

    struct {
        uint32_t type;
        size_t   count;
        uint64_t bytes;
    } buckets[32];
    size_t n_buckets = 0u;
    size_t n_tensors = Q1_GgufTensorCount(gguf);
    uint64_t total_bytes = 0u;

    for (size_t i = 0; i < n_tensors; i++) {
        const Q1_GgufTensor* t = Q1_GgufTensorAt(gguf, i);
        if (!t)
            continue;
        total_bytes += (uint64_t)t->bytes;
        size_t b = 0u;
        for (; b < n_buckets; b++) {
            if (buckets[b].type == t->type)
                break;
        }
        if (b < n_buckets) {
            buckets[b].count++;
            buckets[b].bytes += (uint64_t)t->bytes;
        } else if (n_buckets < 32u) {
            buckets[n_buckets].type  = t->type;
            buckets[n_buckets].count = 1u;
            buckets[n_buckets].bytes = (uint64_t)t->bytes;
            n_buckets++;
        }
    }

    printf("  GGUF Tensors : %zu (%.2f MiB)", n_tensors, (double)total_bytes / (1024.0 * 1024.0));
    if (n_buckets > 0u) {
        printf(" [");
        for (size_t b = 0; b < n_buckets; b++) {
            printf("%s%s=%zu", b ? ", " : "", Q1_FormatName(buckets[b].type), buckets[b].count);
        }
        printf("]");
    }
    putchar('\n');
    Q1_GgufClose(gguf);
}

static int on_token_stdout(int32_t token_id, const char* bytes, size_t len, void* user) {
    (void)token_id;
    (void)user;
    if (len > 0) {
        fwrite(bytes, 1, len, stdout);
        fflush(stdout);
    }
    return 0;
}

static int run_from_ids_file(const Q1_LlmOps* ops, Q1_LlmCtx model, const CliArgs* a) {
    Q1_LlmConfig cfg;
    ops->get_config(model, &cfg);

    FILE* fp = fopen(a->ids_path, "r");
    if (!fp) {
        fprintf(stderr, "error: cannot open '%s'\n", a->ids_path);
        return 1;
    }

    int32_t* ids = malloc((size_t)cfg.max_seq_len * sizeof(int32_t));
    float* logits = malloc((size_t)cfg.vocab_size * sizeof(float));
    if (!ids || !logits) {
        fclose(fp);
        free(ids);
        free(logits);
        return 1;
    }

    uint32_t count = 0;
    long v = 0;
    while (fscanf(fp, "%ld", &v) == 1) {
        if (v < 0 || (uint64_t)v >= cfg.vocab_size || count >= cfg.max_seq_len) {
            fprintf(stderr, "error: invalid or too many token IDs in '%s'\n", a->ids_path);
            fclose(fp);
            free(ids);
            free(logits);
            return 1;
        }
        ids[count++] = (int32_t)v;
    }
    fclose(fp);
    if (count == 0) {
        fprintf(stderr, "error: '%s' contains no token IDs\n", a->ids_path);
        free(ids);
        free(logits);
        return 1;
    }

    if (ops->forward(model, ids, count, a->steps > 0 ? logits : NULL) != Q1_OK) {
        fprintf(stderr, "error: %s\n", ops->last_error());
        free(ids);
        free(logits);
        return 1;
    }

    for (uint32_t step = 0; step < a->steps; step++) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < cfg.vocab_size; i++) {
            if (logits[i] > logits[best])
                best = i;
        }
        int32_t next = (int32_t)best;
        if (ops->is_eog(model, next))
            break;

        const char* piece = NULL;
        size_t plen = 0;
        if (ops->token_bytes(model, next, &piece, &plen) == Q1_OK && plen > 0) {
            fwrite(piece, 1, plen, stdout);
            fflush(stdout);
        }
        if (step + 1u == a->steps || ops->pos(model) >= cfg.max_seq_len)
            break;
        if (ops->forward(model, &next, 1u, logits) != Q1_OK) {
            fprintf(stderr, "\nerror: %s\n", ops->last_error());
            free(ids);
            free(logits);
            return 1;
        }
    }
    putchar('\n');
    free(ids);
    free(logits);
    return 0;
}

static void print_device_time_share(const Q1_ModelPkg* pkg, uint64_t total_ns, const Q1_Perf* perf) {
    if (!pkg || pkg->required_hw_id == Q1_HW_ID_SOFT || total_ns == 0u)
        return;

    uint64_t npu_ns = perf->hw_submit_ns <= total_ns ? perf->hw_submit_ns : total_ns;
    uint64_t cpu_ns = total_ns - npu_ns;
    double npu_pct  = 100.0 * (double)npu_ns / (double)total_ns;
    double cpu_pct  = 100.0 * (double)cpu_ns / (double)total_ns;

    fprintf(stderr, "  Device Time Share : NPU %5.1f%% (%.2f ms", npu_pct, (double)npu_ns / 1e6);
    if (perf->hw_submit_ns > 0u && perf->hw_cycles > 0u) {
        double est_mhz = (double)perf->hw_cycles * 1e3 / (double)perf->hw_submit_ns;
        fprintf(stderr, ", est. %.1f MHz", est_mhz);
    }
    fprintf(stderr, ") | CPU %5.1f%% (%.2f ms)\n", cpu_pct, (double)cpu_ns / 1e6);
}

static void print_hw_counters(const Q1_Perf* perf) {
    if (perf->hw_counter_count == 0u)
        return;
    fprintf(stderr, "HW Perf Counters:\n");
    for (uint32_t i = 0; i < perf->hw_counter_count; i++) {
        const Q1_PerfCounter* c = &perf->hw_counters[i];
        const char* name = c->name ? c->name : "unknown";
        if (c->unit == Q1_COUNTER_CYCLES &&
            strcmp(name, "cycles") != 0 &&
            perf->hw_cycles > 0u) {
            double pct = 100.0 * (double)c->value / (double)perf->hw_cycles;
            fprintf(stderr, "  %-17s : %12" PRIu64 " (%5.1f%% of cycles)\n",
                    name, c->value, pct);
        } else if (c->unit == Q1_COUNTER_BYTES) {
            fprintf(stderr, "  %-17s : %12" PRIu64 " B (%.2f MiB)\n",
                    name, c->value, (double)c->value / (1024.0 * 1024.0));
        } else {
            fprintf(stderr, "  %-17s : %12" PRIu64 "\n", name, c->value);
        }
    }
}

static void print_llm_stats(const Q1_ModelPkg* pkg, const Q1_LlmOps* ops, const Q1_LlmCtx model) {
    Q1_LlmConfig cfg;
    Q1_LlmStats st;
    ops->get_config(model, &cfg);
    ops->get_stats(model, &st);

    double load_ms    = (double)st.load_ns / 1e6;
    double prefill_ms = (double)st.prefill_ns / 1e6;
    double decode_ms  = (double)st.decode_ns / 1e6;
    double compute_ns = (double)(st.linear_ns + st.norm_rope_ns + st.attn_ns + st.embed_ns);
    if (compute_ns <= 0.0)
        compute_ns = 1.0;

    fprintf(stderr,
            "\n--- Q1-Infer Performance Summary (%s) ---\n"
            "Model       : L=%u C=%u FF=%u H=%u/%u HD=%u V=%u\n"
            "Load        : %.2f ms\n"
            "Prefill     : %" PRIu64 " tokens in %.2f ms (%.2f tok/s)\n"
            "Decode      : %" PRIu64 " tokens in %.2f ms (%.2f tok/s)\n"
            "Stage Breakdown:\n"
            "  Linear (+PostOp)  : %8.2f ms (%5.1f%%)\n"
            "  Norm + RoPE       : %8.2f ms (%5.1f%%)\n"
            "  GQA Attention     : %8.2f ms (%5.1f%%)\n"
            "  Embedding         : %8.2f ms (%5.1f%%)\n"
            "Execution Counters:\n"
            "  Submits / Ops     : %" PRIu64 " / %" PRIu64 "\n"
            "  Logical MACs      : %" PRIu64 "\n",
            pkg->pkg_name ? pkg->pkg_name : "unknown",
            cfg.n_layers, cfg.hidden_size, cfg.ffn_size,
            cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size,
            load_ms,
            st.prefill_tokens, prefill_ms,
            st.prefill_ns ? ((double)st.prefill_tokens * 1e9 / (double)st.prefill_ns) : 0.0,
            st.decode_tokens, decode_ms,
            st.decode_ns ? ((double)st.decode_tokens * 1e9 / (double)st.decode_ns) : 0.0,
            (double)st.linear_ns / 1e6,    100.0 * (double)st.linear_ns / compute_ns,
            (double)st.norm_rope_ns / 1e6, 100.0 * (double)st.norm_rope_ns / compute_ns,
            (double)st.attn_ns / 1e6,      100.0 * (double)st.attn_ns / compute_ns,
            (double)st.embed_ns / 1e6,     100.0 * (double)st.embed_ns / compute_ns,
            st.perf.submit_calls, st.perf.matmul_ops,
            st.perf.logical_macs);
    if (st.perf.hw_insns > 0u || st.perf.hw_cycles > 0u) {
        fprintf(stderr, "  HW Insns / Cycles : %" PRIu64 " / %" PRIu64 "\n",
                st.perf.hw_insns, st.perf.hw_cycles);
    }
    uint64_t total_ns = st.prefill_ns + st.decode_ns;
    if (total_ns == 0u)
        total_ns = st.linear_ns + st.norm_rope_ns + st.attn_ns + st.embed_ns;
    print_device_time_share(pkg, total_ns, &st.perf);
    print_hw_counters(&st.perf);
}

static void print_img2img_stats(const Q1_ModelPkg* pkg, const Q1_Img2ImgOps* ops, const Q1_Img2ImgCtx model) {
    Q1_Img2ImgConfig cfg;
    Q1_Img2ImgStats st;
    ops->get_config(model, &cfg);
    ops->get_stats(model, &st);

    double load_ms  = (double)st.load_ns / 1e6;
    double infer_ms = (double)st.infer_ns / 1e6;
    double compute_ns = (double)(st.linear_ns + st.norm_act_ns + st.attn_ns + st.io_ns);
    if (compute_ns <= 0.0)
        compute_ns = 1.0;

    fprintf(stderr,
            "\n--- Q1-Infer Performance Summary (%s) ---\n"
            "Model       : %ux%ux%u -> %ux%ux%u (mask_gran=%u, mask_len=%u)\n"
            "Load        : %.2f ms\n"
            "Infer       : %" PRIu64 " images in %.2f ms (%.2f img/s)\n"
            "Stage Breakdown:\n"
            "  Linear (+PostOp)  : %8.2f ms (%5.1f%%)\n"
            "  Norm + Act        : %8.2f ms (%5.1f%%)\n"
            "  Attention         : %8.2f ms (%5.1f%%)\n"
            "  Patch / IO        : %8.2f ms (%5.1f%%)\n"
            "Execution Counters:\n"
            "  Submits / Ops     : %" PRIu64 " / %" PRIu64 "\n"
            "  Logical MACs      : %" PRIu64 "\n",
            pkg->pkg_name ? pkg->pkg_name : "unknown",
            cfg.in_width, cfg.in_height, cfg.in_channels,
            cfg.out_width, cfg.out_height, cfg.out_channels,
            cfg.mask_granularity, cfg.mask_len,
            load_ms,
            st.infer_count, infer_ms,
            st.infer_ns ? ((double)st.infer_count * 1e9 / (double)st.infer_ns) : 0.0,
            (double)st.linear_ns / 1e6,   100.0 * (double)st.linear_ns / compute_ns,
            (double)st.norm_act_ns / 1e6, 100.0 * (double)st.norm_act_ns / compute_ns,
            (double)st.attn_ns / 1e6,     100.0 * (double)st.attn_ns / compute_ns,
            (double)st.io_ns / 1e6,       100.0 * (double)st.io_ns / compute_ns,
            st.perf.submit_calls, st.perf.matmul_ops,
            st.perf.logical_macs);
    if (st.perf.hw_insns > 0u || st.perf.hw_cycles > 0u) {
        fprintf(stderr, "  HW Insns / Cycles : %" PRIu64 " / %" PRIu64 "\n",
                st.perf.hw_insns, st.perf.hw_cycles);
    }
    uint64_t total_ns = st.infer_ns;
    if (total_ns == 0u)
        total_ns = st.linear_ns + st.norm_act_ns + st.attn_ns + st.io_ns;
    print_device_time_share(pkg, total_ns, &st.perf);
    print_hw_counters(&st.perf);
}

static int run_llm_task(const Q1_ModelPkg* pkg, Q1_Driver drv, const Q1_DrvOps* drv_ops, const CliArgs* args) {
    const Q1_LlmOps* ops = (const Q1_LlmOps*)pkg->ops;

    Q1_LlmOptions opts;
    Q1_LlmOptionsInit(&opts);
    opts.max_seq_len   = args->ctx_len;
    opts.max_batch_len = args->batch_len;
    opts.compute_dtype = args->dtype;
    opts.enable_stats  = args->show_stats || args->check_only;

    Q1_LlmCtx model = NULL;
    Q1_Status st = ops->open(drv, drv_ops, args->model_path, &opts, &model);
    if (st != Q1_OK) {
        fprintf(stderr, "error: model open failed (%s): %s\n",
                Q1_StatusString(st), ops->last_error ? ops->last_error() : "");
        return 1;
    }

    if (args->check_only) {
        Q1_LlmConfig cfg;
        Q1_LlmStats lst;
        memset(&cfg, 0, sizeof cfg);
        memset(&lst, 0, sizeof lst);
        ops->get_config(model, &cfg);
        if (ops->get_stats)
            (void)ops->get_stats(model, &lst);
        printf("[PASS] GGUF model check succeeded (q1-infer %s)\n"
               "  Package      : %s (family=%s, task=%s, abi=v%u)\n"
               "  Model        : %s\n"
               "  Config       : L=%u C=%u FF=%u H=%u/%u HD=%u V=%u train_ctx=%u\n"
               "  Load Time    : %.2f ms\n",
               Q1_SW_VERSION,
               pkg->pkg_name ? pkg->pkg_name : "unknown",
               pkg->model_family ? pkg->model_family : "unknown",
               task_kind_name(pkg->task_kind),
               pkg->abi_version,
               args->model_path,
               cfg.n_layers, cfg.hidden_size, cfg.ffn_size,
               cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size, cfg.train_ctx_len,
               (double)lst.load_ns / 1e6);
        print_gguf_check_summary(args->model_path);
        ops->close(model);
        return 0;
    }

    int rc = 0;
    if (args->ids_path) {
        rc = run_from_ids_file(ops, model, args);
    } else {
        Q1_LlmGenParams gp;
        Q1_LlmGenParamsInit(&gp);
        gp.max_new_tokens    = args->steps;
        gp.use_chat_template = args->chat;
        gp.temperature       = args->temp;
        gp.top_p             = args->top_p;
        gp.top_k             = args->top_k;
        gp.repeat_penalty    = args->rep_penalty;
        gp.seed              = args->seed;

        const char* prompt = args->prompt ? args->prompt : "春天";
        if (ops->generate(model, prompt, &gp, on_token_stdout, NULL, NULL) != Q1_OK) {
            fprintf(stderr, "\nerror: %s\n", ops->last_error ? ops->last_error() : "generate failed");
            rc = 1;
        } else {
            putchar('\n');
        }
    }

    if (rc == 0 && args->show_stats)
        print_llm_stats(pkg, ops, model);

    ops->close(model);
    return rc;
}

static uint8_t* build_comparison_grid(const uint8_t* in_rgb, const uint8_t* out_rgb,
                                      const uint8_t* mask, const Q1_Img2ImgConfig* cfg) {
    if (!in_rgb || !out_rgb || !cfg ||
        cfg->in_width != cfg->out_width || cfg->in_height != cfg->out_height)
        return NULL;

    uint32_t W = cfg->out_width;
    uint32_t H = cfg->out_height;
    uint32_t P = cfg->mask_granularity;
    uint32_t gw = P > 0u ? (W / P) : 0u;

    uint8_t* grid = malloc((size_t)W * 3u * H * 3u);
    if (!grid)
        return NULL;

    for (uint32_t y = 0; y < H; y++) {
        for (uint32_t x = 0; x < W; x++) {
            const uint8_t* pi = in_rgb + ((size_t)y * W + x) * 3u;
            const uint8_t* po = out_rgb + ((size_t)y * W + x) * 3u;
            uint8_t* d0 = grid + ((size_t)y * (W * 3u) + x) * 3u;
            uint8_t* d1 = grid + ((size_t)y * (W * 3u) + W + x) * 3u;
            uint8_t* d2 = grid + ((size_t)y * (W * 3u) + 2u * W + x) * 3u;

            int is_masked = 0;
            if (mask && P > 0u && gw > 0u) {
                uint32_t idx = (y / P) * gw + (x / P);
                if (idx < cfg->mask_len)
                    is_masked = (mask[idx] != 0u);
            }
            for (uint32_t c = 0; c < 3u; c++) {
                d0[c] = pi[c];
                d1[c] = is_masked ? 128u : pi[c];
                d2[c] = po[c];
            }
        }
    }
    return grid;
}

static int run_img2img_task(const Q1_ModelPkg* pkg, Q1_Driver drv, const Q1_DrvOps* drv_ops, const CliArgs* args) {
    if (!args->check_only && !args->input_path) {
        fprintf(stderr, "error: --input FILE is required for Q1_TASK_IMG2IMG\n");
        return 1;
    }
    const Q1_Img2ImgOps* ops = (const Q1_Img2ImgOps*)pkg->ops;

    Q1_Img2ImgOptions opts;
    Q1_Img2ImgOptionsInit(&opts);
    opts.max_batch_len = args->batch_len;
    opts.compute_dtype = args->dtype;
    opts.enable_stats  = args->show_stats || args->check_only;

    Q1_Img2ImgCtx model = NULL;
    Q1_Status st = ops->open(drv, drv_ops, args->model_path, &opts, &model);
    if (st != Q1_OK) {
        fprintf(stderr, "error: model open failed (%s): %s\n",
                Q1_StatusString(st), ops->last_error ? ops->last_error() : "");
        return 1;
    }

    Q1_Img2ImgConfig cfg;
    ops->get_config(model, &cfg);

    if (args->check_only) {
        Q1_Img2ImgStats ist;
        memset(&ist, 0, sizeof ist);
        if (ops->get_stats)
            (void)ops->get_stats(model, &ist);
        printf("[PASS] GGUF model check succeeded (q1-infer %s)\n"
               "  Package      : %s (family=%s, task=%s, abi=v%u)\n"
               "  Model        : %s\n"
               "  Config       : %ux%ux%u -> %ux%ux%u (mask_gran=%u, mask_len=%u)\n"
               "  Load Time    : %.2f ms\n",
               Q1_SW_VERSION,
               pkg->pkg_name ? pkg->pkg_name : "unknown",
               pkg->model_family ? pkg->model_family : "unknown",
               task_kind_name(pkg->task_kind),
               pkg->abi_version,
               args->model_path,
               cfg.in_width, cfg.in_height, cfg.in_channels,
               cfg.out_width, cfg.out_height, cfg.out_channels,
               cfg.mask_granularity, cfg.mask_len,
               (double)ist.load_ns / 1e6);
        print_gguf_check_summary(args->model_path);
        ops->close(model);
        return 0;
    }

    uint8_t* in_rgb = NULL;
    uint32_t in_w = 0u, in_h = 0u;
    if (Q1_ImgLoadRGB8(args->input_path, cfg.in_width, cfg.in_height, &in_rgb, &in_w, &in_h) != 0) {
        fprintf(stderr, "error: failed loading image '%s'\n", args->input_path);
        ops->close(model);
        return 1;
    }

    uint8_t* out_rgb = malloc(Q1_ImageByteSize(cfg.out_width, cfg.out_height, cfg.out_channels, Q1_PIX_RGB8_HWC));
    uint8_t* used_mask = cfg.mask_len > 0u ? calloc(cfg.mask_len, 1u) : NULL;
    if (!out_rgb || (cfg.mask_len > 0u && !used_mask)) {
        fprintf(stderr, "error: OOM allocating output image\n");
        free(in_rgb);
        free(out_rgb);
        free(used_mask);
        ops->close(model);
        return 1;
    }

    Q1_ImageView in_view = { in_w, in_h, cfg.in_channels, Q1_PIX_RGB8_HWC, in_rgb };
    Q1_ImageBuf out_buf  = { cfg.out_width, cfg.out_height, cfg.out_channels, Q1_PIX_RGB8_HWC, out_rgb };

    Q1_Img2ImgRunParams rp;
    Q1_Img2ImgRunParamsInit(&rp);
    rp.mask_ratio        = args->mask_ratio;
    rp.seed              = args->seed;
    rp.composite_visible = args->composite_visible;

    int rc = 0;
    st = ops->run(model, &in_view, &rp, &out_buf, used_mask);
    if (st != Q1_OK) {
        fprintf(stderr, "error: img2img run failed (%s): %s\n",
                Q1_StatusString(st), ops->last_error ? ops->last_error() : "");
        rc = 1;
    } else {
        /* 计算掩码区域 MSE / PSNR（[-1, 1] 空间与 [0, 1] PSNR） */
        if (cfg.in_width == cfg.out_width && cfg.in_height == cfg.out_height && used_mask && cfg.mask_granularity > 0u) {
            uint32_t W = cfg.out_width, H = cfg.out_height, P = cfg.mask_granularity, gw = W / P;
            double mse_sum = 0.0;
            uint64_t cnt = 0u;
            for (uint32_t y = 0; y < H; y++) {
                for (uint32_t x = 0; x < W; x++) {
                    uint32_t idx = (y / P) * gw + (x / P);
                    if (idx < cfg.mask_len && used_mask[idx] != 0u) {
                        const uint8_t* pi = in_rgb + ((size_t)y * W + x) * 3u;
                        const uint8_t* po = out_rgb + ((size_t)y * W + x) * 3u;
                        for (uint32_t c = 0; c < 3u; c++) {
                            double d = ((double)po[c] - (double)pi[c]) * (2.0 / 255.0);
                            mse_sum += d * d;
                            cnt++;
                        }
                    }
                }
            }
            if (cnt > 0u) {
                double mse = mse_sum / (double)cnt;
                double psnr = 10.0 * log10(1.0 / (mse * 0.25 > 1e-10 ? mse * 0.25 : 1e-10));
                printf("Masked MSE ([-1,1]): %.6f | Masked PSNR: %.2f dB\n", mse, psnr);
            }
        }

        if (args->output_path) {
            if (Q1_ImgSaveRGB8(args->output_path, out_rgb, cfg.out_width, cfg.out_height) != 0) {
                fprintf(stderr, "error: failed saving output image '%s'\n", args->output_path);
                rc = 1;
            } else {
                printf("Saved output: %s\n", args->output_path);
            }
        }

        int same_dims = (cfg.in_width == cfg.out_width && cfg.in_height == cfg.out_height);
        int want_kitty_grid = args->kitty && same_dims && used_mask && cfg.mask_granularity > 0u;
        uint8_t* grid_rgb = NULL;
        if (rc == 0 && (args->grid_path || want_kitty_grid)) {
            grid_rgb = build_comparison_grid(in_rgb, out_rgb, used_mask, &cfg);
            if (!grid_rgb) {
                fprintf(stderr, "error: failed building comparison grid image\n");
                rc = 1;
            }
        }

        if (rc == 0 && args->grid_path) {
            if (Q1_ImgSaveRGB8(args->grid_path, grid_rgb, cfg.out_width * 3u, cfg.out_height) != 0) {
                fprintf(stderr, "error: failed saving grid image '%s'\n", args->grid_path);
                rc = 1;
            } else {
                printf("Saved grid  : %s\n", args->grid_path);
            }
        }
        if (rc == 0 && args->kitty) {
            const uint8_t* disp = grid_rgb ? grid_rgb : out_rgb;
            uint32_t disp_w = grid_rgb ? (cfg.out_width * 3u) : cfg.out_width;
            if (Q1_ImgPrintKittyRGB8(stdout, disp, disp_w, cfg.out_height, args->kitty_cols, 0u) != 0) {
                fprintf(stderr, "error: failed writing Kitty image to stdout\n");
                rc = 1;
            }
        }
        free(grid_rgb);
        if (rc == 0 && args->show_stats)
            print_img2img_stats(pkg, ops, model);
    }

    free(in_rgb);
    free(out_rgb);
    free(used_mask);
    ops->close(model);
    return rc;
}

#ifdef Q1_INFER_STATIC_SOFT
static void list_static_packages(void) {
    size_t n = sizeof(g_static_soft_pkgs) / sizeof(g_static_soft_pkgs[0]);
    printf("q1-infer-soft (%s, ABI v%u) built-in pure-CPU packages:\n",
           Q1_SW_VERSION, Q1_MODEL_ABI_VERSION);
    for (size_t i = 0; i < n; i++) {
        const Q1_ModelPkg* p = g_static_soft_pkgs[i]();
        if (!p)
            continue;
        printf("  %-16s family=%-10s task=%s\n",
               p->pkg_name ? p->pkg_name : "unknown",
               p->model_family ? p->model_family : "unknown",
               task_kind_name(p->task_kind));
    }
}

static const Q1_ModelPkg* resolve_static_package(const char* selector, const char* model_path) {
    size_t n = sizeof(g_static_soft_pkgs) / sizeof(g_static_soft_pkgs[0]);
    const char* key = selector;
    Q1_Gguf* gguf = NULL;

    if (!key) {
        Q1_Status st = Q1_GgufOpen(model_path, &gguf);
        if (st != Q1_OK) {
            fprintf(stderr, "error: failed to open GGUF '%s' (%s)\n",
                    model_path, Q1_StatusString(st));
            return NULL;
        }
        const char* arch = NULL;
        if (Q1_GgufGetStr(gguf, "general.architecture", &arch) != Q1_OK || !arch || !*arch) {
            fprintf(stderr, "error: GGUF '%s' is missing string key 'general.architecture'\n",
                    model_path);
            Q1_GgufClose(gguf);
            return NULL;
        }
        key = arch;
    }

    const Q1_ModelPkg* found = NULL;
    for (size_t i = 0; i < n; i++) {
        const Q1_ModelPkg* p = g_static_soft_pkgs[i]();
        if (!p)
            continue;
        if ((p->pkg_name && strcmp(p->pkg_name, key) == 0) ||
            (p->model_family && strcmp(p->model_family, key) == 0)) {
            found = p;
            break;
        }
    }

    if (!found) {
        fprintf(stderr, "error: unsupported model package/architecture '%s' (use --list to see built-in models)\n",
                key);
    }
    Q1_GgufClose(gguf);
    return found;
}
#endif

int main(int argc, char** argv) {
    CliArgs args;
    if (!parse_args(argc, argv, &args)) {
        print_usage(argv[0]);
        return 1;
    }

#ifdef Q1_INFER_STATIC_SOFT
    if (args.list_pkgs) {
        list_static_packages();
        return 0;
    }

    const Q1_ModelPkg* pkg = resolve_static_package(args.pkg_path, args.model_path);
    if (!pkg || pkg->abi_version != Q1_MODEL_ABI_VERSION || !pkg->ops ||
        pkg->required_hw_id != Q1_HW_ID_SOFT ||
        (pkg->task_kind != Q1_TASK_LLM && pkg->task_kind != Q1_TASK_IMG2IMG)) {
        if (pkg)
            fprintf(stderr, "error: incompatible built-in package '%s'\n",
                    pkg->pkg_name ? pkg->pkg_name : "unknown");
        return 1;
    }

    if (pkg->task_kind == Q1_TASK_LLM)
        return run_llm_task(pkg, NULL, NULL, &args);
    return run_img2img_task(pkg, NULL, NULL, &args);
#else
    /* 1. 加载推理包 .so 并校验 ABI 与任务类型 */
    void* dl = dlopen(args.pkg_path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "error: dlopen('%s'): %s\n", args.pkg_path, dlerror());
        return 1;
    }

    dlerror();
    void* sym = dlsym(dl, Q1_MODEL_PKG_SYMBOL);
    const char* dlerr = dlerror();
    if (dlerr || !sym) {
        fprintf(stderr, "error: dlsym('%s') in '%s': %s\n",
                Q1_MODEL_PKG_SYMBOL, args.pkg_path, dlerr ? dlerr : "not found");
        dlclose(dl);
        return 1;
    }

    Q1_ModelPkgGetFn get_pkg = NULL;
    memcpy(&get_pkg, &sym, sizeof get_pkg);
    const Q1_ModelPkg* pkg = get_pkg();
    if (!pkg || pkg->abi_version != Q1_MODEL_ABI_VERSION || !pkg->ops ||
        (pkg->task_kind != Q1_TASK_LLM && pkg->task_kind != Q1_TASK_IMG2IMG)) {
        fprintf(stderr, "error: incompatible model package '%s'\n", args.pkg_path);
        dlclose(dl);
        return 1;
    }

    /* 2. 依据推理包 required_hw_id 决定是否打开底层硬件驱动，并校验硬件版本匹配 */
    Q1_Driver drv = NULL;
    const Q1_DrvOps* drv_ops = NULL;
    uint32_t hw_id = Q1_HW_ID_SOFT;

    if (strcmp(args.backend, "auto") != 0 &&
        strcmp(args.backend, "soft") != 0 &&
        strcmp(args.backend, "remote") != 0 &&
        strcmp(args.backend, "hw") != 0) {
        fprintf(stderr, "error: unsupported backend '%s' (use auto or remote)\n", args.backend);
        dlclose(dl);
        return 1;
    }

    if (pkg->required_hw_id != Q1_HW_ID_SOFT) {
        if (strcmp(args.backend, "soft") == 0) {
            fprintf(stderr, "error: package '%s' requires hw_id=0x%08x, cannot run with --backend soft\n",
                    pkg->pkg_name ? pkg->pkg_name : args.pkg_path, pkg->required_hw_id);
            dlclose(dl);
            return 1;
        }
        Q1_Status st = Q1_DrvOpen(0, &drv);
        if (st != Q1_OK) {
            fprintf(stderr, "error: Q1_DrvOpen: %s\n", Q1_StatusString(st));
            dlclose(dl);
            return 1;
        }
        drv_ops = Q1_DrvGetOps();
        Q1_DrvInfo info;
        if (drv_ops->get_info(drv, &info) != Q1_OK) {
            fprintf(stderr, "error: Q1_DrvGetInfo failed\n");
            Q1_DrvClose(drv);
            dlclose(dl);
            return 1;
        }
        hw_id = info.hw_id;
        if (pkg->required_hw_id != hw_id) {
            fprintf(stderr, "error: package '%s' requires hw_id=0x%08x, but current device has 0x%08x\n",
                    pkg->pkg_name ? pkg->pkg_name : args.pkg_path, pkg->required_hw_id, hw_id);
            Q1_DrvClose(drv);
            dlclose(dl);
            return 1;
        }
    }

    /* 3. 按任务类型路由执行 */
    int rc = 0;
    if (pkg->task_kind == Q1_TASK_LLM)
        rc = run_llm_task(pkg, drv, drv_ops, &args);
    else
        rc = run_img2img_task(pkg, drv, drv_ops, &args);

    if (drv && Q1_DrvClose(drv) != Q1_OK)
        fprintf(stderr, "warning: Q1_DrvClose reported busy resources\n");
    dlclose(dl);
    return rc;
#endif
}
