/*
 * q1-infer.c —— Q1-NPU 新版 Qwen3 极简命令行推理与软硬件剖析工具。
 *
 * 用法：
 *   ./q1-infer [llm] MODEL.gguf [--prompt TEXT | --ids FILE]
 *              [--steps N] [--ctx N] [--batch N] [--chat]
 *              [--dtype f32|bf16|f16] [--temp F] [--stats]
 */

#define _POSIX_C_SOURCE 200809L

#include "qwen3/q1-qwen3.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char* model_path;
    const char* prompt;
    const char* ids_path;
    uint32_t steps;
    uint32_t ctx_len;
    uint32_t batch_len;
    Q1_DType dtype;
    float temp;
    int chat;
    int show_stats;
} CliArgs;

static void print_usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s [llm] MODEL.gguf [options]\n"
            "Options:\n"
            "  --prompt TEXT       Input prompt text (default: \"春天\")\n"
            "  --ids FILE          Read whitespace-separated token IDs from file\n"
            "  --steps N           Max new tokens to generate (default: 40)\n"
            "  --ctx N             KV cache capacity (default: 1024)\n"
            "  --batch N           Max prefill GEMM batch size (default: auto tile_m)\n"
            "  --chat              Wrap prompt with Qwen3 chat template\n"
            "  --dtype f32|bf16|f16 Activation/output dtype (default: f32)\n"
            "  --temp FLOAT        Sampling temperature, 0 for greedy (default: 0)\n"
            "  --stats             Print NPU/CPU breakdown & hardware cycle stats\n",
            prog);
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
    a->steps   = 40u;
    a->ctx_len = 1024u;
    a->dtype   = Q1_DTYPE_BF16;
    a->temp    = 0.0f;

    int i = 1;
    if (i < argc && strcmp(argv[i], "llm") == 0)
        i++;

    for (; i < argc; i++) {
        const char* arg = argv[i];
        if (strcmp(arg, "--chat") == 0) {
            a->chat = 1;
        } else if (strcmp(arg, "--stats") == 0) {
            a->show_stats = 1;
        } else if (strcmp(arg, "--prompt") == 0 && i + 1 < argc) {
            a->prompt = argv[++i];
        } else if (strcmp(arg, "--ids") == 0 && i + 1 < argc) {
            a->ids_path = argv[++i];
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
        } else if (arg[0] != '-' && !a->model_path) {
            a->model_path = arg;
        } else {
            return 0;
        }
    }
    return a->model_path != NULL && !(a->prompt && a->ids_path);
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

static int run_from_ids_file(Q1_Qwen3* model, const CliArgs* a) {
    Q1_Qwen3Config cfg;
    Q1_Qwen3GetConfig(model, &cfg);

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

    if (Q1_Qwen3Forward(model, ids, count, a->steps > 0 ? logits : NULL) != Q1_OK) {
        fprintf(stderr, "error: %s\n", Q1_Qwen3LastError());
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
        if (Q1_Qwen3IsEog(model, next))
            break;

        const char* piece = NULL;
        size_t plen = 0;
        if (Q1_Qwen3TokenBytes(model, next, &piece, &plen) == Q1_OK && plen > 0) {
            fwrite(piece, 1, plen, stdout);
            fflush(stdout);
        }
        if (step + 1u == a->steps || Q1_Qwen3Pos(model) >= cfg.max_seq_len)
            break;
        if (Q1_Qwen3Forward(model, &next, 1u, logits) != Q1_OK) {
            fprintf(stderr, "\nerror: %s\n", Q1_Qwen3LastError());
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

static void print_stats(const Q1_Qwen3* model) {
    Q1_Qwen3Config cfg;
    Q1_Qwen3Stats st;
    Q1_Qwen3GetConfig(model, &cfg);
    Q1_Qwen3GetStats(model, &st);

    double load_ms    = (double)st.load_ns / 1e6;
    double prefill_ms = (double)st.prefill_ns / 1e6;
    double decode_ms  = (double)st.decode_ns / 1e6;
    double compute_ns = (double)(st.npu_matmul_ns + st.cpu_norm_rope_ns +
                                 st.cpu_attn_ns + st.cpu_embed_ns);
    if (compute_ns <= 0.0)
        compute_ns = 1.0;

    fprintf(stderr,
            "\n--- Q1-Qwen3 Performance Summary ---\n"
            "Model       : L=%u C=%u FF=%u H=%u/%u HD=%u V=%u\n"
            "Load        : %.2f ms\n"
            "Prefill     : %" PRIu64 " tokens in %.2f ms (%.2f tok/s)\n"
            "Decode      : %" PRIu64 " tokens in %.2f ms (%.2f tok/s)\n"
            "Stage Breakdown:\n"
            "  NPU MatMul (+Epi) : %8.2f ms (%5.1f%%)\n"
            "  CPU Norm + RoPE   : %8.2f ms (%5.1f%%)\n"
            "  CPU GQA Attention : %8.2f ms (%5.1f%%)\n"
            "  CPU Embedding     : %8.2f ms (%5.1f%%)\n"
            "Accelerator Counters:\n"
            "  Submits / Ops     : %" PRIu64 " / %" PRIu64 " (SW Epilogues: %" PRIu64 ")\n"
            "  Logical MACs      : %" PRIu64 "\n"
            "  HW Insns / Cycles : %" PRIu64 " / %" PRIu64 "\n",
            cfg.n_layers, cfg.hidden_size, cfg.ffn_size,
            cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size,
            load_ms,
            st.prefill_tokens, prefill_ms,
            st.prefill_ns ? ((double)st.prefill_tokens * 1e9 / (double)st.prefill_ns) : 0.0,
            st.decode_tokens, decode_ms,
            st.decode_ns ? ((double)st.decode_tokens * 1e9 / (double)st.decode_ns) : 0.0,
            (double)st.npu_matmul_ns / 1e6,    100.0 * (double)st.npu_matmul_ns / compute_ns,
            (double)st.cpu_norm_rope_ns / 1e6, 100.0 * (double)st.cpu_norm_rope_ns / compute_ns,
            (double)st.cpu_attn_ns / 1e6,      100.0 * (double)st.cpu_attn_ns / compute_ns,
            (double)st.cpu_embed_ns / 1e6,     100.0 * (double)st.cpu_embed_ns / compute_ns,
            st.accel.submit_calls, st.accel.matmul_ops, st.accel.epilogue_sw_ops,
            st.accel.logical_macs,
            st.accel.hw_insns, st.accel.hw_cycles);
}

int main(int argc, char** argv) {
    CliArgs args;
    if (!parse_args(argc, argv, &args)) {
        print_usage(argv[0]);
        return 1;
    }

    Q1_Device dev = NULL;
    Q1_Status st = Q1_DeviceOpen(0, &dev);
    if (st != Q1_OK) {
        fprintf(stderr, "error: Q1_DeviceOpen: %s\n", Q1_StatusString(st));
        return 1;
    }

    Q1_Qwen3Options opts;
    Q1_Qwen3OptionsInit(&opts);
    opts.max_seq_len   = args.ctx_len;
    opts.max_batch_len = args.batch_len;
    opts.compute_dtype = args.dtype;
    opts.enable_stats  = args.show_stats;

    Q1_Qwen3* model = NULL;
    if (Q1_Qwen3Open(dev, args.model_path, &opts, &model) != Q1_OK) {
        fprintf(stderr, "error: Q1_Qwen3Open: %s\n", Q1_Qwen3LastError());
        Q1_DeviceClose(dev);
        return 1;
    }

    int rc = 0;
    if (args.ids_path) {
        rc = run_from_ids_file(model, &args);
    } else {
        Q1_Qwen3GenParams gp;
        Q1_Qwen3GenParamsInit(&gp);
        gp.max_new_tokens    = args.steps;
        gp.use_chat_template = args.chat;
        gp.temperature       = args.temp;

        const char* prompt = args.prompt ? args.prompt : "春天";
        if (Q1_Qwen3Generate(model, prompt, &gp, on_token_stdout, NULL, NULL) != Q1_OK) {
            fprintf(stderr, "\nerror: %s\n", Q1_Qwen3LastError());
            rc = 1;
        } else {
            putchar('\n');
        }
    }

    if (rc == 0 && args.show_stats)
        print_stats(model);

    Q1_Qwen3Close(model);
    if (Q1_DeviceClose(dev) != Q1_OK)
        fprintf(stderr, "warning: Q1_DeviceClose reported busy resources\n");
    return rc;
}
