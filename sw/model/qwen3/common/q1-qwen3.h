#ifndef Q1_QWEN3_H
#define Q1_QWEN3_H

/*
 * q1-qwen3.h —— Qwen3 (Q1_0 GGUF) 专属极简推理接口。
 *
 * 设计目标：
 * 1. 抛弃沉重的通用“多任务引擎框架/注册表”，针对 Qwen3 直白实现最优数据流：
 *    - 静态权重从 GGUF 流式读入后一次性送入 Q1_WeightCreate 完成重排常驻，加载完即关闭文件；
 *    - Token Embedding 直接按行查表反量化（无需在主机堆上常驻数百 MB 解包副本）；
 *    - 全部层间激活驻留在单一零拷贝 Q1_Buffer 工作区（CPU 算子原地读写，NPU 原地 DMA）；
 *    - Decode 阶段预编译每层的 QKV 与 SwiGLU-FFN 命令流（Q1_Cmd），推理热路径零指令拼装开销；
 *    - Prefill 阶段自动按硬件 tile_m 切块走真正的 GEMM（M > 1），仅对末位 token 计算 lm_head。
 * 2. 对上层极度友好：合并只读权重与会话状态为单一 Q1_Qwen3 句柄，5 行代码即可跑通完整生成，
 *    同时完整保留底层 Token/Logits 步进接口与软硬件细分性能剖析（Q1_Qwen3Stats）。
 */

#include "../../../accel/q1-accel.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q1_qwen3 Q1_Qwen3;

/* 模型超参数只读快照（方便调试打印与测试脚本核对）。 */
typedef struct {
    uint32_t n_layers;        /* Transformer 层数 L */
    uint32_t hidden_size;     /* 隐藏层维度 C */
    uint32_t ffn_size;        /* SwiGLU 中间层维度 FF */
    uint32_t n_heads;         /* Query 头数 H */
    uint32_t n_kv_heads;      /* Key/Value 头数 Hk (GQA) */
    uint32_t head_dim;        /* 单头维度 HD */
    uint32_t vocab_size;      /* 词表大小 V */
    uint32_t train_ctx_len;   /* 模型训练最大上下文长度 */
    uint32_t max_seq_len;     /* 当前实例分配的 KV Cache 容量 */
    uint32_t max_batch_len;   /* 单次 Prefill 分批矩阵乘最大行数 */
    Q1_DType compute_dtype;   /* 当前激活/输出使用的数据类型（如 F32，后续可切 BF16/F16） */
} Q1_Qwen3Config;

/* 加载与工作区配置（所有字段传 0 均自动采用合理默认值）。 */
typedef struct {
    uint32_t max_seq_len;     /* KV Cache 最大长度；0 表示默认 min(1024, train_ctx_len) */
    uint32_t max_batch_len;   /* Prefill 单批最大行数；0 表示自动取硬件 tile_m（如 128） */
    Q1_DType compute_dtype;   /* 0 需显式初始化或用 Init 函数，默认 Q1_DTYPE_F32 */
    int enable_stats;         /* 是否统计各阶段耗时与硬件周期（默认 1） */
} Q1_Qwen3Options;

static inline void Q1_Qwen3OptionsInit(Q1_Qwen3Options* opts) {
    if (!opts)
        return;
    opts->max_seq_len   = 1024u;
    opts->max_batch_len = 0u; /* 自动对齐硬件 tile_m */
    opts->compute_dtype = Q1_DTYPE_BF16;
    opts->enable_stats  = 1;
}

/*
 * 软硬件协同性能剖析数据：
 * 直接量化 NPU 与各 CPU 算子的真实耗时占比，指导下一轮 RTL 硬件升级优先级。
 */
typedef struct {
    uint64_t load_ns;          /* 模型加载、权重上传与 Q1_Cmd 预编译总耗时 (ns) */
    uint64_t prefill_tokens;   /* 累计 Prefill token 数 */
    uint64_t decode_tokens;    /* 累计 Decode 单步 token 数 */
    uint64_t prefill_ns;       /* Prefill 总耗时 (ns) */
    uint64_t decode_ns;        /* Decode 总耗时 (ns) */

    uint64_t npu_matmul_ns;    /* NPU 矩阵乘与后处理调用耗时 (ns) */
    uint64_t cpu_norm_rope_ns; /* CPU 侧 RMSNorm + QK-Norm + RoPE 耗时 (ns) */
    uint64_t cpu_attn_ns;      /* CPU 侧 KV-Cache + GQA Attention + Softmax 耗时 (ns) */
    uint64_t cpu_embed_ns;     /* CPU 侧词表查表耗时 (ns) */

    Q1_Perf accel;             /* 底层加速器累计统计（含 hw_cycles / hw_insns / logical_macs） */
} Q1_Qwen3Stats;

/* 文本生成采样与模板参数。 */
typedef struct {
    uint32_t max_new_tokens;   /* 最大生成 token 数（默认 64） */
    int use_chat_template;     /* 非 0 时自动包裹 Qwen3 <|im_start|> 单轮对话与免思考模板 */
    float temperature;         /* <= 0.0f 表示确定性贪心解码 (argmax) */
    float top_p;               /* (0.0f, 1.0f]，核采样阈值（temperature > 0 时生效，默认 0.9f） */
    uint32_t top_k;            /* Top-K 截断数量；0 表示不启用（temperature > 0 时生效，默认 40） */
    float repeat_penalty;      /* 重复惩罚系数；<= 1.0f 表示不启用（默认 1.1f） */
    uint32_t repeat_last_n;    /* 重复惩罚回看窗口长度（默认 64） */
    uint64_t seed;             /* 随机种子（temperature > 0 时生效） */
} Q1_Qwen3GenParams;

static inline void Q1_Qwen3GenParamsInit(Q1_Qwen3GenParams* params) {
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

/* 流式生成回调：每产出一个新 token 触发一次；返回非 0 可提前中止生成。 */
typedef int (*Q1_Qwen3TokenCallback)(int32_t token_id,
                                     const char* piece_bytes,
                                     size_t piece_len,
                                     void* user_data);

/* ---------------- 生命周期与状态控制 ---------------- */

/* 加载 GGUF 模型、上传权重至 device、分配零拷贝工作区并预编译 Decode 命令流。opts 可传 NULL。 */
Q1_Status Q1_Qwen3Open(Q1_Device device,
                       const char* gguf_path,
                       const Q1_Qwen3Options* opts,
                       Q1_Qwen3** out_model);

void Q1_Qwen3Close(Q1_Qwen3* model);

void Q1_Qwen3GetConfig(const Q1_Qwen3* model, Q1_Qwen3Config* out_cfg);

/* 当前 KV Cache 已占用的位置（即下一个待输入 token 的位置索引）。 */
uint32_t Q1_Qwen3Pos(const Q1_Qwen3* model);

/* 清空 KV Cache（等价于 Truncate(model, 0)），O(1) 零分配复用同一实例跑下一条样本。 */
void Q1_Qwen3Reset(Q1_Qwen3* model);

/* 回退 KV Cache 到指定位置 pos（0 <= pos <= 当前 Pos），用于多轮对话回滚或前缀复用。 */
Q1_Status Q1_Qwen3Truncate(Q1_Qwen3* model, uint32_t pos);

/* ---------------- 底层步进推理接口（面向精度对齐、PPL 评测与自定义控制） ---------------- */

/*
 * 将 n_tokens 个 token 追加进当前上下文并推进模型：
 * - 当 n_tokens > 1 时，内部自动按 max_batch_len 分批调用 NPU 的 GEMM 高吞吐路径完成 Prefill；
 * - 当 n_tokens == 1 时，直接重放预编译的 Decode Q1_Cmd 命令流；
 * - out_logits 允许为 NULL（仅更新 KV Cache，不执行最后的 final_norm 与 lm_head）；
 *   非 NULL 时写入**最后一个 token** 对应的词表输出分布 float[vocab_size]。
 */
Q1_Status Q1_Qwen3Forward(Q1_Qwen3* model,
                          const int32_t* tokens,
                          uint32_t n_tokens,
                          float* out_logits);

/* ---------------- 分词与高层一键流式生成（面向极简上层应用） ---------------- */

Q1_Status Q1_Qwen3Tokenize(const Q1_Qwen3* model, const char* text, int parse_special,
                           int32_t* out_ids, uint32_t capacity, uint32_t* out_count);

Q1_Status Q1_Qwen3TokenBytes(const Q1_Qwen3* model, int32_t token_id,
                             const char** out_bytes, size_t* out_len);

int Q1_Qwen3IsEog(const Q1_Qwen3* model, int32_t token_id);

/*
 * 在当前上下文位置基础上编码 prompt 并流式自回归生成（不自动清空已有 KV Cache，支持多轮续写）。
 * params 可传 NULL（使用默认贪心解码）；on_token 可传 NULL。
 * out_generated 可传 NULL，非 NULL 时写入本次实际生成的 token 数。
 */
Q1_Status Q1_Qwen3Generate(Q1_Qwen3* model,
                           const char* prompt,
                           const Q1_Qwen3GenParams* params,
                           Q1_Qwen3TokenCallback on_token,
                           void* user_data,
                           uint32_t* out_generated);

/* ---------------- 性能剖析与错误诊断 ---------------- */

Q1_Status Q1_Qwen3GetStats(const Q1_Qwen3* model, Q1_Qwen3Stats* out_stats);
void Q1_Qwen3ResetStats(Q1_Qwen3* model);

/* 返回当前线程最近一次 Q1_Qwen3* 失败调用的详细可读原因（永不为 NULL）。 */
const char* Q1_Qwen3LastError(void);

#ifdef __cplusplus
}
#endif

#endif /* Q1_QWEN3_H */
