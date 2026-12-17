#ifndef Q1_IMG2IMG_H
#define Q1_IMG2IMG_H

/*
 * img2img.h —— 面向图像到图像（重建 / 掩码修复 / 去噪 / 超分等）推理包的统一任务接口（对应 Q1_TASK_IMG2IMG）。
 *
 * 适用于 MAE、图像补全、去噪、超分等所有 Image (+ optional Mask) -> Image 推理包：
 * - 纯软件平台包（required_hw_id == Q1_HW_ID_SOFT）允许 drv == NULL；
 *   硬件平台包由宿主注入打开后的 (Q1_Driver, const Q1_DrvOps*)，推理包不绑定具体传输层；
 * - 仅暴露通用图像几何与掩码能力，不暴露具体模型内部结构（如 encoder/decoder 层数）；
 * - 同时提供高层推理 run() 与底层浮点对拍 forward_f32()，
 *   既方便 CLI 一键运行演示，也方便逐元素比对 PyTorch / soft / hw 数值精度。
 */

#include "image.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q1_img2img_ctx* Q1_Img2ImgCtx;

typedef struct {
    uint32_t in_width;
    uint32_t in_height;
    uint32_t in_channels;
    uint32_t out_width;
    uint32_t out_height;
    uint32_t out_channels;
    uint32_t mask_granularity; /* 掩码粒度：MAE 为 patch_size（如 16），像素级为 1，无掩码为 0 */
    uint32_t mask_len;         /* 期望掩码元素数（如 grid_h * grid_w）；无掩码时为 0 */
    int supports_mask;         /* 非 0 表示支持掩码输入/随机遮罩（如 MAE / Inpainting） */
    Q1_DType compute_dtype;
} Q1_Img2ImgConfig;

typedef struct {
    uint32_t max_batch_len; /* GEMM 最大 M 批大小，0 表示按平台默认自动选择 */
    Q1_DType compute_dtype;
    int enable_stats;
} Q1_Img2ImgOptions;

static inline void Q1_Img2ImgOptionsInit(Q1_Img2ImgOptions* opts) {
    if (!opts)
        return;
    opts->max_batch_len = 0u;
    opts->compute_dtype = Q1_DTYPE_BF16;
    opts->enable_stats = 1;
}

typedef struct {
    /*
     * 掩码指定方式（仅当模型 supports_mask != 0 时生效）：
     * - mask != NULL：使用调用方显式提供的 0/1 掩码（1 表示遮挡/待重建，0 表示可见），
     *   mask_len 须等于 config.mask_len；
     * - mask == NULL 且 mask_ratio > 0：由推理包按 seed 自动生成随机掩码；
     * - mask == NULL 且 mask_ratio <= 0：全可见（无遮挡）。
     */
    const uint8_t* mask;
    uint32_t mask_len;
    float mask_ratio;
    uint64_t seed;
    int composite_visible; /* 1=可见区域保留输入原图、遮挡区填预测；0=输出纯模型预测全图 */
} Q1_Img2ImgRunParams;

static inline void Q1_Img2ImgRunParamsInit(Q1_Img2ImgRunParams* params) {
    if (!params)
        return;
    params->mask = NULL;
    params->mask_len = 0u;
    params->mask_ratio = 0.5f;
    params->seed = 42ull;
    params->composite_visible = 1;
}

/* 平台中性的图像推理阶段耗时与执行统计。 */
typedef struct {
    uint64_t load_ns;
    uint64_t infer_count;
    uint64_t infer_ns;

    uint64_t linear_ns;   /* 线性投影 / MatMul（含融合后处理）耗时 */
    uint64_t norm_act_ns; /* LayerNorm / 激活耗时 */
    uint64_t attn_ns;     /* 多头注意力耗时 */
    uint64_t io_ns;       /* Patchify / Unpatchify / 位置编码耗时 */

    Q1_Perf  perf;
} Q1_Img2ImgStats;

typedef struct {
    /* 打开模型；纯软件平台包忽略 drv/drv_ops，硬件平台包须传入有效句柄与虚表。 */
    Q1_Status (*open)(Q1_Driver drv, const Q1_DrvOps* drv_ops, const char* model_path, const Q1_Img2ImgOptions* opts,
                      Q1_Img2ImgCtx* out_ctx);
    void (*close)(Q1_Img2ImgCtx ctx);

    void (*get_config)(const Q1_Img2ImgCtx ctx, Q1_Img2ImgConfig* out_cfg);

    /*
     * 高层图像推理：
     * - input / output 均由调用方分配缓冲，支持 Q1_PIX_RGB8_HWC 或 Q1_PIX_RGB_F32_CHW；
     * - params 可为 NULL（等价于 Q1_Img2ImgRunParamsInit 默认值）；
     * - out_used_mask 可为 NULL；非 NULL 时须至少容纳 config.mask_len 字节，用于回传本次实际使用的掩码。
     */
    Q1_Status (*run)(Q1_Img2ImgCtx ctx, const Q1_ImageView* input, const Q1_Img2ImgRunParams* params,
                     Q1_ImageBuf* output, uint8_t* out_used_mask);

    /*
     * 底层浮点数值对拍接口：
     * - in_chw：float[in_channels * in_height * in_width]，范围 [-1.0f, 1.0f]；
     * - mask / mask_len：显式 0/1 掩码（1 表示遮挡/待重建，0 表示可见）；
     *   传 NULL / 0 时表示无掩码或全可见（全 0 掩码）；
     * - out_chw：float[out_channels * out_height * out_width]，写出原始模型预测值（不做可见区拼接与截断）。
     */
    Q1_Status (*forward_f32)(Q1_Img2ImgCtx ctx, const float* in_chw, const uint8_t* mask, uint32_t mask_len,
                             float* out_chw);

    /* 性能剖析与错误信息。 */
    Q1_Status (*get_stats)(const Q1_Img2ImgCtx ctx, Q1_Img2ImgStats* out_stats);
    void (*reset_stats)(Q1_Img2ImgCtx ctx);
    const char* (*last_error)(void);
} Q1_Img2ImgOps;

#ifdef __cplusplus
}
#endif

#endif /* Q1_IMG2IMG_H */
