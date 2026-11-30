#ifndef Q1_ACCEL_INTERNAL_H
#define Q1_ACCEL_INTERNAL_H

#include "q1-accel.h"

/* 内部共享工具（仅 sw/accel/ 内部实现文件使用，不对外暴露）。 */

float q1_fp16_to_f32(uint16_t h);
uint16_t q1_f32_to_fp16(float f);
float q1_bf16_to_f32(uint16_t b);
uint16_t q1_f32_to_bf16(float f);

static inline uint32_t q1_weight_group_size(Q1_WeightFormat fmt) {
    switch (fmt) {
    case Q1_WEIGHT_Q1_0_G128: return 128u;
    case Q1_WEIGHT_Q1_0_G64:  return 64u;
    default:                  return 0u;
    }
}

static inline size_t q1_weight_block_bytes(Q1_WeightFormat fmt) {
    switch (fmt) {
    case Q1_WEIGHT_Q1_0_G128: return 18u;
    case Q1_WEIGHT_Q1_0_G64:  return 10u;
    default:                  return 0u;
    }
}

static inline int q1_has_epilogue(const Q1_Epilogue* ep) {
    if (!ep)
        return 0;
    return ep->scale.buffer != NULL ||
           ep->bias.buffer  != NULL ||
           ep->act          != Q1_ACT_NONE ||
           ep->fuse         != Q1_FUSE_NONE;
}

/*
 * 校验 MatMul 输入、输出及可选 Epilogue 的形状、对齐、边界与区间重叠规则。
 * 返回成功后，*out_in_stride 与 *out_out_stride 写入解析后的有效行步长（字节）。
 */
Q1_Status q1_validate_matmul(uint32_t align_bytes,
                             uint32_t in_dtypes_mask,
                             uint32_t out_dtypes_mask,
                             uint32_t rows,
                             uint32_t cols_k,
                             uint32_t cols_n,
                             const Q1_View* input,
                             const Q1_View* output,
                             const Q1_Epilogue* epilogue,
                             size_t* out_in_stride,
                             size_t* out_out_stride);

/*
 * 在主机映射指针上执行 Epilogue 后处理（支持 F32 / F16 / BF16 输出视图）。
 * 调用方保证相关缓冲区已完成必要的同步。
 */
void q1_exec_epilogue_sw(uint32_t rows,
                         uint32_t cols_n,
                         const Q1_View* output,
                         size_t out_stride,
                         const Q1_Epilogue* epilogue);

#endif /* Q1_ACCEL_INTERNAL_H */
