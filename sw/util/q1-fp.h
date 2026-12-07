#ifndef Q1_FP_H
#define Q1_FP_H

/*
 * q1-fp.h —— 跨层共享的 FP16 / BF16 与 FP32 精确位转换工具。
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

float    q1_fp16_to_f32(uint16_t h);
uint16_t q1_f32_to_fp16(float f);
float    q1_bf16_to_f32(uint16_t b);
uint16_t q1_f32_to_bf16(float f);

#ifdef __cplusplus
}
#endif

#endif /* Q1_FP_H */
