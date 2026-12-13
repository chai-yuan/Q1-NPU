#ifndef Q1_IMAGE_H
#define Q1_IMAGE_H

/*
 * image.h —— 视觉类推理任务共享的极薄图像视图定义。
 *
 * 设计原则：
 * 1. 不持有内存所有权、不引入任何编解码依赖，仅描述像素布局与缓冲区视图；
 * 2. 区分只读输入视图（Q1_ImageView）与可写输出缓冲（Q1_ImageBuf），保持 const 语义清晰；
 * 3. 供 model/img2img.h 及未来图像分类、视觉编码等任务头文件共同复用。
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    Q1_PIX_UNKNOWN = 0,
    Q1_PIX_RGB8_HWC = 1,   /* uint8_t[H * W * 3]，交错 RGB，取值 [0, 255] */
    Q1_PIX_RGB_F32_CHW = 2 /* float[3 * H * W]，平面 CHW，归一化至 [-1.0f, 1.0f] */
} Q1_PixelFormat;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    Q1_PixelFormat format;
    const void* data;
} Q1_ImageView;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    Q1_PixelFormat format;
    void* data;
} Q1_ImageBuf;

static inline size_t Q1_PixelElemSize(Q1_PixelFormat format) {
    switch (format) {
    case Q1_PIX_RGB8_HWC:
        return sizeof(uint8_t);
    case Q1_PIX_RGB_F32_CHW:
        return sizeof(float);
    default:
        return 0u;
    }
}

static inline size_t Q1_ImageByteSize(uint32_t width, uint32_t height, uint32_t channels, Q1_PixelFormat format) {
    size_t elem = Q1_PixelElemSize(format);
    if (elem == 0u)
        return 0u;
    return (size_t)width * (size_t)height * (size_t)channels * elem;
}

#ifdef __cplusplus
}
#endif

#endif /* Q1_IMAGE_H */
