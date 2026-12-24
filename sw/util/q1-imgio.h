#ifndef Q1_IMGIO_H
#define Q1_IMGIO_H

/*
 * q1-imgio.h —— 基于单头文件 stb_image / stb_image_write 的零外部依赖 RGB8 图像读写工具。
 */

#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * 从文件加载 RGB8 (HWC) 图像（支持 PNG / JPG / BMP / PPM 等）。
 * 若 target_w > 0 且 target_h > 0 且原图尺寸不匹配，自动执行居中裁剪并双线性缩放到目标尺寸。
 * 返回 0 表示成功，调用方负责 free(*out_rgb)。
 */
int Q1_ImgLoadRGB8(const char* path, uint32_t target_w, uint32_t target_h,
                   uint8_t** out_rgb, uint32_t* out_w, uint32_t* out_h);

/*
 * 将 RGB8 (HWC) 图像保存为文件（按后缀自动选择 PNG / JPG / BMP / PPM，默认 PNG）。
 * 返回 0 表示成功。
 */
int Q1_ImgSaveRGB8(const char* path, const uint8_t* rgb, uint32_t w, uint32_t h);

/*
 * 通过 Kitty Graphics Protocol (PNG, f=100, q=2) 将 RGB8 (HWC) 图像输出到终端流。
 * cols / rows 指定显示占用的终端字符列/行数，传 0 表示由终端按图像像素尺寸自动决定。
 * 返回 0 表示成功。
 */
int Q1_ImgPrintKittyRGB8(FILE* stream, const uint8_t* rgb, uint32_t w, uint32_t h,
                         uint32_t cols, uint32_t rows);

#ifdef __cplusplus
}
#endif

#endif /* Q1_IMGIO_H */
