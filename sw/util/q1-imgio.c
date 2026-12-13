#include "q1-imgio.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "../third_party/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb_image_write.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

static void resize_center_crop_rgb8(const uint8_t* src, uint32_t sw, uint32_t sh,
                                    uint8_t* dst, uint32_t dw, uint32_t dh) {
    /* 居中按目标宽高比裁剪 */
    double src_aspect = (double)sw / (double)sh;
    double dst_aspect = (double)dw / (double)dh;
    double crop_w = (double)sw;
    double crop_h = (double)sh;
    if (src_aspect > dst_aspect)
        crop_w = (double)sh * dst_aspect;
    else
        crop_h = (double)sw / dst_aspect;

    double x0 = ((double)sw - crop_w) * 0.5;
    double y0 = ((double)sh - crop_h) * 0.5;

    for (uint32_t dy = 0; dy < dh; dy++) {
        double sy = y0 + ((double)dy + 0.5) * (crop_h / (double)dh) - 0.5;
        if (sy < 0.0) sy = 0.0;
        if (sy > (double)(sh - 1u)) sy = (double)(sh - 1u);
        uint32_t iy0 = (uint32_t)sy;
        uint32_t iy1 = (iy0 + 1u < sh) ? (iy0 + 1u) : (sh - 1u);
        double fy = sy - (double)iy0;

        for (uint32_t dx = 0; dx < dw; dx++) {
            double sx = x0 + ((double)dx + 0.5) * (crop_w / (double)dw) - 0.5;
            if (sx < 0.0) sx = 0.0;
            if (sx > (double)(sw - 1u)) sx = (double)(sw - 1u);
            uint32_t ix0 = (uint32_t)sx;
            uint32_t ix1 = (ix0 + 1u < sw) ? (ix0 + 1u) : (sw - 1u);
            double fx = sx - (double)ix0;

            const uint8_t* p00 = src + ((size_t)iy0 * sw + ix0) * 3u;
            const uint8_t* p01 = src + ((size_t)iy0 * sw + ix1) * 3u;
            const uint8_t* p10 = src + ((size_t)iy1 * sw + ix0) * 3u;
            const uint8_t* p11 = src + ((size_t)iy1 * sw + ix1) * 3u;
            uint8_t* out = dst + ((size_t)dy * dw + dx) * 3u;

            for (uint32_t c = 0; c < 3u; c++) {
                double top = (1.0 - fx) * p00[c] + fx * p01[c];
                double bot = (1.0 - fx) * p10[c] + fx * p11[c];
                double val = (1.0 - fy) * top + fy * bot;
                int iv = (int)lrint(val);
                if (iv < 0) iv = 0;
                if (iv > 255) iv = 255;
                out[c] = (uint8_t)iv;
            }
        }
    }
}

int Q1_ImgLoadRGB8(const char* path, uint32_t target_w, uint32_t target_h,
                   uint8_t** out_rgb, uint32_t* out_w, uint32_t* out_h) {
    if (!path || !out_rgb)
        return -1;
    *out_rgb = NULL;

    int w = 0, h = 0, ch = 0;
    unsigned char* raw = stbi_load(path, &w, &h, &ch, 3);
    if (!raw || w <= 0 || h <= 0)
        return -1;

    uint32_t sw = (uint32_t)w;
    uint32_t sh = (uint32_t)h;
    uint32_t dw = target_w > 0u ? target_w : sw;
    uint32_t dh = target_h > 0u ? target_h : sh;

    uint8_t* buf = malloc((size_t)dw * dh * 3u);
    if (!buf) {
        stbi_image_free(raw);
        return -1;
    }

    if (dw == sw && dh == sh) {
        memcpy(buf, raw, (size_t)dw * dh * 3u);
    } else {
        resize_center_crop_rgb8(raw, sw, sh, buf, dw, dh);
    }
    stbi_image_free(raw);

    *out_rgb = buf;
    if (out_w) *out_w = dw;
    if (out_h) *out_h = dh;
    return 0;
}

static int has_ext_ci(const char* path, const char* ext) {
    size_t plen = strlen(path);
    size_t elen = strlen(ext);
    if (plen < elen)
        return 0;
    const char* p = path + (plen - elen);
    for (size_t i = 0; i < elen; i++) {
        if (tolower((unsigned char)p[i]) != tolower((unsigned char)ext[i]))
            return 0;
    }
    return 1;
}

int Q1_ImgSaveRGB8(const char* path, const uint8_t* rgb, uint32_t w, uint32_t h) {
    if (!path || !rgb || w == 0u || h == 0u)
        return -1;

    if (has_ext_ci(path, ".ppm")) {
        FILE* f = fopen(path, "wb");
        if (!f)
            return -1;
        int ok = (fprintf(f, "P6\n%u %u\n255\n", w, h) > 0) &&
                 (fwrite(rgb, 1, (size_t)w * h * 3u, f) == (size_t)w * h * 3u);
        fclose(f);
        return ok ? 0 : -1;
    }
    if (has_ext_ci(path, ".bmp"))
        return stbi_write_bmp(path, (int)w, (int)h, 3, rgb) ? 0 : -1;
    if (has_ext_ci(path, ".jpg") || has_ext_ci(path, ".jpeg"))
        return stbi_write_jpg(path, (int)w, (int)h, 3, rgb, 95) ? 0 : -1;
    return stbi_write_png(path, (int)w, (int)h, 3, rgb, (int)(w * 3u)) ? 0 : -1;
}
