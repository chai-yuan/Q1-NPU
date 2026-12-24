#include "q1-imgio.h"

#include <ctype.h>
#include <limits.h>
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

typedef struct {
    uint8_t* data;
    size_t   len;
    size_t   cap;
    int      oom;
} KittyMemBuf;

static void kitty_membuf_write(void* ctx, void* data, int size) {
    KittyMemBuf* b = (KittyMemBuf*)ctx;
    if (b->oom || size <= 0)
        return;
    size_t n = (size_t)size;
    if (n > SIZE_MAX - b->len) {
        b->oom = 1;
        return;
    }
    size_t need = b->len + n;
    if (need > b->cap) {
        size_t ncap = b->cap ? b->cap : 16384u;
        while (ncap < need) {
            if (ncap > SIZE_MAX / 2u) {
                ncap = need;
                break;
            }
            ncap *= 2u;
        }
        uint8_t* p = (uint8_t*)realloc(b->data, ncap);
        if (!p) {
            b->oom = 1;
            return;
        }
        b->data = p;
        b->cap  = ncap;
    }
    memcpy(b->data + b->len, data, n);
    b->len += n;
}

static size_t kitty_b64_encode(const uint8_t* src, size_t len, char* dst) {
    static const char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t i = 0u, o = 0u;
    while (i + 3u <= len) {
        uint32_t v = ((uint32_t)src[i] << 16) |
                     ((uint32_t)src[i + 1u] << 8) |
                     (uint32_t)src[i + 2u];
        dst[o++] = tbl[(v >> 18) & 0x3Fu];
        dst[o++] = tbl[(v >> 12) & 0x3Fu];
        dst[o++] = tbl[(v >> 6) & 0x3Fu];
        dst[o++] = tbl[v & 0x3Fu];
        i += 3u;
    }
    size_t rem = len - i;
    if (rem == 1u) {
        uint32_t v = (uint32_t)src[i] << 16;
        dst[o++] = tbl[(v >> 18) & 0x3Fu];
        dst[o++] = tbl[(v >> 12) & 0x3Fu];
        dst[o++] = '=';
        dst[o++] = '=';
    } else if (rem == 2u) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1u] << 8);
        dst[o++] = tbl[(v >> 18) & 0x3Fu];
        dst[o++] = tbl[(v >> 12) & 0x3Fu];
        dst[o++] = tbl[(v >> 6) & 0x3Fu];
        dst[o++] = '=';
    }
    return o;
}

int Q1_ImgPrintKittyRGB8(FILE* stream, const uint8_t* rgb, uint32_t w, uint32_t h,
                         uint32_t cols, uint32_t rows) {
    if (!stream || !rgb || w == 0u || h == 0u ||
        w > (uint32_t)(INT_MAX / 3) || h > (uint32_t)INT_MAX)
        return -1;

    KittyMemBuf png = { NULL, 0u, 0u, 0 };
    int ok = stbi_write_png_to_func(kitty_membuf_write, &png,
                                    (int)w, (int)h, 3, rgb, (int)(w * 3u));
    if (!ok || png.oom || png.len == 0u) {
        free(png.data);
        return -1;
    }

    /* Kitty 规范要求单片 Base64 <= 4096 字节且非末片为 4 的倍数；3072 原始字节恰好编码为 4096 字符 */
    enum { RAW_CHUNK = 3072u, B64_CHUNK = 4096u };
    char b64[B64_CHUNK];
    int rc = 0;

    for (size_t off = 0u; off < png.len; off += RAW_CHUNK) {
        size_t chunk = png.len - off;
        if (chunk > RAW_CHUNK)
            chunk = RAW_CHUNK;
        int more = (off + chunk < png.len) ? 1 : 0;
        size_t b64_len = kitty_b64_encode(png.data + off, chunk, b64);

        if (off == 0u) {
            if (fprintf(stream, "\033_Ga=T,f=100,q=2") < 0) {
                rc = -1;
                break;
            }
            if (cols > 0u && fprintf(stream, ",c=%u", cols) < 0) {
                rc = -1;
                break;
            }
            if (rows > 0u && fprintf(stream, ",r=%u", rows) < 0) {
                rc = -1;
                break;
            }
            if (fprintf(stream, ",m=%d;", more) < 0) {
                rc = -1;
                break;
            }
        } else {
            if (fprintf(stream, "\033_Gm=%d;", more) < 0) {
                rc = -1;
                break;
            }
        }

        if (fwrite(b64, 1u, b64_len, stream) != b64_len ||
            fwrite("\033\\", 1u, 2u, stream) != 2u) {
            rc = -1;
            break;
        }
    }

    if (rc == 0 && (fputc('\n', stream) == EOF || fflush(stream) != 0))
        rc = -1;

    free(png.data);
    return rc;
}
