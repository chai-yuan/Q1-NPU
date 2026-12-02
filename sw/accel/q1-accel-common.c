#include "q1-accel-internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

const char* Q1_StatusString(Q1_Status status) {
    switch (status) {
    case Q1_OK:       return "success";
    case Q1_EINVAL:   return "invalid argument or alignment";
    case Q1_ENOMEM:   return "out of memory";
    case Q1_ENOTSUP:  return "unsupported capability or format";
    case Q1_EBUSY:    return "resource is still busy";
    case Q1_EIO:      return "device I/O or execution error";
    case Q1_ETIMEOUT: return "device timeout";
    default:          return "unknown status";
    }
}

float q1_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03ffu;
            bits = sign | ((uint32_t)(e + 112) << 23) | (mant << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

uint16_t q1_f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp   = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp >= 31) {
        if (((bits >> 23) & 0xffu) == 0xffu && mant != 0u)
            return (uint16_t)(sign | 0x7e00u);
        return (uint16_t)(sign | 0x7c00u);
    }
    if (exp <= 0) {
        if (exp < -10)
            return sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    return (uint16_t)(sign | ((uint16_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

float q1_bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

uint16_t q1_f32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    if (((bits >> 23) & 0xffu) != 0xffu) {
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7fffu + lsb;
    }
    return (uint16_t)(bits >> 16);
}

static int check_view_bounds(uint32_t align_bytes,
                             const Q1_View* v,
                             uint32_t rows,
                             uint32_t cols,
                             size_t* out_stride,
                             size_t* out_span) {
    if (!v || !v->buffer || rows == 0 || cols == 0)
        return 0;
    if ((v->offset % align_bytes) != 0)
        return 0;

    size_t row_bytes = 0;
    if (v->dtype == Q1_DTYPE_Q8_G128) {
        if ((cols % Q1_Q8_G128_GROUP) != 0)
            return 0;
        size_t blks = (size_t)(cols / Q1_Q8_G128_GROUP);
        if (blks > SIZE_MAX / Q1_Q8_G128_BLOCK_BYTES)
            return 0;
        row_bytes = blks * Q1_Q8_G128_BLOCK_BYTES;
    } else {
        size_t elem = Q1_DTypeSize(v->dtype);
        if (elem == 0 || cols > SIZE_MAX / elem)
            return 0;
        row_bytes = (size_t)cols * elem;
    }
    size_t stride = v->row_stride ? v->row_stride : Q1_ALIGN_UP(row_bytes, align_bytes);
    if (stride < row_bytes)
        return 0;
    if (rows > 1 && (stride % align_bytes) != 0)
        return 0;

    size_t cap = Q1_BufferSize(v->buffer);
    if (v->offset > cap || row_bytes > cap - v->offset)
        return 0;
    size_t avail = cap - v->offset - row_bytes;
    if ((uint64_t)(rows - 1u) > (uint64_t)(avail / stride))
        return 0;

    *out_stride = stride;
    *out_span   = (size_t)(rows - 1u) * stride + row_bytes;
    return 1;
}

static int ranges_disjoint(Q1_Buffer a_buf, size_t a_off, size_t a_span,
                           Q1_Buffer b_buf, size_t b_off, size_t b_span) {
    if (a_buf != b_buf)
        return 1;
    return (a_off + a_span <= b_off) || (b_off + b_span <= a_off);
}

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
                             size_t* out_out_stride) {
    if (!input || !output || rows == 0 || cols_k == 0 || cols_n == 0)
        return Q1_EINVAL;

    size_t out_elem = Q1_DTypeSize(output->dtype);
    if (out_elem == 0 || (input->dtype != Q1_DTYPE_Q8_G128 && Q1_DTypeSize(input->dtype) == 0))
        return Q1_EINVAL;

    if (!(in_dtypes_mask & Q1_DTYPE_BIT(input->dtype)) ||
        !(out_dtypes_mask & Q1_DTYPE_BIT(output->dtype)))
        return Q1_ENOTSUP;

    size_t in_stride = 0, in_span = 0;
    size_t out_stride = 0, out_span = 0;
    if (!check_view_bounds(align_bytes, input, rows, cols_k, &in_stride, &in_span) ||
        !check_view_bounds(align_bytes, output, rows, cols_n, &out_stride, &out_span))
        return Q1_EINVAL;

    if (!ranges_disjoint(input->buffer, input->offset, in_span,
                         output->buffer, output->offset, out_span))
        return Q1_EINVAL;

    if (epilogue) {
        if (epilogue->act < Q1_ACT_NONE || epilogue->act > Q1_ACT_GELU ||
            epilogue->fuse < Q1_FUSE_NONE || epilogue->fuse > Q1_FUSE_MUL)
            return Q1_EINVAL;

        if (epilogue->scale.buffer) {
            if (epilogue->scale.dtype != output->dtype)
                return Q1_EINVAL;
            size_t s_stride = 0, s_span = 0;
            if (!check_view_bounds(align_bytes, &epilogue->scale, 1u, cols_n, &s_stride, &s_span) ||
                !ranges_disjoint(epilogue->scale.buffer, epilogue->scale.offset, s_span,
                                 output->buffer, output->offset, out_span))
                return Q1_EINVAL;
        }
        if (epilogue->bias.buffer) {
            if (epilogue->bias.dtype != output->dtype)
                return Q1_EINVAL;
            size_t b_stride = 0, b_span = 0;
            if (!check_view_bounds(align_bytes, &epilogue->bias, 1u, cols_n, &b_stride, &b_span) ||
                !ranges_disjoint(epilogue->bias.buffer, epilogue->bias.offset, b_span,
                                 output->buffer, output->offset, out_span))
                return Q1_EINVAL;
        }
        if (epilogue->fuse != Q1_FUSE_NONE) {
            if (!epilogue->aux.buffer || epilogue->aux.dtype != output->dtype)
                return Q1_EINVAL;
            size_t a_stride = 0, a_span = 0;
            if (!check_view_bounds(align_bytes, &epilogue->aux, rows, cols_n, &a_stride, &a_span) ||
                !ranges_disjoint(epilogue->aux.buffer, epilogue->aux.offset, a_span,
                                 output->buffer, output->offset, out_span))
                return Q1_EINVAL;
        }
    }

    *out_in_stride  = in_stride;
    *out_out_stride = out_stride;
    return Q1_OK;
}

static inline float read_elem_f32(const uint8_t* base, size_t idx, Q1_DType dt) {
    if (dt == Q1_DTYPE_F32) {
        float v;
        memcpy(&v, base + idx * 4u, 4u);
        return v;
    }
    uint16_t raw;
    memcpy(&raw, base + idx * 2u, 2u);
    return dt == Q1_DTYPE_F16 ? q1_fp16_to_f32(raw) : q1_bf16_to_f32(raw);
}

static inline void write_elem_f32(uint8_t* base, size_t idx, Q1_DType dt, float v) {
    if (dt == Q1_DTYPE_F32) {
        memcpy(base + idx * 4u, &v, 4u);
        return;
    }
    uint16_t raw = dt == Q1_DTYPE_F16 ? q1_f32_to_fp16(v) : q1_f32_to_bf16(v);
    memcpy(base + idx * 2u, &raw, 2u);
}

static inline float apply_act(float x, Q1_ActType act) {
    switch (act) {
    case Q1_ACT_RELU:
        return x > 0.0f ? x : 0.0f;
    case Q1_ACT_SILU:
        return x / (1.0f + expf(-x));
    case Q1_ACT_GELU:
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    default:
        return x;
    }
}

void q1_exec_epilogue_sw(uint32_t rows,
                         uint32_t cols_n,
                         const Q1_View* output,
                         size_t out_stride,
                         const Q1_Epilogue* ep) {
    if (!q1_has_epilogue(ep))
        return;

    Q1_DType dt = output->dtype;
    uint8_t* out_base = (uint8_t*)Q1_BufferPtr(output->buffer) + output->offset;
    const uint8_t* scale_base = ep->scale.buffer
        ? (const uint8_t*)Q1_BufferPtr(ep->scale.buffer) + ep->scale.offset
        : NULL;
    const uint8_t* bias_base = ep->bias.buffer
        ? (const uint8_t*)Q1_BufferPtr(ep->bias.buffer) + ep->bias.offset
        : NULL;
    const uint8_t* aux_base = (ep->fuse != Q1_FUSE_NONE && ep->aux.buffer)
        ? (const uint8_t*)Q1_BufferPtr(ep->aux.buffer) + ep->aux.offset
        : NULL;
    size_t aux_stride = 0;
    if (aux_base) {
        aux_stride = ep->aux.row_stride
            ? ep->aux.row_stride
            : Q1_DefaultStride(cols_n, dt);
    }

    /* F32 快速路径：直接 float* 寻址，便于编译器自动向量化。 */
    if (dt == Q1_DTYPE_F32) {
        const float* sp = (const float*)scale_base;
        const float* bp = (const float*)bias_base;
        for (uint32_t m = 0; m < rows; m++) {
            float* yp = (float*)(out_base + (size_t)m * out_stride);
            const float* ap = aux_base ? (const float*)(aux_base + (size_t)m * aux_stride) : NULL;
            for (uint32_t n = 0; n < cols_n; n++) {
                float v = yp[n];
                if (sp) v *= sp[n];
                if (bp) v += bp[n];
                if (ep->act != Q1_ACT_NONE)
                    v = apply_act(v, ep->act);
                if (ep->fuse == Q1_FUSE_ADD)
                    v += ap[n];
                else if (ep->fuse == Q1_FUSE_MUL)
                    v *= ap[n];
                yp[n] = v;
            }
        }
        return;
    }

    for (uint32_t m = 0; m < rows; m++) {
        uint8_t* yrow = out_base + (size_t)m * out_stride;
        const uint8_t* arow = aux_base ? (aux_base + (size_t)m * aux_stride) : NULL;
        for (uint32_t n = 0; n < cols_n; n++) {
            float v = read_elem_f32(yrow, n, dt);
            if (scale_base) v *= read_elem_f32(scale_base, n, dt);
            if (bias_base)  v += read_elem_f32(bias_base, n, dt);
            if (ep->act != Q1_ACT_NONE)
                v = apply_act(v, ep->act);
            if (ep->fuse == Q1_FUSE_ADD)
                v += read_elem_f32(arow, n, dt);
            else if (ep->fuse == Q1_FUSE_MUL)
                v *= read_elem_f32(arow, n, dt);
            write_elem_f32(yrow, n, dt, v);
        }
    }
}
