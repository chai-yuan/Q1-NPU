#include "q1-accel-internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/* ---------------- 公共参数校验与软件 Epilogue 兜底 ---------------- */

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
        const uint8_t* arow = aux_base ? (const uint8_t*)aux_base + (size_t)m * aux_stride : NULL;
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

/* ---------------- 自动路由与虚表分发 ---------------- */

static inline const Q1_AccelOps* dev_ops(Q1_Device dev) {
    return dev ? ((const Q1_DeviceHeader*)dev)->ops : NULL;
}

static inline const Q1_AccelOps* obj_ops(const void* obj) {
    return obj ? ((const Q1_ObjHeader*)obj)->ops : NULL;
}

Q1_Status Q1_DeviceWrapDriver(Q1_Driver drv, const Q1_DrvOps* drv_ops, Q1_Device* out_device) {
    if (!out_device)
        return Q1_EINVAL;
    *out_device = NULL;

    if (!drv) {
        return g_q1_accel_soft_ops.wrap_driver(NULL, NULL, out_device);
    }
    if (!drv_ops || !drv_ops->get_info)
        return Q1_EINVAL;

    Q1_DrvInfo info;
    Q1_Status st = drv_ops->get_info(drv, &info);
    if (st != Q1_OK)
        return st;

    if (info.hw_id == Q1_HW_ID_V2)
        return g_q1_accel_v2_ops.wrap_driver(drv, drv_ops, out_device);
    if (info.hw_id == Q1_HW_ID_V3)
        return g_q1_accel_v3_ops.wrap_driver(drv, drv_ops, out_device);

    return Q1_ENOTSUP;
}

Q1_Status Q1_DeviceClose(Q1_Device device) {
    if (!device)
        return Q1_EINVAL;
    Q1_DeviceHeader hdr = *(const Q1_DeviceHeader*)device;
    Q1_Status st = hdr.ops->device_close(device);
    if (st != Q1_OK)
        return st;
    if (hdr.owned_drv && hdr.close_owned_drv)
        return hdr.close_owned_drv(hdr.owned_drv);
    return Q1_OK;
}

Q1_Status Q1_DeviceGetCaps(Q1_Device device, Q1_Caps* out_caps) {
    const Q1_AccelOps* ops = dev_ops(device);
    return ops ? ops->device_get_caps(device, out_caps) : Q1_EINVAL;
}

Q1_Status Q1_DeviceGetPerf(Q1_Device device, Q1_Perf* out_perf) {
    const Q1_AccelOps* ops = dev_ops(device);
    return ops ? ops->device_get_perf(device, out_perf) : Q1_EINVAL;
}

Q1_Status Q1_DeviceResetPerf(Q1_Device device) {
    const Q1_AccelOps* ops = dev_ops(device);
    return ops ? ops->device_reset_perf(device) : Q1_EINVAL;
}

Q1_Status Q1_WeightCreate(Q1_Device device, const Q1_WeightDesc* desc, Q1_Weight* out_weight) {
    if (out_weight)
        *out_weight = NULL;
    const Q1_AccelOps* ops = dev_ops(device);
    return ops ? ops->weight_create(device, desc, out_weight) : Q1_EINVAL;
}

void Q1_WeightDestroy(Q1_Weight weight) {
    const Q1_AccelOps* ops = obj_ops(weight);
    if (ops)
        ops->weight_destroy(weight);
}

void Q1_WeightShape(Q1_Weight weight, uint32_t* out_n, uint32_t* out_k) {
    const Q1_AccelOps* ops = obj_ops(weight);
    if (ops) {
        ops->weight_shape(weight, out_n, out_k);
    } else {
        if (out_n) *out_n = 0u;
        if (out_k) *out_k = 0u;
    }
}

Q1_Status Q1_BufferAlloc(Q1_Device device, size_t bytes, Q1_Buffer* out_buffer) {
    if (out_buffer)
        *out_buffer = NULL;
    const Q1_AccelOps* ops = dev_ops(device);
    return ops ? ops->buffer_alloc(device, bytes, out_buffer) : Q1_EINVAL;
}

void Q1_BufferFree(Q1_Buffer buffer) {
    const Q1_AccelOps* ops = obj_ops(buffer);
    if (ops)
        ops->buffer_free(buffer);
}

void* Q1_BufferPtr(Q1_Buffer buffer) {
    const Q1_AccelOps* ops = obj_ops(buffer);
    return ops ? ops->buffer_ptr(buffer) : NULL;
}

size_t Q1_BufferSize(Q1_Buffer buffer) {
    const Q1_AccelOps* ops = obj_ops(buffer);
    return ops ? ops->buffer_size(buffer) : 0u;
}

Q1_Status Q1_BufferSync(Q1_Buffer buffer, size_t offset, size_t bytes, Q1_SyncDir dir) {
    const Q1_AccelOps* ops = obj_ops(buffer);
    return ops ? ops->buffer_sync(buffer, offset, bytes, dir) : Q1_EINVAL;
}

Q1_Status Q1_CmdCreate(Q1_Device device, Q1_Cmd* out_cmd) {
    if (out_cmd)
        *out_cmd = NULL;
    const Q1_AccelOps* ops = dev_ops(device);
    return ops ? ops->cmd_create(device, out_cmd) : Q1_EINVAL;
}

void Q1_CmdDestroy(Q1_Cmd cmd) {
    const Q1_AccelOps* ops = obj_ops(cmd);
    if (ops)
        ops->cmd_destroy(cmd);
}

Q1_Status Q1_CmdReset(Q1_Cmd cmd) {
    const Q1_AccelOps* ops = obj_ops(cmd);
    return ops ? ops->cmd_reset(cmd) : Q1_EINVAL;
}

Q1_Status Q1_CmdMatMul(Q1_Cmd cmd,
                       Q1_Weight weight,
                       const Q1_View* input,
                       const Q1_View* output,
                       uint32_t rows,
                       const Q1_Epilogue* epilogue) {
    const Q1_AccelOps* ops = obj_ops(cmd);
    return ops ? ops->cmd_matmul(cmd, weight, input, output, rows, epilogue) : Q1_EINVAL;
}

Q1_Status Q1_CmdCompile(Q1_Cmd cmd) {
    const Q1_AccelOps* ops = obj_ops(cmd);
    return ops ? ops->cmd_compile(cmd) : Q1_EINVAL;
}

Q1_Status Q1_CmdRun(Q1_Cmd cmd) {
    const Q1_AccelOps* ops = obj_ops(cmd);
    return ops ? ops->cmd_run(cmd) : Q1_EINVAL;
}

Q1_Status Q1_MatMul(Q1_Device device,
                    Q1_Weight weight,
                    const Q1_View* input,
                    const Q1_View* output,
                    uint32_t rows,
                    const Q1_Epilogue* epilogue) {
    const Q1_AccelOps* ops = dev_ops(device);
    return ops ? ops->matmul(device, weight, input, output, rows, epilogue) : Q1_EINVAL;
}

Q1_Driver Q1_DeviceGetDriver(Q1_Device device) {
    const Q1_AccelOps* ops = dev_ops(device);
    return ops ? ops->device_get_driver(device) : NULL;
}

Q1_DrvMem Q1_BufferGetDrvMem(Q1_Buffer buffer) {
    const Q1_AccelOps* ops = obj_ops(buffer);
    return ops ? ops->buffer_get_drv_mem(buffer) : NULL;
}

Q1_DrvMem Q1_CmdGetInsnMem(Q1_Cmd cmd, size_t* out_byte_offset, uint32_t* out_insn_count) {
    const Q1_AccelOps* ops = obj_ops(cmd);
    if (ops)
        return ops->cmd_get_insn_mem(cmd, out_byte_offset, out_insn_count);
    if (out_byte_offset) *out_byte_offset = 0u;
    if (out_insn_count)  *out_insn_count  = 0u;
    return NULL;
}
