#ifndef Q1_ACCEL_INTERNAL_H
#define Q1_ACCEL_INTERNAL_H

#include "q1-accel.h"
#include "../util/q1-fp.h"

/* 内部共享工具与后端虚表（仅 sw/accel/ 内部实现文件使用，不对外暴露）。 */

typedef struct q1_accel_ops Q1_AccelOps;

/* 各后端自定义句柄结构体的公共首部（确保首字段偏移为 0）。 */
typedef struct {
    const Q1_AccelOps* ops;
    Q1_Driver owned_drv;
    Q1_Status (*close_owned_drv)(Q1_Driver drv);
} Q1_DeviceHeader;

typedef struct {
    const Q1_AccelOps* ops;
} Q1_ObjHeader;

struct q1_accel_ops {
    const char* name;

    Q1_Status (*wrap_driver)(Q1_Driver drv, const Q1_DrvOps* drv_ops, Q1_Device* out_device);
    Q1_Status (*device_close)(Q1_Device device);
    Q1_Status (*device_get_caps)(Q1_Device device, Q1_Caps* out_caps);
    Q1_Status (*device_get_perf)(Q1_Device device, Q1_Perf* out_perf);
    Q1_Status (*device_reset_perf)(Q1_Device device);

    Q1_Status (*weight_create)(Q1_Device device, const Q1_WeightDesc* desc, Q1_Weight* out_weight);
    void      (*weight_destroy)(Q1_Weight weight);
    void      (*weight_shape)(Q1_Weight weight, uint32_t* out_n, uint32_t* out_k);

    Q1_Status (*buffer_alloc)(Q1_Device device, size_t bytes, Q1_Buffer* out_buffer);
    void      (*buffer_free)(Q1_Buffer buffer);
    void*     (*buffer_ptr)(Q1_Buffer buffer);
    size_t    (*buffer_size)(Q1_Buffer buffer);
    Q1_Status (*buffer_sync)(Q1_Buffer buffer, size_t offset, size_t bytes, Q1_SyncDir dir);

    Q1_Status (*cmd_create)(Q1_Device device, Q1_Cmd* out_cmd);
    void      (*cmd_destroy)(Q1_Cmd cmd);
    Q1_Status (*cmd_reset)(Q1_Cmd cmd);
    Q1_Status (*cmd_matmul)(Q1_Cmd cmd, Q1_Weight weight, const Q1_View* input,
                            const Q1_View* output, uint32_t rows, const Q1_Epilogue* epilogue);
    Q1_Status (*cmd_compile)(Q1_Cmd cmd);
    Q1_Status (*cmd_run)(Q1_Cmd cmd);

    Q1_Status (*matmul)(Q1_Device device, Q1_Weight weight, const Q1_View* input,
                        const Q1_View* output, uint32_t rows, const Q1_Epilogue* epilogue);

    Q1_Driver (*device_get_driver)(Q1_Device device);
    Q1_DrvMem (*buffer_get_drv_mem)(Q1_Buffer buffer);
    Q1_DrvMem (*cmd_get_insn_mem)(Q1_Cmd cmd, size_t* out_byte_offset, uint32_t* out_insn_count);
};

extern const Q1_AccelOps g_q1_accel_soft_ops;
extern const Q1_AccelOps g_q1_accel_v2_ops;
extern const Q1_AccelOps g_q1_accel_v3_ops;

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

void q1_exec_epilogue_sw(uint32_t rows,
                         uint32_t cols_n,
                         const Q1_View* output,
                         size_t out_stride,
                         const Q1_Epilogue* epilogue);

#endif /* Q1_ACCEL_INTERNAL_H */
