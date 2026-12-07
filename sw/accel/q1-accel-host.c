/*
 * q1-accel-host.c —— 宿主便捷设备打开入口（仅供主程序与单元测试链接，.so 插件不链接）。
 *
 * 通过环境变量 Q1_BACKEND 控制后端：
 *   - 未设置或 "soft"   : 纯软件参考后端；
 *   - "remote" / "hw"  : 打开底层 Q1_Driver 并依据 CORE_ID 自动路由到对应硬件后端。
 */

#include "q1-accel-internal.h"

#include <stdlib.h>
#include <string.h>

Q1_Status Q1_DeviceOpen(uint32_t device_index, Q1_Device* out_device) {
    if (!out_device)
        return Q1_EINVAL;
    *out_device = NULL;

    const char* backend = getenv("Q1_BACKEND");
    if (!backend || !*backend || strcmp(backend, "soft") == 0) {
        if (device_index != 0)
            return Q1_ENOTSUP;
        return Q1_DeviceWrapDriver(NULL, NULL, out_device);
    }

    if (strcmp(backend, "remote") == 0 || strcmp(backend, "hw") == 0) {
        Q1_Driver drv = NULL;
        Q1_Status st = Q1_DrvOpen(device_index, &drv);
        if (st != Q1_OK)
            return st;

        st = Q1_DeviceWrapDriver(drv, Q1_DrvGetOps(), out_device);
        if (st != Q1_OK) {
            Q1_DrvClose(drv);
            return st;
        }
        Q1_DeviceHeader* hdr = (Q1_DeviceHeader*)(*out_device);
        hdr->owned_drv       = drv;
        hdr->close_owned_drv = Q1_DrvClose;
        return Q1_OK;
    }

    return Q1_EINVAL;
}
