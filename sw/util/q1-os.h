#ifndef Q1_OS_H
#define Q1_OS_H

/*
 * q1-os.h —— 跨平台极薄 OS 适配内联封装（POSIX / Windows）。
 *
 * 目的：
 * 使纯 C11 软件推理栈（util/ 与 model/soft/）仅依赖标准 C11 + 极少 OS 原语，
 * 既可用 Linux/macOS 系统 cc 编译，也可用 zig cc 直接交叉编译出 Linux 静态程序与 Windows .exe。
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#include <malloc.h>
#include <time.h>
#else
#include <time.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline void* q1_aligned_alloc(size_t alignment, size_t bytes) {
    if (alignment < sizeof(void*))
        alignment = sizeof(void*);
    size_t sz = bytes ? bytes : alignment;
    size_t rem = sz % alignment;
    if (rem != 0u) {
        if (sz > SIZE_MAX - (alignment - rem))
            return NULL;
        sz += (alignment - rem);
    }
#ifdef _WIN32
    return _aligned_malloc(sz, alignment);
#else
    void* ptr = NULL;
    if (posix_memalign(&ptr, alignment, sz) != 0)
        return NULL;
    return ptr;
#endif
}

static inline void q1_aligned_free(void* ptr) {
    if (!ptr)
        return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline uint64_t q1_now_ns(void) {
#ifdef _WIN32
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC)
        return 0u;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0u;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* Q1_OS_H */
