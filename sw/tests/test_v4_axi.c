/*
 * v4 remote_sim 按需测试，链接 q1-driver-core.c 和 q1-transport-remote.c。
 * 仅通过公开 Driver API 检查 AXI 故障上报、自动清错和同一连接上的数据恢复。
 */
#include "../driver/q1-driver.h"
#include "../isa/v4/q1-isa-v4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "FAIL [%s:%d] %s\n", __FILE__, __LINE__, #cond); \
    exit(1); \
} } while (0)

enum { LONG_BYTES = 8192, SHORT_BYTES = 64 };

static Q1_Status submit_copy(Q1_Driver drv, Q1_DrvMem cmd, uint32_t src, uint32_t dst,
                             uint32_t bytes) {
    Q1_V4Insn* stream = Q1_DrvMemPtr(cmd);
    stream[0] = q1_v4_insn_load(0, Q1_V4_SEM(Q1_V4_Q_LOAD, Q1_V4_Q_STORE),
                                Q1_V4_LD_VSP, 0, 0, 0, src, 0, 1, bytes / 16);
    stream[1] = q1_v4_insn_store(Q1_V4_SEM(Q1_V4_Q_STORE, Q1_V4_Q_LOAD), 0,
                                 0, 0, dst, 0, 1, bytes);
    stream[2] = q1_v4_insn_finish();
    CHECK(Q1_DrvMemSync(cmd, 0, 3 * sizeof(*stream), Q1_SYNC_TO_DEVICE) == Q1_OK);
    return Q1_DrvSubmit(drv, cmd, 0, 3, NULL);
}

int main(void) {
    Q1_Driver drv;
    Q1_DrvInfo info;
    Q1_DrvMem cmd, src, dst, tail;
    CHECK(Q1_DrvOpen(0, &drv) == Q1_OK);
    CHECK(Q1_DrvGetInfo(drv, &info) == Q1_OK && info.hw_id == Q1_HW_ID_V4);
    CHECK(Q1_DrvMemAlloc(drv, 3 * sizeof(Q1_V4Insn), &cmd) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, LONG_BYTES, &src) == Q1_OK);
    CHECK(Q1_DrvMemAlloc(drv, LONG_BYTES, &dst) == Q1_OK);
    /* remote 分配器从低向高分配，最后一个块后紧邻空闲区。地址 0 在映射之外。 */
    CHECK(Q1_DrvMemAlloc(drv, SHORT_BYTES, &tail) == Q1_OK);
    const uint32_t in = (uint32_t)Q1_DrvMemPhyAddr(src);
    const uint32_t out = (uint32_t)Q1_DrvMemPhyAddr(dst);
    const uint32_t edge = (uint32_t)Q1_DrvMemPhyAddr(tail);
    const struct {
        const char* name;
        uint32_t src, dst, error;
    } cases[] = {
        { "LOAD unmapped", 0, out, Q1_V4_ERR_RD_RESP },
        { "LOAD across free region", edge, out, Q1_V4_ERR_RD_RESP },
        { "STORE unmapped", in, 0, Q1_V4_ERR_WR_RESP },
        { "STORE across free region", in, edge, Q1_V4_ERR_WR_RESP }
    };

    uint8_t* data = Q1_DrvMemPtr(src);
    uint8_t* output = Q1_DrvMemPtr(dst);
    uint8_t guard[SHORT_BYTES];
    memset(guard, 0xa5, sizeof guard);
    for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++) {
        for (unsigned j = 0; j < LONG_BYTES; j++)
            data[j] = (uint8_t)(11 * j + i);
        memset(output, 0xa5, LONG_BYTES);
        memcpy(Q1_DrvMemPtr(tail), guard, sizeof guard);
        CHECK(Q1_DrvMemSync(src, 0, LONG_BYTES, Q1_SYNC_TO_DEVICE) == Q1_OK);
        CHECK(Q1_DrvMemSync(dst, 0, LONG_BYTES, Q1_SYNC_TO_DEVICE) == Q1_OK);
        CHECK(Q1_DrvMemSync(tail, 0, SHORT_BYTES, Q1_SYNC_TO_DEVICE) == Q1_OK);

        CHECK(submit_copy(drv, cmd, cases[i].src, cases[i].dst, LONG_BYTES) == Q1_EIO);
        CHECK(Q1_DrvLastError(drv) == cases[i].error);
        /* remote 对失败的写突发整笔拒绝。LOAD 失败也不能放行依赖它的 STORE。 */
        CHECK(Q1_DrvMemSync(tail, 0, SHORT_BYTES, Q1_SYNC_FROM_DEVICE) == Q1_OK);
        CHECK(memcmp(Q1_DrvMemPtr(tail), guard, SHORT_BYTES) == 0);
        CHECK(Q1_DrvMemSync(dst, 0, LONG_BYTES, Q1_SYNC_FROM_DEVICE) == Q1_OK);
        for (unsigned j = 0; j < LONG_BYTES; j++)
            CHECK(output[j] == 0xa5);

        CHECK(submit_copy(drv, cmd, in, edge, SHORT_BYTES) == Q1_OK);
        CHECK(Q1_DrvLastError(drv) == 0);
        CHECK(Q1_DrvMemSync(tail, 0, SHORT_BYTES, Q1_SYNC_FROM_DEVICE) == Q1_OK);
        CHECK(memcmp(Q1_DrvMemPtr(tail), data, SHORT_BYTES) == 0);
        printf("PASS %s + driver recovery\n", cases[i].name);
    }
    Q1_DrvMemFree(tail);
    Q1_DrvMemFree(dst);
    Q1_DrvMemFree(src);
    Q1_DrvMemFree(cmd);
    CHECK(Q1_DrvClose(drv) == Q1_OK);
    return 0;
}
