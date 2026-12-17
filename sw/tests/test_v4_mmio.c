/*
 * v4 控制口独立测试。只需链接 driver/q1-transport-remote.c。
 * 直接使用 transport 以观察驱动通常会清除的 DONE、ERROR 和硬件累计计数。
 */
#include "../driver/q1-transport.h"
#include "../isa/v4/q1-isa-v4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "FAIL [%s:%d] %s\n", __FILE__, __LINE__, #cond); \
    exit(1); \
} } while (0)

enum {
    CTRL = 0x00, CYCLES = 0x04, INSN_ADDR = 0x08, INSN_COUNT = 0x0c,
    BASE_LO = 0x10, BASE_HI = 0x14, RETIRED = 0x18, ERR_CODE = 0x1c,
    CORE_ID = 0x20, LOAD_ACTIVE = 0x24, FETCH_WAIT_DMA = 0x4c
};
enum { START = 1, DONE = 2, BUSY = 4, ERROR = 8, RESET = 16, IRQ_EN = 256 };
enum { CMD_OFFSET = 64, DATA_OFFSET = 1024, LOAD_COUNT = 32, WORDS = 512 };

static const Q1_TransportOps* tx;
static Q1_TransportCtx ctx;

static uint32_t read_reg(uint32_t reg) {
    uint32_t value;
    CHECK(tx->mmio_read32(ctx, reg, &value));
    return value;
}

static void write_reg(uint32_t reg, uint32_t value) {
    CHECK(tx->mmio_write32(ctx, reg, value));
}

static uint32_t wait_idle(void) {
    for (unsigned i = 0; i < 10000; i++) {
        uint32_t status = read_reg(CTRL);
        if (!(status & BUSY)) return status;
    }
    fprintf(stderr, "FAIL waiting for idle, ERR_CODE=0x%x\n", read_reg(ERR_CODE));
    exit(1);
}

static void check_reset(uint32_t base) {
    CHECK(wait_idle() == 0);
    CHECK(read_reg(ERR_CODE) == 0);
    CHECK(read_reg(CYCLES) == 0 && read_reg(RETIRED) == 0);
    for (unsigned reg = LOAD_ACTIVE; reg <= FETCH_WAIT_DMA; reg += 4)
        CHECK(read_reg(reg) == 0);
    CHECK(read_reg(BASE_LO) == base && read_reg(BASE_HI) == 0);
    CHECK(read_reg(INSN_ADDR) == CMD_OFFSET && read_reg(INSN_COUNT) == LOAD_COUNT + 1);
}

int main(void) {
    tx = q1_transport_default();
    CHECK(tx->open(0, &ctx) == Q1_OK);
    CHECK(read_reg(CORE_ID) == Q1_HW_ID_V4);
    Q1_TransportMem mem;
    const size_t bytes = DATA_OFFSET + WORDS * 16;
    CHECK(tx->mem_alloc(ctx, bytes, &mem) == Q1_OK);
    CHECK(tx->mem_phy_addr(mem) + bytes - 1 <= UINT32_MAX);
    uint32_t base = (uint32_t)tx->mem_phy_addr(mem);
    CHECK(base && base % 16 == 0);
    uint8_t* buf = tx->mem_ptr(mem);
    memset(buf, 0, bytes);
    Q1_V4Insn* stream = (Q1_V4Insn*)(buf + CMD_OFFSET);
    for (unsigned i = 0; i < LOAD_COUNT; i++)
        stream[i] = q1_v4_insn_load(0, 0, Q1_V4_LD_VSP, 0, 0, 0, DATA_OFFSET, 0, 1, WORDS);
    stream[LOAD_COUNT] = q1_v4_insn_finish();
    CHECK(tx->mem_sync(ctx, mem, 0, bytes, Q1_SYNC_TO_DEVICE) == Q1_OK);

    write_reg(INSN_ADDR, CMD_OFFSET);
    write_reg(INSN_COUNT, LOAD_COUNT + 1);
    write_reg(BASE_HI, 0);
    write_reg(BASE_LO, base + 1);
    write_reg(CTRL, START | IRQ_EN);
    CHECK(wait_idle() == (ERROR | IRQ_EN));
    CHECK(read_reg(ERR_CODE) == Q1_V4_ERR_BASE_UNALIGN);
    CHECK(read_reg(RETIRED) == 0 && read_reg(CYCLES) == 0);
    write_reg(CTRL, ERROR | IRQ_EN);
    CHECK(read_reg(CTRL) == IRQ_EN && read_reg(ERR_CODE) == 0);
    puts("PASS unaligned base and ERROR W1C");

    /* 忙时重复启动只拒绝第二次请求，原任务仍须完整退休。 */
    write_reg(BASE_LO, base);
    write_reg(CTRL, START | IRQ_EN);
    CHECK(read_reg(CTRL) & BUSY);
    write_reg(CTRL, START | IRQ_EN);
    CHECK(wait_idle() == (DONE | ERROR | IRQ_EN));
    CHECK(read_reg(ERR_CODE) == Q1_V4_ERR_BUSY_LAUNCH);
    CHECK(read_reg(RETIRED) == LOAD_COUNT + 1);
    CHECK(read_reg(LOAD_ACTIVE) == LOAD_COUNT * WORDS);
    write_reg(CTRL, ERROR | IRQ_EN);
    CHECK(read_reg(CTRL) == (DONE | IRQ_EN) && read_reg(ERR_CODE) == 0);
    write_reg(CTRL, DONE | IRQ_EN);
    CHECK(read_reg(CTRL) == IRQ_EN);
    puts("PASS busy launch, DONE and ERROR independent W1C");

    /* 复用同一段指令流的末条 FINISH，检查计数器跨提交累积。 */
    uint32_t cycles = read_reg(CYCLES);
    write_reg(INSN_ADDR, CMD_OFFSET + LOAD_COUNT * sizeof(Q1_V4Insn));
    write_reg(INSN_COUNT, 1);
    write_reg(CTRL, START);
    CHECK(wait_idle() == DONE);
    CHECK(read_reg(RETIRED) == LOAD_COUNT + 2 && read_reg(CYCLES) > cycles);
    CHECK(read_reg(LOAD_ACTIVE) == LOAD_COUNT * WORDS);
    puts("PASS cumulative counters and standalone FINISH");

    write_reg(INSN_ADDR, CMD_OFFSET);
    write_reg(INSN_COUNT, LOAD_COUNT + 1);
    write_reg(CTRL, RESET);
    check_reset(base);
    write_reg(CTRL, START | IRQ_EN);
    uint32_t progress = 0;
    for (unsigned i = 0; i < 1000 && !progress; i++)
        progress = read_reg(LOAD_ACTIVE);
    CHECK(progress && progress < LOAD_COUNT * WORDS);
    CHECK(read_reg(CTRL) == (BUSY | IRQ_EN));
    write_reg(CTRL, RESET);
    check_reset(base);
    write_reg(CTRL, START);
    CHECK(wait_idle() == DONE);
    CHECK(read_reg(RETIRED) == LOAD_COUNT + 1);
    CHECK(read_reg(LOAD_ACTIVE) == LOAD_COUNT * WORDS);
    puts("PASS soft reset during LOAD, configuration retention and recovery");

    /* AXI 读错误：Fetch 越界 (DECERR) 与 Load 跨未分配区中拍报错 (SLVERR) 及恢复。 */
    write_reg(CTRL, DONE | ERROR);
    write_reg(BASE_LO, 0);
    write_reg(BASE_HI, 0);
    write_reg(INSN_ADDR, 0);
    write_reg(INSN_COUNT, 1);
    write_reg(CTRL, START);
    CHECK(wait_idle() == ERROR);
    CHECK(read_reg(ERR_CODE) == Q1_V4_ERR_RD_RESP);
    write_reg(CTRL, ERROR);
    CHECK(read_reg(ERR_CODE) == 0);

    /* 在已分配块末尾构造跨入空闲区的突发读（前半拍 OKAY，后半拍 SLVERR）。 */
    Q1_TransportMem small_buf;
    CHECK(tx->mem_alloc(ctx, 64, &small_buf) == Q1_OK);
    uint32_t small_phy = (uint32_t)tx->mem_phy_addr(small_buf);
    memset(tx->mem_ptr(small_buf), 0x5A, 64);
    CHECK(tx->mem_sync(ctx, small_buf, 0, 64, Q1_SYNC_TO_DEVICE) == Q1_OK);

    Q1_V4Insn* err_stream = (Q1_V4Insn*)(buf + CMD_OFFSET);
    err_stream[0] = q1_v4_insn_load(0, 0, Q1_V4_LD_VSP, 0, 0, 0, small_phy, 0, 1, 8);
    err_stream[1] = q1_v4_insn_finish();
    CHECK(tx->mem_sync(ctx, mem, CMD_OFFSET, 2 * sizeof(Q1_V4Insn), Q1_SYNC_TO_DEVICE) == Q1_OK);
    write_reg(BASE_LO, 0);
    write_reg(INSN_ADDR, base + CMD_OFFSET);
    write_reg(INSN_COUNT, 2);
    write_reg(CTRL, START);
    CHECK(wait_idle() == ERROR);
    CHECK(read_reg(ERR_CODE) == Q1_V4_ERR_RD_RESP);
    write_reg(CTRL, ERROR);

    /* AXI 写错误：Store 写入已释放的未分配区 (SLVERR) 与越界区 (DECERR)，确认不抢跑报 DONE。 */
    tx->mem_free(ctx, small_buf);
    err_stream[0] = q1_v4_insn_store(0, 0, 0, 0, small_phy, 0, 1, 64);
    err_stream[1] = q1_v4_insn_finish();
    CHECK(tx->mem_sync(ctx, mem, CMD_OFFSET, 2 * sizeof(Q1_V4Insn), Q1_SYNC_TO_DEVICE) == Q1_OK);
    write_reg(CTRL, START);
    CHECK(wait_idle() == ERROR);
    CHECK(read_reg(ERR_CODE) == Q1_V4_ERR_WR_RESP);
    write_reg(CTRL, ERROR);

    err_stream[0] = q1_v4_insn_store(0, 0, 0, 0, 0, 0, 1, 64);
    err_stream[1] = q1_v4_insn_finish();
    CHECK(tx->mem_sync(ctx, mem, CMD_OFFSET, 2 * sizeof(Q1_V4Insn), Q1_SYNC_TO_DEVICE) == Q1_OK);
    write_reg(CTRL, START);
    CHECK(wait_idle() == ERROR);
    CHECK(read_reg(ERR_CODE) == Q1_V4_ERR_WR_RESP);
    write_reg(CTRL, ERROR);

    /* 恢复正常提交验证。 */
    err_stream[0] = q1_v4_insn_finish();
    CHECK(tx->mem_sync(ctx, mem, CMD_OFFSET, sizeof(Q1_V4Insn), Q1_SYNC_TO_DEVICE) == Q1_OK);
    write_reg(INSN_COUNT, 1);
    write_reg(CTRL, START);
    CHECK(wait_idle() == DONE);
    CHECK(read_reg(ERR_CODE) == 0);
    puts("PASS AXI DECERR/SLVERR (fetch, mid-burst load, store) and recovery");

    tx->mem_free(ctx, mem);
    CHECK(tx->close(ctx) == Q1_OK);
    return 0;
}
