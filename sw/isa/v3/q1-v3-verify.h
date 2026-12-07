#ifndef Q1_V3_VERIFY_H
#define Q1_V3_VERIFY_H

/*
 * q1-v3-verify.h —— hw/v3 指令流静态合法性与信号量/队列前进性检查器（SPEC §5.4）。
 *
 * 用于离线校验或编译期自检：
 * 1. 与 q1_fetch_unit.sv 同构的逐条字段合法性检查；
 * 2. 模拟 Load / Compute / Store 三队列与 6 个 8-bit 环形信号量，检测死锁、缺失 push、
 *    信号量溢出 (>255) 与 32 深有界 FIFO 派发阻塞风险。
 */

#include "q1-isa-v3.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int      ok;
    uint32_t fail_index;      /* 出错指令索引（0-based） */
    uint32_t load_count;      /* 派发至 Load FIFO 的指令总数 */
    uint32_t comp_count;      /* 派发至 Compute FIFO 的指令总数 */
    uint32_t store_count;     /* 派发至 Store FIFO 的指令总数（含 FINISH） */
    char     reason[128];
} Q1_V3VerifyResult;

/*
 * 校验单次 LAUNCH 提交的 128-bit 指令流（insns_bytes 须为 insn_count * 16B）。
 * strict_fifo_bound != 0 时额外要求单次提交每个目标队列最多 32 条指令（SPEC §5.4 保守充分条件）。
 * 返回 1 表示通过，0 表示失败（详细原因写入 out_result）。
 */
int q1_v3_verify_stream(const uint8_t* insns_bytes,
                        uint32_t insn_count,
                        int strict_fifo_bound,
                        Q1_V3VerifyResult* out_result);

#ifdef __cplusplus
}
#endif

#endif /* Q1_V3_VERIFY_H */
