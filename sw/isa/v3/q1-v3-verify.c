#include "q1-v3-verify.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int set_fail(Q1_V3VerifyResult* r, uint32_t idx, const char* msg) {
    if (r) {
        r->ok         = 0;
        r->fail_index = idx;
        snprintf(r->reason, sizeof r->reason, "%s", msg);
    }
    return 0;
}

static int check_insn_static(Q1_V3Insn insn, int is_last, int* out_queue) {
    uint64_t lo = insn.lo;
    uint64_t hi = insn.hi;
    uint32_t op = (uint32_t)(lo & 0x0Full);

    if (is_last) {
        if (op != Q1_V3_OP_FINISH)
            return 0;
        if ((lo >> 8) != 0ull || hi != 0ull)
            return 0;
        if (((lo >> 5) & 0x7ull) != 0ull)
            return 0;
        *out_queue = (int)Q1_V3_QUEUE_STORE;
        return 1;
    } else if (op == Q1_V3_OP_FINISH) {
        return 0;
    }

    switch (op) {
    case Q1_V3_OP_LOAD: {
        uint32_t dst_target  = (uint32_t)((lo >> 8)  & 0x07u);
        uint32_t src_fmt     = (uint32_t)((lo >> 12) & 0x03u);
        uint32_t rsvd0       = (uint32_t)((lo >> 14) & 0x03u);
        uint32_t sram_slot   = (uint32_t)((lo >> 16) & 0xFFu);
        uint32_t cnt_outer   = (uint32_t)((lo >> 24) & 0xFFu);
        uint32_t cnt_inner   = (uint32_t)((lo >> 32) & 0xFFFFu);
        uint32_t act_stride  = (uint32_t)((lo >> 48) & 0xFFu);
        uint32_t rsvd1       = (uint32_t)((lo >> 56) & 0xFFu);
        uint32_t dram_addr   = (uint32_t)(hi & 0xFFFFFFFFu);
        uint32_t dram_stride = (uint32_t)(hi >> 32);

        if (rsvd0 != 0 || rsvd1 != 0) return 0;
        if ((dram_addr & 7u) != 0 || (dram_stride & 7u) != 0) return 0;

        switch (dst_target) {
        case Q1_V3_DST_WGT:
            if (src_fmt != 0 || sram_slot > 3u || cnt_outer < 1u || cnt_outer > 4u ||
                sram_slot + cnt_outer > 4u || cnt_inner < 1u || cnt_inner > 128u ||
                act_stride != 0)
                return 0;
            break;
        case Q1_V3_DST_ACT: {
            if (src_fmt > 2u || sram_slot > 127u || cnt_outer < 1u || cnt_outer > 32u ||
                cnt_inner < 1u || cnt_inner > 128u || act_stride > 127u)
                return 0;
            uint32_t max_idx = sram_slot + (cnt_inner - 1u) * act_stride + (cnt_outer - 1u);
            if (max_idx > 127u)
                return 0;
            break;
        }
        case Q1_V3_DST_AUX_MAT:
            if (src_fmt != 0 || sram_slot != 0 || act_stride != 0 ||
                cnt_outer < 1u || cnt_outer > 32u || cnt_inner < 1u || cnt_inner > 128u)
                return 0;
            break;
        case Q1_V3_DST_AUX_SCALE_BIAS:
            if (src_fmt > 1u || sram_slot != 0 || act_stride != 0 ||
                cnt_outer != 1u || cnt_inner < 1u || cnt_inner > 128u)
                return 0;
            break;
        case Q1_V3_DST_PWL_LUT:
            if (src_fmt != 0 || sram_slot != 0 || act_stride != 0 ||
                cnt_outer != 1u || cnt_inner != 66u)
                return 0;
            break;
        default:
            return 0;
        }
        *out_queue = (int)Q1_V3_QUEUE_LOAD;
        return 1;
    }

    case Q1_V3_OP_GEMM: {
        uint32_t k_groups    = (uint32_t)((lo >> 12) & 0x0Fu);
        uint32_t rows_m      = (uint32_t)((lo >> 16) & 0xFFu);
        uint32_t cols_n      = (uint32_t)((lo >> 24) & 0xFFu);
        uint32_t act_base    = (uint32_t)((lo >> 32) & 0xFFu);
        uint32_t act_stride  = (uint32_t)((lo >> 40) & 0xFFu);
        uint32_t wgt_base    = (uint32_t)((lo >> 48) & 0x03u);

        if ((lo >> 50) != 0ull || hi != 0ull) return 0;
        if (k_groups < 1u || k_groups > 4u || rows_m < 1u || rows_m > 32u ||
            cols_n < 1u || cols_n > 128u || act_base > 127u || act_stride > 127u)
            return 0;
        if (wgt_base + k_groups > 4u)
            return 0;
        uint32_t max_idx = act_base + (k_groups - 1u) * act_stride + (rows_m - 1u);
        if (max_idx > 127u)
            return 0;
        *out_queue = (int)Q1_V3_QUEUE_COMPUTE;
        return 1;
    }

    case Q1_V3_OP_STORE: {
        uint32_t act_mode    = (uint32_t)((lo >> 12) & 0x03u);
        uint32_t fuse_mode   = (uint32_t)((lo >> 14) & 0x03u);
        uint32_t out_fmt     = (uint32_t)((lo >> 16) & 0x01u);
        uint32_t rsvd0       = (uint32_t)((lo >> 17) & 0x7Fu);
        uint32_t rows_m      = (uint32_t)((lo >> 24) & 0xFFu);
        uint32_t cols_n      = (uint32_t)((lo >> 32) & 0xFFFFu);
        uint32_t rsvd1       = (uint32_t)((lo >> 48) & 0xFFFFu);
        uint32_t dram_addr   = (uint32_t)(hi & 0xFFFFFFFFu);
        uint32_t dram_stride = (uint32_t)(hi >> 32);

        if (rsvd0 != 0 || rsvd1 != 0) return 0;
        if (act_mode > 2u || fuse_mode > 2u || rows_m < 1u || rows_m > 32u ||
            cols_n < 1u || cols_n > 128u)
            return 0;
        if (out_fmt && cols_n != 128u)
            return 0;
        if ((dram_addr & 7u) != 0 || (dram_stride & 7u) != 0)
            return 0;
        *out_queue = (int)Q1_V3_QUEUE_STORE;
        return 1;
    }

    case Q1_V3_OP_SYNC: {
        uint32_t target_q = (uint32_t)((lo >> 8) & 0x03u);
        if (target_q > 2u || (lo >> 10) != 0ull || hi != 0ull)
            return 0;
        *out_queue = (int)target_q;
        return 1;
    }

    default:
        return 0;
    }
}

/*
 * 6 个环形信号量索引：
 *   0: L->C (Load.push_next / Comp.pop_prev)
 *   1: C->L (Comp.push_prev / Load.pop_next)
 *   2: C->S (Comp.push_next / Store.pop_prev)
 *   3: S->C (Store.push_prev / Comp.pop_next)
 *   4: S->L (Store.push_next / Load.pop_prev)
 *   5: L->S (Load.push_prev / Store.pop_next)
 */
static const int k_pop_prev_sem[3]  = { 4, 0, 2 };
static const int k_pop_next_sem[3]  = { 1, 3, 5 };
static const int k_push_prev_sem[3] = { 5, 1, 3 };
static const int k_push_next_sem[3] = { 0, 2, 4 };

int q1_v3_verify_stream(const uint8_t* insns_bytes,
                        uint32_t insn_count,
                        int strict_fifo_bound,
                        Q1_V3VerifyResult* out_result) {
    if (out_result)
        memset(out_result, 0, sizeof *out_result);

    if (!insns_bytes || insn_count == 0)
        return set_fail(out_result, 0, "empty instruction stream");

    uint32_t* q_idx[3]  = { NULL, NULL, NULL };
    uint32_t  q_len[3]  = { 0, 0, 0 };
    uint32_t  q_head[3] = { 0, 0, 0 };
    uint8_t*  deps      = malloc(insn_count);
    int*      queues    = malloc(insn_count * sizeof(int));
    if (!deps || !queues) {
        free(deps);
        free(queues);
        return set_fail(out_result, 0, "out of memory in verifier");
    }

    for (uint32_t i = 0; i < insn_count; i++) {
        Q1_V3Insn insn = q1_v3_read_insn_le(insns_bytes + (size_t)i * Q1_V3_INSN_BYTES);
        int q = -1;
        if (!check_insn_static(insn, i + 1u == insn_count, &q)) {
            free(deps);
            free(queues);
            return set_fail(out_result, i, "illegal instruction field or placement");
        }
        deps[i]   = (uint8_t)((insn.lo >> 4) & 0x0Fu);
        queues[i] = q;
        q_len[q]++;
    }

    if (out_result) {
        out_result->load_count  = q_len[Q1_V3_QUEUE_LOAD];
        out_result->comp_count  = q_len[Q1_V3_QUEUE_COMPUTE];
        out_result->store_count = q_len[Q1_V3_QUEUE_STORE];
    }

    if (strict_fifo_bound) {
        for (int q = 0; q < 3; q++) {
            if (q_len[q] > Q1_V3_FIFO_DEPTH) {
                free(deps);
                free(queues);
                return set_fail(out_result, 0, "target FIFO count exceeds 32-entry conservative bound");
            }
        }
    }

    for (int q = 0; q < 3; q++) {
        if (q_len[q] > 0) {
            q_idx[q] = malloc(q_len[q] * sizeof(uint32_t));
            if (!q_idx[q]) {
                for (int j = 0; j < q; j++) free(q_idx[j]);
                free(deps);
                free(queues);
                return set_fail(out_result, 0, "out of memory in verifier");
            }
        }
    }

    uint32_t pos[3] = { 0, 0, 0 };
    for (uint32_t i = 0; i < insn_count; i++) {
        int q = queues[i];
        q_idx[q][pos[q]++] = i;
    }

    /* 模拟全局取指进入 32 深有界 FIFO + 信号量放行，验证无死锁且不溢出 255。 */
    uint32_t fetch_pc = 0;
    uint32_t fifo_occ[3] = { 0, 0, 0 };
    uint32_t sem[6] = { 0, 0, 0, 0, 0, 0 };
    uint32_t retired = 0;

    while (retired < insn_count) {
        /* 尽可能按全局取指顺序派发到未满 FIFO */
        while (fetch_pc < insn_count) {
            int fq = queues[fetch_pc];
            if (fifo_occ[fq] >= Q1_V3_FIFO_DEPTH)
                break;
            fifo_occ[fq]++;
            fetch_pc++;
        }

        int progressed = 0;
        for (int q = 0; q < 3; q++) {
            if (fifo_occ[q] == 0)
                continue;
            uint32_t idx = q_idx[q][q_head[q]];
            uint8_t d = deps[idx];
            int need_prev = (d & Q1_V3_DEP_POP_PREV) != 0;
            int need_next = (d & Q1_V3_DEP_POP_NEXT) != 0;

            /* OP_FINISH 还需等前序所有队列排空且取指完成 */
            if (idx + 1u == insn_count) {
                if (fetch_pc < insn_count ||
                    q_head[Q1_V3_QUEUE_LOAD] < q_len[Q1_V3_QUEUE_LOAD] ||
                    q_head[Q1_V3_QUEUE_COMPUTE] < q_len[Q1_V3_QUEUE_COMPUTE])
                    continue;
            }

            if (need_prev && sem[k_pop_prev_sem[q]] == 0)
                continue;
            if (need_next && sem[k_pop_next_sem[q]] == 0)
                continue;

            if (need_prev) sem[k_pop_prev_sem[q]]--;
            if (need_next) sem[k_pop_next_sem[q]]--;

            if (d & Q1_V3_DEP_PUSH_PREV) {
                if (sem[k_push_prev_sem[q]] >= 255u) {
                    for (int j = 0; j < 3; j++) free(q_idx[j]);
                    free(deps);
                    free(queues);
                    return set_fail(out_result, idx, "semaphore overflow (>255)");
                }
                sem[k_push_prev_sem[q]]++;
            }
            if (d & Q1_V3_DEP_PUSH_NEXT) {
                if (sem[k_push_next_sem[q]] >= 255u) {
                    for (int j = 0; j < 3; j++) free(q_idx[j]);
                    free(deps);
                    free(queues);
                    return set_fail(out_result, idx, "semaphore overflow (>255)");
                }
                sem[k_push_next_sem[q]]++;
            }

            q_head[q]++;
            fifo_occ[q]--;
            retired++;
            progressed = 1;
        }

        if (!progressed) {
            uint32_t stuck = (fetch_pc < insn_count) ? fetch_pc : insn_count - 1u;
            for (int j = 0; j < 3; j++) free(q_idx[j]);
            free(deps);
            free(queues);
            return set_fail(out_result, stuck, "deadlock or bounded-FIFO stall detected");
        }
    }

    for (int j = 0; j < 3; j++) free(q_idx[j]);
    free(deps);
    free(queues);
    if (out_result) {
        out_result->ok = 1;
        snprintf(out_result->reason, sizeof out_result->reason, "ok");
    }
    return 1;
}
