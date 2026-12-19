#include "q1-v4-cmd.h"

#include <stdlib.h>
#include <string.h>

static void set_sticky_err(Q1_V4CmdBuf* cb, Q1_Status st) {
    if (cb && cb->err == Q1_OK && st != Q1_OK)
        cb->err = st;
}

void q1_v4_cmd_init(Q1_V4CmdBuf* cb) {
    if (!cb)
        return;
    memset(cb, 0, sizeof *cb);
    cb->active_codebook = Q1_V4_CB_UNKNOWN;
    cb->err             = Q1_OK;
}

void q1_v4_cmd_reset(Q1_V4CmdBuf* cb) {
    if (!cb)
        return;
    cb->count           = 0u;
    cb->q_counts[0]     = 0u;
    cb->q_counts[1]     = 0u;
    cb->q_counts[2]     = 0u;
    cb->q_counts[3]     = 0u;
    cb->active_codebook = Q1_V4_CB_UNKNOWN;
    cb->err             = Q1_OK;
}

void q1_v4_cmd_free(Q1_V4CmdBuf* cb) {
    if (!cb)
        return;
    free(cb->insns);
    memset(cb, 0, sizeof *cb);
    cb->active_codebook = Q1_V4_CB_UNKNOWN;
}

Q1_Status q1_v4_cmd_status(const Q1_V4CmdBuf* cb) {
    return cb ? cb->err : Q1_EINVAL;
}

size_t q1_v4_cmd_bytes(const Q1_V4CmdBuf* cb) {
    return cb ? (size_t)cb->count * sizeof(Q1_V4Insn) : 0u;
}

void q1_v4_cmd_invalidate_codebook(Q1_V4CmdBuf* cb) {
    if (cb)
        cb->active_codebook = Q1_V4_CB_UNKNOWN;
}

void q1_v4_cmd_push_raw(Q1_V4CmdBuf* cb, Q1_V4Insn insn, uint32_t target_q) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (target_q > Q1_V4_Q_STORE) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    if (cb->count == cb->cap) {
        uint32_t new_cap = cb->cap ? (cb->cap * 2u) : 64u;
        Q1_V4Insn* p = realloc(cb->insns, (size_t)new_cap * sizeof(Q1_V4Insn));
        if (!p) {
            set_sticky_err(cb, Q1_ENOMEM);
            return;
        }
        cb->insns = p;
        cb->cap   = new_cap;
    }
    cb->insns[cb->count++] = insn;
    cb->q_counts[target_q]++;
}

static int dma_aligned(uint32_t addr, uint32_t stride) {
    return ((addr & (Q1_V4_DMA_ALIGN - 1u)) == 0u) &&
           ((stride & (Q1_V4_DMA_ALIGN - 1u)) == 0u);
}

void q1_v4_cmd_load_act(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        const Q1_V4ActSpec* a, uint32_t bank, uint32_t blk_offset,
                        uint32_t addr, uint32_t stride, uint32_t rows, uint32_t k_blocks) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (!a || bank > 1u || rows == 0u || k_blocks == 0u ||
        blk_offset >= Q1_V4_ACT_BLOCKS || !dma_aligned(addr, stride)) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb,
                       q1_v4_insn_load(pop_mask, push_mask, Q1_V4_LD_ACT, bank,
                                       a->hw_load_fmt, blk_offset, addr, stride, rows, k_blocks),
                       Q1_V4_Q_LOAD);
}

void q1_v4_cmd_load_wgt_data(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                             const Q1_V4WgtSpec* w, uint32_t bank, uint32_t word_offset,
                             uint32_t addr, uint32_t stride, uint32_t rows, uint32_t words_per_row) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (!w || bank > 1u || rows == 0u || words_per_row == 0u ||
        word_offset >= 4u * Q1_V4_WGT_DATA_WORDS || !dma_aligned(addr, stride)) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb,
                       q1_v4_insn_load(pop_mask, push_mask, Q1_V4_LD_WGT, bank,
                                       w->load_sub_fmt, word_offset, addr, stride, rows, words_per_row),
                       Q1_V4_Q_LOAD);
}

void q1_v4_cmd_load_wgt_scale(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                              uint32_t bank, uint32_t beat_offset,
                              uint32_t addr, uint32_t stride, uint32_t rows, uint32_t beats_per_row) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (bank > 1u || rows == 0u || beats_per_row == 0u ||
        beat_offset >= (Q1_V4_WGT_SCALE_GROUPS / 2u) || !dma_aligned(addr, stride)) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb,
                       q1_v4_insn_load(pop_mask, push_mask, Q1_V4_LD_WGT, bank,
                                       Q1_V4_WGT_SUB_SCALE, beat_offset, addr, stride, rows, beats_per_row),
                       Q1_V4_Q_LOAD);
}

void q1_v4_cmd_load_vsp(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        uint32_t vsp_bank, uint32_t beat_offset,
                        uint32_t addr, uint32_t stride, uint32_t rows, uint32_t beats_per_row) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (vsp_bank > 3u || rows == 0u || beats_per_row == 0u ||
        beat_offset >= Q1_V4_VSP_DEPTH || !dma_aligned(addr, stride)) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb,
                       q1_v4_insn_load(pop_mask, push_mask, Q1_V4_LD_VSP, vsp_bank,
                                       0u, beat_offset, addr, stride, rows, beats_per_row),
                       Q1_V4_Q_LOAD);
}

void q1_v4_cmd_load_pwl(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        uint32_t entry_offset, uint32_t addr, uint32_t entry_count) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (entry_count == 0u || entry_offset >= Q1_V4_PWL_ENTRIES ||
        entry_count > Q1_V4_PWL_ENTRIES - entry_offset || !dma_aligned(addr, 0u)) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb,
                       q1_v4_insn_load(pop_mask, push_mask, Q1_V4_LD_PWL, 0u,
                                       0u, entry_offset, addr, 0u, 1u, entry_count),
                       Q1_V4_Q_LOAD);
}

void q1_v4_cmd_set_codebook(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                            Q1_V4CodebookId cb_id) {
    if (!cb || cb->err != Q1_OK)
        return;
    Q1_V4Insn insn = q1_v4_codebook_insn(cb_id, pop_mask, push_mask);
    if (insn.lo == 0u && insn.hi == 0u) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb, insn, Q1_V4_Q_COMP);
    if (cb->err == Q1_OK)
        cb->active_codebook = cb_id;
}

void q1_v4_cmd_gemm(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                    const Q1_V4WgtSpec* w, const Q1_V4ActSpec* a,
                    const Q1_V4GemmGeom* geom) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (!geom || !q1_v4_combo_valid(w, a)) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    if (geom->act_bank > 1u || geom->wgt_bank > 1u || geom->acc_bank > 1u ||
        geom->m == 0u || geom->n == 0u || (geom->n % 4u) != 0u || geom->k == 0u ||
        (geom->decode_1d && geom->m != 1u)) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }

    if (w->codebook != Q1_V4_CB_NONE && cb->active_codebook != w->codebook) {
        q1_v4_cmd_set_codebook(cb, 0u, 0u, w->codebook);
        if (cb->err != Q1_OK)
            return;
    }

    Q1_V4GemmParams gp;
    gp.act_bank       = geom->act_bank;
    gp.wgt_bank       = geom->wgt_bank;
    gp.acc_bank       = geom->acc_bank;
    gp.fmt            = w->hw_fmt;
    gp.act_g64        = a->hw_act_g64;
    gp.decode_1d      = geom->decode_1d;
    gp.accum          = geom->accum;
    gp.scale_bf16     = w->scale_bf16;
    gp.acc_base       = geom->acc_base;
    gp.w_grp          = w->hw_grp;
    gp.m              = geom->m;
    gp.n              = geom->n;
    gp.k              = geom->k;
    gp.k_stride       = geom->k_stride;
    gp.row_stride     = geom->row_stride;
    gp.act_base       = geom->act_base;
    gp.wgt_base       = geom->wgt_base;
    gp.wgt_scale_base = geom->wgt_scale_base;

    q1_v4_cmd_push_raw(cb, q1_v4_insn_gemm(pop_mask, push_mask, &gp), Q1_V4_Q_COMP);
}

void q1_v4_cmd_vpu_prog(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        uint32_t pc_base, const uint16_t* uops, uint32_t n_uops) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (!uops || n_uops == 0u || pc_base >= Q1_V4_IMEM_DEPTH ||
        n_uops > Q1_V4_IMEM_DEPTH - pc_base) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    uint32_t pos = 0u;
    while (pos < n_uops && cb->err == Q1_OK) {
        uint32_t chunk = n_uops - pos;
        if (chunk > 6u)
            chunk = 6u;
        uint32_t p_pop  = (pos == 0u) ? pop_mask : 0u;
        uint32_t p_push = (pos + chunk == n_uops) ? push_mask : 0u;
        q1_v4_cmd_push_raw(cb,
                           q1_v4_insn_vpu_prog(p_pop, p_push, pc_base + pos, chunk, uops + pos),
                           Q1_V4_Q_VPU);
        pos += chunk;
    }
}

void q1_v4_cmd_vpu_cfg(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                       const Q1_V4ActSpec* out_act, const Q1_V4VpuCfg* cfg) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (!cfg) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    Q1_V4VpuCfg eff = *cfg;
    if (out_act)
        eff.g64 = out_act->hw_act_g64;
    q1_v4_cmd_push_raw(cb, q1_v4_insn_vpu_cfg(pop_mask, push_mask, &eff), Q1_V4_Q_VPU);
}

void q1_v4_cmd_vpu_exec(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                        const Q1_V4VpuExec* exec) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (!exec) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb, q1_v4_insn_vpu_exec(pop_mask, push_mask, exec), Q1_V4_Q_VPU);
}

void q1_v4_cmd_store(Q1_V4CmdBuf* cb, uint32_t pop_mask, uint32_t push_mask,
                     uint32_t vsp_bank, uint32_t vsp_offset,
                     uint32_t addr, uint32_t stride, uint32_t rows, uint32_t byte_count) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (vsp_bank > 3u || vsp_offset >= Q1_V4_VSP_DEPTH ||
        rows == 0u || byte_count == 0u || !dma_aligned(addr, stride)) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb,
                       q1_v4_insn_store(pop_mask, push_mask, vsp_bank, vsp_offset,
                                        addr, stride, rows, byte_count),
                       Q1_V4_Q_STORE);
}

void q1_v4_cmd_sync(Q1_V4CmdBuf* cb, uint32_t queue, uint32_t pop_mask, uint32_t push_mask) {
    if (!cb || cb->err != Q1_OK)
        return;
    if (queue > Q1_V4_Q_STORE) {
        set_sticky_err(cb, Q1_EINVAL);
        return;
    }
    q1_v4_cmd_push_raw(cb, q1_v4_insn_sync(queue, pop_mask, push_mask), queue);
}

void q1_v4_cmd_finish(Q1_V4CmdBuf* cb) {
    if (!cb || cb->err != Q1_OK)
        return;
    q1_v4_cmd_push_raw(cb, q1_v4_insn_finish(), Q1_V4_Q_STORE);
}
