/* Qwen3 v4 专用 VPU 程序和分组 Attention。与通用线性层共用 IMEM、SiLU 表。 */
#include "q1-qwen3-kernels.h"
#include "../../../util/q1-fp.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum {
    HD = 128,
    TILE = 64,
    PAGE = 1024,
    /* 权重每列 128 B 码字 + 2 B scale，Wgt Bank 正好容纳 64 列。 */
    TILE_BYTES = TILE * (HD + 2),
    PC_RMS = 48,
    PC_ROPE = 66,
    PC_SOFT = 80
};

#define SEM(a, b) Q1_V4_SEM(Q1_V4_Q_##a, Q1_V4_Q_##b)
#define S(i) Q1_V4_VSRC_S(i)
#define R(op, d, a, b) q1_v4_uop_r(Q1_V4_UOP_##op, d, a, b, 0)
#define MOV(i, src) q1_v4_uop_r(Q1_V4_UOP_SALU, i, 0, Q1_V4_SSRC_##src, Q1_V4_SALU_MOV_B)
#define LD(v, g) q1_v4_uop_vld(v, g, 0, 1)
#define ST(v, g) q1_v4_uop_vst(v, g, 0, 1)
#define LOOP(pc) q1_v4_uop_loop(0, pc, 0)
#define OUTER(pc) q1_v4_uop_loop(1, pc, 0)
#define REWIND(g) q1_v4_uop_agu_ctrl(g, 0)

void qwen3_v4_after_store(Q1_V4CmdBuf* cb) {
    q1_v4_cmd_sync(cb, Q1_V4_Q_STORE, 0, SEM(STORE, LOAD));
    q1_v4_cmd_sync(cb, Q1_V4_Q_LOAD, SEM(LOAD, STORE), 0);
}

void qwen3_v4_after_vpu(Q1_V4CmdBuf* cb) {
    q1_v4_cmd_sync(cb, Q1_V4_Q_VPU, 0, SEM(VPU, LOAD));
    q1_v4_cmd_sync(cb, Q1_V4_Q_LOAD, SEM(LOAD, VPU), 0);
}

Q1_Status qwen3_v4_program(Q1_V4LinearCtx* lin) {
    const uint16_t rms[] = {MOV(0, ZERO),
                            R(VADD, 2, S(0), S(0)),
                            LD(0, 0),
                            R(VFMA, 2, 0, 0),
                            LOOP(PC_RMS + 2),
                            R(VRED_SUM, 0, 2, 0),
                            q1_v4_uop_r(Q1_V4_UOP_SALU, 0, 0, Q1_V4_SSRC_IMM0, Q1_V4_SALU_MUL),
                            q1_v4_uop_r(Q1_V4_UOP_SALU, 0, 0, Q1_V4_SSRC_IMM1, Q1_V4_SALU_ADD),
                            R(SRSQRT, 0, 0, 0),
                            REWIND(0),
                            LD(0, 0),
                            LD(1, 1),
                            R(VMUL, 2, 0, S(0)),
                            R(VMUL, 2, 2, 1),
                            ST(2, 2),
                            LOOP(PC_RMS + 10),
                            OUTER(PC_RMS),
                            q1_v4_uop_halt()};
    /* NeoX 半头旋转。AGU1 为 [cos[64],sin[64]]，同一 token 的所有头共享。 */
    const uint16_t rope[] = {q1_v4_uop_vld(0, 0, 0, 0),
                             q1_v4_uop_vld(1, 0, 1, 1),
                             q1_v4_uop_vld(2, 1, 0, 0),
                             q1_v4_uop_vld(3, 1, 1, 0),
                             R(VMUL, 2, 0, 2),
                             R(VMUL, 0, 0, 3),
                             q1_v4_uop_r(Q1_V4_UOP_VFMA, 2, 1, 3, Q1_V4_VFLG_NEG_A),
                             LD(3, 1),
                             q1_v4_uop_vst(2, 2, 0, 0),
                             R(VFMA, 0, 1, 3),
                             q1_v4_uop_vst(0, 2, 1, 1),
                             LOOP(PC_ROPE),
                             OUTER(PC_ROPE),
                             q1_v4_uop_halt()};
    /* 以 2 为底。AGU0: 分数→exp→概率；AGU1: 尾掩码；AGU2: 临时 logits，
     * 每行末另存两字广播的 (max, 1/sum)，仅跨页时读回。多项式不占用 SiLU PWL。 */
    const uint16_t soft[] = {
        MOV(0, IMM0), MOV(1, IMM1), MOV(2, ONE), q1_v4_uop_vld(0, 0, 0, 0), q1_v4_uop_vld(2, 1, 0, 0),
        R(VFMA, 2, 0, S(0)),
        /* 6: 先缩放和屏蔽，再求最大值 */
        LD(0, 0), LD(1, 1), R(VFMA, 1, 0, S(0)), R(VMAX, 2, 2, 1), ST(1, 2), LOOP(PC_SOFT + 6), R(VRED_MAX, 3, 2, 0),
        R(VSUB, 3, S(2), S(1)), R(VSUB, 2, S(2), S(2)), REWIND(3),
        /* 16: exp2(x-max) */
        LD(0, 2), R(VSUB, 0, 0, S(3)), R(VEXP2_PREP, 0, 0, 0), R(VMUL, 1, 0, 3), R(VADD, 1, 1, S(1)), R(VMUL, 1, 0, 1),
        R(VADD, 1, 1, S(2)), R(VLDEXP, 1, 1, 0), R(VADD, 2, 2, 1), ST(1, 0), LOOP(PC_SOFT + 16), R(VMUL, 0, S(3), S(2)),
        ST(0, 2), R(VRED_SUM, 3, 2, 0), R(SRECIP, 3, 3, 0), R(VMUL, 0, S(3), S(2)), ST(0, 2), REWIND(3),
        /* 34: 原地归一化 */
        q1_v4_uop_vld(0, 0, 0, 0), R(VMUL, 1, 0, S(3)), ST(1, 0), LOOP(PC_SOFT + 34), OUTER(PC_SOFT), q1_v4_uop_halt()};
    _Static_assert(PC_RMS + sizeof rms / 2 <= PC_ROPE && PC_ROPE + sizeof rope / 2 <= PC_SOFT &&
                       PC_SOFT + sizeof soft / 2 <= Q1_V4_IMEM_DEPTH,
                   "Qwen3 IMEM overlap");
    Q1_V4CmdBuf cb;
    q1_v4_cmd_init(&cb);
    q1_v4_cmd_vpu_prog(&cb, 0, 0, PC_RMS, rms, sizeof rms / 2);
    q1_v4_cmd_vpu_prog(&cb, 0, 0, PC_ROPE, rope, sizeof rope / 2);
    q1_v4_cmd_vpu_prog(&cb, 0, 0, PC_SOFT, soft, sizeof soft / 2);
    q1_v4_cmd_finish(&cb);
    Q1_Status st = q1_v4_linear_submit_cmd(lin, &cb, 0, 0, NULL);
    q1_v4_cmd_free(&cb);
    if (st == Q1_OK && lin->dops->perf_reset)
        st = lin->dops->perf_reset(lin->drv);
    return st;
}

static void rms_exec(Q1_V4CmdBuf* cb, uint32_t cols, uint32_t count, float eps) {
    Q1_V4VpuCfg cfg = {.inner_step = {1, 1, 1},
                       .outer_stride = {cols / 8, 0, cols / 8},
                       .imm0 = q1_f32_to_bf16(1.0f / cols),
                       .imm1 = q1_f32_to_bf16(eps)};
    Q1_V4VpuExec ex = {.pc = PC_RMS, .inner_m1 = cols / 8 - 1, .outer_m1 = count - 1};
    ex.agu[1].target = Q1_V4_AGU_VSP1;
    q1_v4_cmd_vpu_cfg(cb, 0, 0, NULL, &cfg);
    q1_v4_cmd_vpu_exec(cb, SEM(VPU, LOAD), 0, &ex);
}

void qwen3_v4_norm(Q1_V4CmdBuf* cb, uint32_t x, uint32_t weight, uint32_t cols, uint32_t rows, float eps, int resident,
                   uint32_t out, uint32_t stride) {
    uint32_t blocks = cols / HD;
    q1_v4_cmd_load_vsp(cb, 0, 0, 1, 0, weight, 0, 1, cols / 8);
    for (uint32_t r = 0; r < rows; r++) {
        q1_v4_cmd_load_vsp(cb, 0, SEM(LOAD, VPU), 0, 0, x + r * cols * 2, 0, 1, cols / 8);
        rms_exec(cb, cols, 1, eps);
        if (resident) {
            q1_v4_emit_quant_g128(cb, 0, 0, 0, blocks, Q1_V4_AGU_ACT, 0, r * blocks * 8, 8);
            qwen3_v4_after_vpu(cb);
        } else {
            q1_v4_emit_quant_g128(cb, 0, SEM(VPU, STORE), 0, blocks, Q1_V4_AGU_VSP2, 0, 0, 9);
            q1_v4_cmd_store(cb, SEM(STORE, VPU), 0, 2, 0, out + r * stride, 0, 1, blocks * 144);
            qwen3_v4_after_store(cb);
        }
    }
}

void qwen3_v4_qk(Q1_V4CmdBuf* cb, uint32_t x, uint32_t weight, uint32_t rope, uint32_t heads, uint32_t rows,
                 float eps) {
    Q1_V4VpuCfg cfg = {.inner_step = {1, 1, 1}, .outer_stride = {16, 0, 16}, .half_offset = {8, 8, 8}};
    Q1_V4VpuExec ex = {.pc = PC_ROPE, .inner_m1 = 7, .outer_m1 = heads - 1};
    ex.agu[1].target = Q1_V4_AGU_VSP2;
    q1_v4_cmd_load_vsp(cb, 0, 0, 1, 0, weight, 0, 1, HD / 8);
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t addr = x + r * heads * HD * 2;
        q1_v4_cmd_load_vsp(cb, 0, 0, 2, 0, rope + r * HD * 2, 0, 1, HD / 8);
        q1_v4_cmd_load_vsp(cb, 0, SEM(LOAD, VPU), 0, 0, addr, 0, 1, heads * HD / 8);
        rms_exec(cb, HD, heads, eps);
        q1_v4_cmd_vpu_cfg(cb, 0, 0, NULL, &cfg);
        q1_v4_cmd_vpu_exec(cb, 0, SEM(VPU, STORE), &ex);
        q1_v4_cmd_store(cb, SEM(STORE, VPU), 0, 0, 0, addr, 0, 1, heads * HD * 2);
        qwen3_v4_after_store(cb);
    }
}

/* KV8 按 [layer][kv_head] 分区：K 时间列条带 (130 B/token)，V 通道列条带
 * (128 B/token)，最后是连续的 V BF16 scale 向量。V 按 token 而非时间块量化：
 * P·V = (P * v_scale) · V_int8。这样追加/截断不需要重算任何历史 scale。 */
enum { UNIT_BYTES = TILE * 2, ZERO_MASK = UNIT_BYTES, INPUT_BASE = ZERO_MASK + PAGE * 2, PART_BYTES = HD * 2 + 32 };

static size_t input_stride(const Q1_LlmConfig* cfg) {
    return cfg->n_heads * 144 + PAGE * 2;
}

void qwen3_v4_attn_free(Qwen3V4Attention* a, Q1_V4LinearCtx* lin) {
    if (a->kv)
        lin->dops->mem_free(a->kv);
    if (a->scratch)
        lin->dops->mem_free(a->scratch);
    q1_v4_cmd_free(&a->cmd);
    memset(a, 0, sizeof *a);
}

Q1_Status qwen3_v4_attn_init(Qwen3V4Attention* a, Q1_V4LinearCtx* lin, const Q1_LlmConfig* cfg,
                             uint32_t first_len, char* error, size_t error_size) {
    if (!first_len || first_len > cfg->max_seq_len)
        return Q1_OK;
    /* KV8 一次分配全部层。先用 64 位计算，防止对齐或转换到设备地址时截断。 */
    uint64_t cap = ((uint64_t)cfg->max_seq_len + HD - 1) / HD * HD;
    uint64_t kv_bytes = cap * 260 * cfg->n_kv_heads * cfg->n_layers;
    if (kv_bytes > UINT32_MAX) {
        snprintf(error, error_size, "KV8 cache exceeds 32-bit DMA address space (%llu bytes)",
                 (unsigned long long)kv_bytes);
        return Q1_ENOMEM;
    }
    a->capacity = (uint32_t)cap;
    a->group_bytes = (size_t)cap * 260;
    a->layer_bytes = a->group_bytes * cfg->n_kv_heads;
    size_t pages = (cap + PAGE - 1) / PAGE;
    size_t scratch =
        INPUT_BASE + cfg->max_batch_len * (input_stride(cfg) + (pages > 1 ? pages * cfg->n_heads * PART_BYTES : 0));
    /* 每个页/头组至多 96 条 Wgt+GEMM，另有两次解交错、Softmax、量化和输出。
     * 预留整个 chunk 的指令空间，避免分配 KV 后再扩容失败。 */
    unsigned splits = cfg->n_kv_heads * ((cfg->n_heads / cfg->n_kv_heads + 2) / 3);
    const char* stage = "command buffer reservation";
    uint64_t bytes = (uint64_t)cfg->max_batch_len * pages * splits * 128 * Q1_V4_INSN_BYTES;
    Q1_Status st = bytes > UINT32_MAX ? Q1_ENOMEM : q1_v4_linear_reserve_cmd(lin, (size_t)bytes);
    if (st == Q1_EINVAL)
        st = Q1_ENOMEM; /* devmem：单请求大于物理池 */
    if (st != Q1_OK)
        goto fail;
    stage = "scratch allocation";
    bytes = scratch;
    st = lin->dops->mem_alloc(lin->drv, scratch, &a->scratch);
    if (st != Q1_OK)
        goto fail;
    stage = "cache allocation";
    bytes = kv_bytes;
    st = lin->dops->mem_alloc(lin->drv, (size_t)kv_bytes, &a->kv);
    if (st != Q1_OK)
        goto fail;
    /* 满页 mask 与 V 的单位权重 scale 常驻一次。未写入的 K/V 必须为有限值。 */
    uint16_t* p = lin->dops->mem_ptr(a->scratch);
    for (unsigned i = 0; i < TILE; i++)
        p[i] = 0x3f80;
    memset(p + TILE, 0, PAGE * 2);
    stage = "scratch sync";
    bytes = INPUT_BASE;
    st = lin->dops->mem_sync(a->scratch, 0, INPUT_BASE, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK)
        goto fail;
    stage = "cache sync";
    bytes = kv_bytes;
    memset(lin->dops->mem_ptr(a->kv), 0, (size_t)kv_bytes);
    st = lin->dops->mem_sync(a->kv, 0, (size_t)kv_bytes, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK)
        goto fail;
    a->first_len = first_len;
    return Q1_OK;
fail:
    snprintf(error, error_size, "KV8 %s failed (%llu bytes, %u layers, context=%u)",
             stage, (unsigned long long)bytes, cfg->n_layers, cfg->max_seq_len);
    qwen3_v4_attn_free(a, lin);
    return st;
}

static Q1_Status append_kv(Qwen3V4Attention* a, Q1_V4LinearCtx* lin, size_t base, uint32_t begin, uint32_t end,
                           const uint16_t* k, const uint16_t* v, uint32_t stride) {
    const Q1_V4ActSpec* spec = q1_v4_act_spec(Q1_ACT_QUANT_Q8_G128);
    uint8_t* p = (uint8_t*)lin->dops->mem_ptr(a->kv) + base;
    size_t vo = (size_t)a->capacity * 130;
    size_t so = (size_t)a->capacity * 258;
    for (uint32_t t = begin; t < end; t++) {
        uint8_t b[144];
        Q1_Status st = q1_v4_pack_act_rows(spec, k + (size_t)(t - begin) * stride, Q1_DTYPE_BF16, 0, b, 0, 1, HD);
        if (st != Q1_OK)
            return st;
        uint8_t* kt = p + (t / TILE) * TILE_BYTES;
        for (unsigned i = 0; i < 8; i++)
            q1_v4_put_wgt_data_word(kt, TILE, i, t % TILE, b + (i + 1) * 16);
        memcpy(kt + TILE * HD + (t % TILE) * 2, b, 2);
        st = q1_v4_pack_act_rows(spec, v + (size_t)(t - begin) * stride, Q1_DTYPE_BF16, 0, b, 0, 1, HD);
        if (st != Q1_OK)
            return st;
        memcpy(p + so + t * 2, b, 2);
        uint8_t* vt = p + vo + (t / HD) * HD * HD;
        for (unsigned j = 0; j < HD; j++)
            vt[(j / TILE) * TILE * HD + ((t % HD) / 16 * TILE + j % TILE) * 16 + t % 16] = b[16 + j];
    }
    /* 只同步新增的 K 列，以及 V 中受影响的 16-token 字，不扫描历史。 */
    for (uint32_t t = begin; t < end;) {
        uint32_t count = TILE - t % TILE;
        if (count > end - t)
            count = end - t;
        size_t kt = base + t / TILE * TILE_BYTES;
        for (unsigned i = 0; i <= 8; i++) {
            size_t step = i == 8 ? 2 : 16;
            Q1_Status st =
                lin->dops->mem_sync(a->kv, kt + i * TILE * 16 + t % TILE * step, count * step, Q1_SYNC_TO_DEVICE);
            if (st != Q1_OK)
                return st;
        }
        t += count;
    }
    for (uint32_t t = begin & ~15u; t < end; t += 16) {
        size_t vt = base + vo + (t / HD) * HD * HD + t % HD * TILE;
        for (unsigned j = 0; j < 2; j++) {
            Q1_Status st = lin->dops->mem_sync(a->kv, vt + j * TILE * HD, TILE * 16, Q1_SYNC_TO_DEVICE);
            if (st != Q1_OK)
                return st;
        }
    }
    return lin->dops->mem_sync(a->kv, base + so + begin * 2, (end - begin) * 2, Q1_SYNC_TO_DEVICE);
}

/* 两段共用 Wgt 乒乓令牌。QK 最后两次 COMP 完成才能预取 PV 的前两个块。 */
static void attention_gemm(Q1_V4CmdBuf* cb, uint32_t data, uint32_t ones, uint32_t heads, uint32_t n, int pv) {
    const Q1_V4WgtSpec* w = q1_v4_wgt_spec_kv8(Q1_V4_WG_128);
    const Q1_V4ActSpec* act = q1_v4_act_spec(Q1_ACT_QUANT_Q8_G128);
    uint32_t tiles = n / TILE;
    for (uint32_t t = 0; t < tiles; t++) {
        uint32_t addr = data + t * (pv ? TILE * HD : TILE_BYTES);
        uint32_t bank = t & 1;
        q1_v4_cmd_load_wgt_data(cb, (pv || t >= 2) ? SEM(LOAD, COMP) : 0, 0, w, bank, 0, addr, 0, 1, TILE * 8);
        q1_v4_cmd_load_wgt_scale(cb, 0, SEM(LOAD, COMP), bank, 0, pv ? ones : addr + TILE * HD, 0, 1, TILE / 8);
        Q1_V4GemmGeom g = {.m = heads,
                           .n = TILE,
                           .k = 1,
                           .wgt_bank = bank,
                           .act_bank = pv,
                           .acc_bank = pv,
                           .k_stride = 1,
                           .act_base = pv ? t / 2 : 0,
                           .row_stride = pv ? n / HD : 1,
                           .acc_base = (pv ? t % 2 : t) * (TILE / 4),
                           .accum = pv && t >= 2};
        uint32_t pop = SEM(COMP, LOAD) | (pv && !t ? SEM(COMP, VPU) : 0);
        uint32_t push = (!pv || t + 2 < tiles ? SEM(COMP, LOAD) : 0) | (t + 1 == tiles ? SEM(COMP, VPU) : 0);
        q1_v4_cmd_gemm(cb, pop, push, w, act, &g);
    }
}

static void unpack_acc(Q1_V4CmdBuf* cb, uint32_t heads, uint32_t n, uint32_t bank, uint32_t push) {
    Q1_V4VpuCfg cfg = {.dual_row = 1, .inner_step = {2, 0, 1}, .outer_stride = {n / 4, 0, n / 4}, .row1_stride = n / 8};
    Q1_V4VpuExec ex = {.pc = Q1_V4_PC_COPY2, .inner_m1 = n / 8 - 1, .outer_m1 = (heads - 1) / 2};
    ex.agu[0].target = Q1_V4_AGU_ACC0 + bank;
    q1_v4_cmd_vpu_cfg(cb, 0, 0, NULL, &cfg);
    q1_v4_cmd_vpu_exec(cb, SEM(VPU, COMP), push, &ex);
}

static void softmax_to_act(Q1_V4CmdBuf* cb, uint32_t heads, uint32_t n) {
    Q1_V4VpuCfg cfg = {.inner_step = {1, 1, 1},
                       .outer_stride = {n / 8, 0, n / 8 + 2},
                       .imm0 = q1_f32_to_bf16(1.44269504f / sqrtf(HD)),
                       .imm1 = q1_f32_to_bf16(0.69314718f)};
    Q1_V4VpuExec ex = {.pc = PC_SOFT, .inner_m1 = n / 8 - 1, .outer_m1 = heads - 1};
    ex.agu[1].target = Q1_V4_AGU_VSP3;
    ex.agu[2].target = Q1_V4_AGU_VSP1;
    q1_v4_cmd_vpu_cfg(cb, 0, 0, NULL, &cfg);
    q1_v4_cmd_vpu_exec(cb, 0, 0, &ex);
    /* 将 V 的逐 token scale 折入 P，量化后直接进入 Act1。 */
    cfg.outer_stride[2] = n / 8;
    ex.pc = Q1_V4_PC_MUL;
    ex.agu[1].target = Q1_V4_AGU_VSP2;
    ex.agu[2].target = Q1_V4_AGU_VSP0;
    q1_v4_cmd_vpu_cfg(cb, 0, 0, NULL, &cfg);
    q1_v4_cmd_vpu_exec(cb, 0, 0, &ex);
    q1_v4_emit_quant_g128(cb, 0, SEM(VPU, COMP), 0, heads * n / HD, Q1_V4_AGU_ACT, 1, 0, 8);
}

static void attention_page(Q1_V4CmdBuf* cb, uint32_t heads, uint32_t n, uint32_t cap, uint32_t kv, uint32_t page,
                           uint32_t q, uint32_t mask, uint32_t ones, uint32_t dst, int partial) {
    q1_v4_cmd_load_act(cb, 0, 0, q1_v4_act_spec(Q1_ACT_QUANT_Q8_G128), 0, 0, q, 0, 1, heads);
    q1_v4_cmd_load_vsp(cb, 0, 0, 3, 0, mask, 0, 1, n / 8);
    q1_v4_cmd_load_vsp(cb, 0, 0, 2, 0, kv + cap * 258 + page * 2, 0, 1, n / 8);
    attention_gemm(cb, kv + page * 130, ones, heads, n, 0);
    unpack_acc(cb, heads, n, 0, 0);
    softmax_to_act(cb, heads, n);
    attention_gemm(cb, kv + cap * 130 + page * HD, ones, heads, n, 1);
    unpack_acc(cb, heads, HD, 1, partial ? SEM(VPU, STORE) : 0);
    if (!partial) {
        q1_v4_emit_quant_g128(cb, 0, SEM(VPU, STORE), 0, heads, Q1_V4_AGU_VSP2, 0, 0, 9);
        q1_v4_cmd_store(cb, SEM(STORE, VPU), 0, 2, 0, dst, 0, 1, heads * 144);
    } else {
        q1_v4_cmd_store(cb, SEM(STORE, VPU), 0, 0, 0, dst, PART_BYTES, heads, HD * 2);
        for (uint32_t h = 0; h < heads; h++)
            q1_v4_cmd_store(cb, 0, 0, 1, h * (n / 8 + 2) + n / 8, dst + h * PART_BYTES + HD * 2, 0, 1, 32);
    }
    qwen3_v4_after_store(cb);
}

/* 跨页时仅回读每头 128 个部分结果和两项标量。归一化权重为
 * 2^(max_i - max_global) / inv_sum_i，而不是对各页结果简单取平均。 */
static Q1_Status merge_pages(const uint8_t* parts, uint32_t pages, uint32_t heads, uint8_t* dst) {
    for (uint32_t h = 0; h < heads; h++) {
        float acc[HD] = {0}, max_log = -INFINITY, sum = 0;
        for (uint32_t i = 0; i < pages; i++) {
            const uint16_t* p = (const uint16_t*)(parts + ((size_t)i * heads + h) * PART_BYTES);
            float mx = q1_bf16_to_f32(p[HD]), inv = q1_bf16_to_f32(p[HD + 8]);
            if (!(inv > 0) || !isfinite(inv) || !isfinite(mx))
                return Q1_EIO;
            float next = fmaxf(max_log, mx);
            float old = exp2f(max_log - next), weight = exp2f(mx - next) / inv;
            for (unsigned j = 0; j < HD; j++)
                acc[j] = acc[j] * old + weight * q1_bf16_to_f32(p[j]);
            sum = sum * old + weight;
            max_log = next;
        }
        for (unsigned j = 0; j < HD; j++)
            acc[j] /= sum;
        Q1_Status st =
            q1_v4_pack_act_rows(q1_v4_act_spec(Q1_ACT_QUANT_Q8_G128), acc, Q1_DTYPE_F32, 0, dst + h * 144, 0, 1, HD);
        if (st != Q1_OK)
            return st;
    }
    return Q1_OK;
}

Q1_Status qwen3_v4_attn_run(Qwen3V4Attention* a, Q1_V4LinearCtx* lin, const Q1_LlmConfig* cfg, uint32_t layer,
                            uint32_t pos, uint32_t rows, const uint16_t* q, const uint16_t* k, const uint16_t* v,
                            Q1_DrvMem ws, size_t out, size_t stride, Q1_Perf* perf) {
    uint32_t heads = cfg->n_heads, groups = cfg->n_kv_heads, g = heads / groups;
    if (!rows || rows > cfg->max_batch_len || pos > cfg->max_seq_len || rows > cfg->max_seq_len - pos ||
        !a->kv || pos + 1 < a->first_len || layer >= cfg->n_layers)
        return Q1_EINVAL;
    uint32_t end = pos + rows, begin = pos + 1 == a->first_len ? 0 : pos;
    const Q1_DrvOps* ops = lin->dops;
    size_t base = layer * a->layer_bytes;
    for (uint32_t j = 0; j < groups; j++) {
        Q1_Status st = append_kv(a, lin, base + j * a->group_bytes, begin, end, k + j * HD, v + j * HD, groups * HD);
        if (st != Q1_OK)
            return st;
    }
    uint32_t scratch = (uint32_t)ops->mem_phy_addr(a->scratch);
    uint8_t* host = ops->mem_ptr(a->scratch);
    uint32_t kv = (uint32_t)(ops->mem_phy_addr(a->kv) + base);
    uint32_t out_addr = (uint32_t)(ops->mem_phy_addr(ws) + out);
    size_t in_step = input_stride(cfg);
    size_t partial_off = INPUT_BASE + rows * in_step;
    size_t partial_size = 0;
    Q1_V4CmdBuf* cb = &a->cmd;
    q1_v4_cmd_reset(cb);
    uint64_t macs = 0;
    for (uint32_t r = 0; r < rows; r++) {
        /* Prefill 每行只能访问自己的前缀，即使 KV 已上传整个 chunk。 */
        uint32_t len = pos + r + 1, last = (len - 1) % PAGE + 1;
        uint32_t input = (uint32_t)(INPUT_BASE + r * in_step);
        Q1_Status st = q1_v4_pack_act_rows(q1_v4_act_spec(Q1_ACT_QUANT_Q8_G128), q + r * heads * HD, Q1_DTYPE_BF16, 0,
                                           host + input, 0, heads, HD);
        if (st != Q1_OK)
            return st;
        uint16_t* mask = (uint16_t*)(host + input + heads * 144);
        for (uint32_t i = 0; i < Q1_ALIGN_UP(last, HD); i++)
            mask[i] = i < last ? 0 : 0xc700; /* -32768，指数下溢为零 */
        for (uint32_t t = 0; t < len; t += PAGE) {
            uint32_t valid = len - t < PAGE ? len - t : PAGE;
            uint32_t n = (uint32_t)Q1_ALIGN_UP(valid, HD);
            uint32_t mask_addr = scratch + (valid == PAGE ? ZERO_MASK : input + heads * 144);
            uint32_t dst =
                len > PAGE ? scratch + (uint32_t)(partial_off + partial_size) : out_addr + (uint32_t)(r * stride);
            for (uint32_t j = 0; j < groups; j++) {
                /* 1024 列时 VSP1 还需保留每行两字统计量，因此一次最多 3 行。 */
                for (uint32_t u = 0; u < g;) {
                    uint32_t m = g - u > 3 ? 3 : g - u, h = j * g + u;
                    attention_page(cb, m, n, a->capacity, kv + (uint32_t)(j * a->group_bytes), t,
                                   scratch + input + h * 144, mask_addr, scratch,
                                   dst + h * (len > PAGE ? PART_BYTES : 144), len > PAGE);
                    u += m;
                }
            }
            if (len > PAGE)
                partial_size += heads * PART_BYTES;
        }
        macs += (uint64_t)2 * heads * HD * len;
    }
    q1_v4_cmd_finish(cb);
    if (cb->err != Q1_OK)
        return cb->err;
    Q1_Status st = ops->mem_sync(a->scratch, INPUT_BASE, rows * in_step, Q1_SYNC_TO_DEVICE);
    if (st != Q1_OK)
        return st;
    st = q1_v4_linear_submit_cmd(lin, cb, 2 * rows * groups, macs, perf);
    if (st != Q1_OK || !partial_size)
        return st;
    st = ops->mem_sync(a->scratch, partial_off, partial_size, Q1_SYNC_FROM_DEVICE);
    if (st != Q1_OK)
        return st;
    for (uint32_t r = 0; r < rows; r++) {
        if (pos + r < PAGE)
            continue;
        uint32_t pages = (pos + r) / PAGE + 1;
        st = merge_pages(host + partial_off, pages, heads, (uint8_t*)ops->mem_ptr(ws) + out + r * stride);
        if (st != Q1_OK)
            return st;
        st = ops->mem_sync(ws, out + r * stride, stride, Q1_SYNC_TO_DEVICE);
        if (st != Q1_OK)
            return st;
        partial_off += (size_t)pages * heads * PART_BYTES;
    }
    return Q1_OK;
}
