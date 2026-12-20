`default_nettype none

/*
============================================================================
q1_pkg (Q1-NPU v4 全核公共数据类型、指令结构与模块间接口线束包)
----------------------------------------------------------------------------
包职责与统一约定：
- 集中定义 Q1-NPU v4 各子系统间的标准数据类型与单向打包结构体（每个结构仅含
  单一方向信号，packed 数组下标 0 位于最低位）：
  1. 基础数值类型：beat_t (128b)、bf16_t (16b)、ufp24_t (1s+8e+15m, RTZ/FTZ)、
     vec_t (8×uFP24)、tile_t (4×4 uFP24)；
  2. 指令与控制状态：queue_e / opcode_e / insn_t（仅 insn_t 对应外部 128b
     宏指令编码）、launch_t、engine_status_t、core_status_t（所有错误信号
     均持平至复位，取指等外部读通过 1-bit fetch_wait_dma 上报）；
  3. Core <-> DMA 128-bit 顺序流式接口：dma_cmd_t / rd_req_t / rd_rsp_t /
     wr_req_t / wr_rsp_t / dma_status_t；
  4. 片上 1RW 存储接口：wgt_wr_t / wgt_rd_t / wgt_data_t / wgt_scale_t、
     act_scale_t / act_wr_t / act_rd_t、acc_port_t / acc_rd_t、VSP_DEPTH (512)
     与 vsp_rd_t / vsp_wr_t、pwl_wr_t；
  5. Compute 内部接口：weight_e（合并 4-bit 为单一 W_4B，单一 W_I8 覆盖 W8 与
     KV-Cache A8）、wgrp_e（G128 / G64 / G32）、codebook_t、dot_step_t（携带
     lane_mask 半路掩码与 scale_bf16）、act_slice_t / trits_t /
     weight_slice_t / acc_tag_t；
  6. VPU 内部接口：uop_t (16b)、vmem_e / vmem_op_e / vmem_req_t（VM_ACC 使用
     9-bit 宏对号 {acc_addr[7:0], pair_sel}，单路 VSP 读无 src 字段）。
============================================================================
*/
package q1_pkg;
    typedef logic [127:0] beat_t;
    typedef logic [15:0]  bf16_t;
    typedef logic [23:0]  ufp24_t;  // sign / exp[7:0] / frac[14:0]，RTZ、FTZ
    typedef ufp24_t [7:0] vec_t;
    typedef ufp24_t [3:0][3:0] tile_t; // [行][列]

    // 指令流与引擎。掩码按队列编号从小到大跳过自身。
    typedef enum logic [1:0] {
        Q_LOAD = 0, Q_COMP = 1, Q_VPU = 2, Q_STORE = 3
    } queue_e;

    typedef enum logic [3:0] {
        OP_LOAD         = 4'h1, OP_GEMM     = 4'h2, OP_SET_CODEBOOK = 4'h3,
        OP_VPU_PROG     = 4'h4, OP_VPU_CFG  = 4'h5, OP_VPU_EXEC     = 4'h6,
        OP_STORE        = 4'h7, OP_SYNC     = 4'h8, OP_FINISH       = 4'hf
    } opcode_e;

    typedef struct packed {
        logic [117:0] payload;  // [127:10]，PROG / SET_CODEBOOK 的立即数在 [127:32]
        logic [2:0]   push_mask;
        logic [2:0]   pop_mask;
        opcode_e      opcode;
    } insn_t;

    typedef struct packed {
        logic [31:0] addr;      // 相对 data_base_addr 的字节偏移
        logic [31:0] count;     // 含末尾 FINISH 的指令条数
    } launch_t;

    typedef struct packed {
        logic       busy;       // 含已接收、尚未退休的全部工作
        logic       retire;     // 每拍至多一条，允许连续
        logic [2:0] push_mask;  // 仅 retire 有效时采样
        logic       fault;      // 本引擎指令或执行异常
        logic       active;     // 有效工作拍
        logic       wait_dma;
    } engine_status_t;

    typedef struct packed {
        logic       busy;
        logic       done;       // 成功脉冲，含全局 FINISH
        logic       decode_err; // 以下错误信号均持平至复位
        logic       sem_overflow;
        logic [3:0] engine_fault;
        logic [3:0] retire;     // 各向量均按 queue_e 索引，FINISH 单独由 done 计数
        logic [3:0] engine_busy;
        logic [3:0] active;
        logic [3:0] wait_sem;
        logic [3:0] wait_dma;
        logic       fetch_wait_dma; // Fetch 引擎等待外部读返回拍
    } core_status_t;

    // Core → DMA 请求与 DMA → Core 返回。命令、数据独立握手。
    // 地址为相对字节偏移，beats 是 16 B 拍数 (1..65535)，last 标记整条命令末拍。
    typedef struct packed {
        logic        valid;
        logic [31:0] addr;
        logic [15:0] beats;
    } dma_cmd_t;

    typedef struct packed {
        dma_cmd_t cmd;
        logic     data_ready;
    } rd_req_t;

    typedef struct packed {
        logic  cmd_ready;
        logic  data_valid;
        beat_t data;
        logic  last;
    } rd_rsp_t;

    typedef struct packed {
        dma_cmd_t    cmd;
        logic        data_valid;
        beat_t       data;
        logic [15:0] strb;
        logic        last;
    } wr_req_t;

    typedef struct packed {
        logic cmd_ready;
        logic data_ready;
        logic done;            // 每条写命令全部 B 成功后一个脉冲，无反压
    } wr_rsp_t;

    typedef struct packed {
        logic busy;
        logic rd_err;
        logic wr_err;
    } dma_status_t;

    // 片上 1RW 存储。en 在上升沿采样，地址按本口的物理字计。
    typedef beat_t [3:0]      wgt_data_t;   // 4 列 × 128b 权重码字
    typedef logic [3:0][15:0] wgt_scale_t;  // 4 列 × 16b 权重缩放因子
    typedef struct packed {
        logic       bank;
        logic       data_en;
        logic [1:0] col;
        logic [6:0] data_addr;
        beat_t      data;
        logic       data_en1;   // 第二列并行写使能（TQ1 紧凑解包偶发双写，col1 恒不等于 col）
        logic [1:0] col1;
        logic [6:0] data_addr1;
        beat_t      data1;
        logic       scale_en;
        logic [5:0] scale_addr; // 64 × 128b（每字含相邻两组 4 列 scale）
        beat_t      scale_data;
    } wgt_wr_t;
    typedef struct packed {
        logic       bank;
        logic       data_en;
        logic [6:0] data_addr;
        logic       scale_en;
        logic [6:0] scale_addr; // 0..127 按 64b 组寻址，内部 [6:1] 选字、[0] 选半字
    } wgt_rd_t;

    typedef struct packed {
        logic        dequant_en;
        bf16_t [1:0] scale;     // G128 使用槽 0，G64 按 K 顺序使用槽 0/1
    } act_scale_t;
    typedef struct packed {
        logic       bank;
        logic       data_en;
        logic [9:0] data_addr;
        beat_t      data;
        logic       scale_en;
        logic [6:0] scale_addr;
        act_scale_t meta;
    } act_wr_t;
    typedef struct packed {
        logic       bank;
        logic       data_en;
        logic [9:0] data_addr;
        logic       scale_en;
        logic [6:0] scale_addr;
    } act_rd_t;

    typedef struct packed {
        logic       bank;
        logic [3:0] en;         // 每位选一颗 96b 宏
        logic       we;
        logic [7:0] addr;
        tile_t      data;       // [宏][列]，Decode 只使能目标宏
    } acc_port_t;
    typedef struct packed {
        logic       en;
        logic       bank;
        logic       pair_sel;   // 0 选宏 0/1，1 选宏 2/3
        logic [7:0] addr;
    } acc_rd_t;

    localparam int unsigned VSP_DEPTH = 512; // 每 Bank 256 或 512 字
    typedef logic [$clog2(VSP_DEPTH)-1:0] vsp_addr_t;
    typedef struct packed {
        logic       en;
        logic [1:0] bank;
        vsp_addr_t  addr;
    } vsp_rd_t;
    typedef struct packed {
        logic       en;
        logic [1:0] bank;
        vsp_addr_t  addr;
        beat_t      data;
    } vsp_wr_t;
    typedef struct packed {
        logic       en;
        logic [7:0] addr;       // 表内 16 B 字偏移，表项布局待定
        beat_t      data;
    } pwl_wr_t;

    // Compute 内部。格式枚举只描述译码路径，不指定 GEMM 的外部位域。
    typedef enum logic [2:0] {
        W_Q1 = 3'd0, W_TQ1 = 3'd1, W_W2 = 3'd2, W_4B = 3'd3, W_I8 = 3'd4
    } weight_e;
    typedef enum logic [1:0] {
        WG_128 = 2'd0, WG_64 = 2'd1, WG_32 = 2'd2
    } wgrp_e;
    typedef struct packed {
        logic [2:0][31:0] lut; // 每轮两张 16 项位表，正负互斥
        logic [1:0]       passes;
        logic             radix3;
        logic signed [3:0] exp_bias;
    } codebook_t;
    typedef struct packed {
        weight_e    fmt;
        logic [2:0] step;       // 本次归约内的执行序号，从 0 递增
        logic       last;
        logic [1:0] lane_mask;  // bit0 使能低 32 路，bit1 使能高 32 路（W_4B G32 半路兼容）
        logic       scale_bf16; // 权重 scale 格式：0=FP16，1=BF16/E8M0（由 OP_GEMM 提供）
    } dot_step_t;
    typedef logic [63:0][7:0] act_slice_t;
    typedef logic [63:0][1:0] trits_t; // 00=0，01=+1，10=-1
    typedef struct packed {
        logic [511:0] codes;    // 本列当前 K64 窗口码字，按格式紧排，低位起
        logic [15:0]  scale;    // 本列单路权重 scale（无 split32）
    } weight_slice_t;
    typedef struct packed {
        logic       bank;
        logic [7:0] addr;
        logic [3:0] mask;       // 物理宏使能
        logic       decode_1d;  // 将阵列第 0 行送到 mask 指定的单宏
        logic       accum;      // 0 覆盖，1 读加写
    } acc_tag_t;

    // VPU 内部。微操作保持 16 位，子字段见 ENCODING.md 的「16 位微指令」。
    typedef logic [15:0] uop_t;
    typedef enum logic [1:0] {
        VM_ACC, VM_VSP, VM_ACT
    } vmem_e;
    typedef enum logic [1:0] {
        VLD_DATA, VST_BF16, VST_Q8, VST_SCALE
    } vmem_op_e;                // 访存端内部动作，非新增微指令
    typedef struct packed {
        vmem_op_e    op;
        vmem_e       target;
        logic [1:0]  bank;
        logic [9:0]  addr;      // Acc 9b 宏对号 {acc_addr[7:0],pair_sel}，VSP/Act 数据字地址
        logic [1:0]  reg_id;    // VLD 返回目标
    } vmem_req_t;

    // 指令 payload 的首版视图。位号与软件约定见 ENCODING.md。
    typedef enum logic [1:0] {LD_WGT, LD_ACT, LD_VSP, LD_PWL} load_target_e;
    typedef struct packed {
        logic [15:0] count, rows;
        logic [31:0] stride, addr;
        logic [5:0] reserved;
        logic [9:0] offset;
        logic [1:0] fmt, bank;
        load_target_e target;
    } transfer_t;

    typedef struct packed {
        logic [26:0] reserved;
        logic [6:0] wgt_scale_base;
        logic [6:0] wgt_base, act_base;
        logic [7:0] row_stride, k_stride, k;
        logic [15:0] n;
        logic [7:0] m;
        wgrp_e      w_grp;
        logic [9:0] acc_base;
        logic scale_bf16, accum, decode_1d, act_g64;
        weight_e fmt;
        logic acc_bank, wgt_bank, act_bank;
    } gemm_t;
    typedef struct packed {
        logic [2:0] target; // 0..3 VSP, 4..5 Acc, 6 Act
        logic [1:0] fmt;
        logic [9:0] base;
    } agu_desc_t;
    typedef struct packed {
        logic [31:0] reserved;
        logic override_imm;
        bf16_t imm;
        agu_desc_t [2:0] agu;
        logic [8:0] inner_m1;
        logic [7:0] outer_m1;
        logic [6:0] pc;
    } exec_t;
    typedef struct packed {
        logic [6:0] reserved;
        bf16_t imm1, imm0;
        logic [9:0] row1_stride;
        logic [2:0][7:0] half_offset;
        logic [2:0][3:0] inner_step;
        logic [2:0][9:0] outer_stride;
        logic act_bank, g64, dual_row;
    } vcfg_t;
    typedef enum logic [4:0] {
        VADD, VSUB, VMUL, VFMA, VMAX, VMIN, VABS, VRELU,
        VPWL, VEXP2_PREP, VLDEXP, VQUANT_ST, VRED_SUM, VRED_MAX,
        SALU, SRSQRT, SRECIP, VLD, VST, AGU_CTRL, LOOP, HALT
    } uopcode_e;

    // 从发射握手到写回有效的固定拍数。归约和 SFU 独占算术流水线。
    localparam int VPU_ALU_LATENCY = 4;
    localparam int VPU_LD_LATENCY = 2;

    // 有限数、向零截断、下溢清零。指数传入时已含 127 偏置。
    localparam ufp24_t FP_ONE = 24'h3f8000;
    function automatic ufp24_t fp_pack(input logic sign, input logic signed [10:0] exp,
                                      input logic [14:0] fraction);
        if (exp <= 0) return '0;
        if (exp >= 255) return {sign, 8'hfe, 15'h7fff};
        return {sign, exp[7:0], fraction};
    endfunction
    function automatic ufp24_t from_bf16(input bf16_t value);
        return fp_pack(value[15], 11'(value[14:7]), {value[6:0],8'b0});
    endfunction
    function automatic logic fp_less(input ufp24_t a, b);
        if (a[23] != b[23]) return a[23];
        return a[23] ? a[22:0] > b[22:0] : a[22:0] < b[22:0];
    endfunction
    function automatic ufp24_t fp_shift(input ufp24_t x, input logic signed [10:0] amount);
        if (x[22:15] == 0) return 0;
        return fp_pack(x[23],$signed({3'b0,x[22:15]}) + amount,x[14:0]);
    endfunction
    // 加法分三段，减法时将移出的非零尾数压入 sticky，避免向零截断偏一。
    typedef struct packed {
        logic sign, sub;
        logic [7:0] exp;
        logic [17:0] large_m, small_m;
    } aligned_t;
    typedef struct packed {
        logic sign;
        logic [7:0] exp;
        logic [18:0] mag;
    } sum_t;
    function automatic aligned_t fp_align(input ufp24_t a, b);
        ufp24_t x, y;
        logic [7:0] diff;
        logic [33:0] shifted;
        {x,y} = a[22:0] >= b[22:0] ? {a,b} : {b,a};
        diff = x[22:15] - y[22:15];
        shifted = y[22:15] == 0 ? 0 : {1'b1,y[14:0],18'b0} >> (diff > 17 ? 17 : diff);
        return {x[23],x[23]^y[23],x[22:15],{1'b1,x[14:0],2'b0},shifted[33:17],|shifted[16:0]};
    endfunction
    function automatic sum_t fp_sum(input aligned_t x);
        logic [18:0] mag;
        mag = x.sub ? x.large_m - x.small_m : x.large_m + x.small_m;
        return {x.sign,x.exp,mag};
    endfunction
    function automatic ufp24_t fp_normal(input sum_t x);
        logic [4:0] lead;
        logic [18:0] m;
        lead = 0;
        for (int i = 0; i < 19; i++) if (x.mag[i]) lead = 5'(i);
        m = x.mag << (18-lead);
        if (x.mag == 0 || x.exp == 0) return 0;
        return fp_pack(x.sign, 11'(x.exp)+11'(lead)-11'd17, m[17:3]);
    endfunction
    // VPU 的融合乘加仅在最终规格化时截断。乘积保留全部 32 位，
    // 即使两项几乎相消，或乘积暂时超出 uFP24 指数范围，也不会提前损失精度。
    typedef struct packed {
        logic sign;
        logic signed [10:0] exp;
        logic [31:0] mant;
        ufp24_t z;
    } fma_product_t;
    typedef struct packed {
        logic sign;
        logic signed [10:0] exp;
        logic [34:0] mag;
    } fma_sum_t;
    function automatic fma_product_t fp_fma_mul(input ufp24_t x, y, z);
        logic [31:0] pm;
        logic signed [10:0] pe;
        // S1 保存完整乘积，指数与乘法并行计算。
        pm = {1'b1,x[14:0]} * {1'b1,y[14:0]};
        pe = 11'(x[22:15]) + 11'(y[22:15]) - 11'd127;
        if (x[22:15] == 0 || y[22:15] == 0) begin
            pm = 0;
            pe = -256;
        end
        return {x[23]^y[23],pe,pm,z};
    endfunction
    function automatic fma_sum_t fp_fma_sum(input fma_product_t p);
        logic [31:0] pm, zm, big, small_m;
        logic signed [10:0] pe, ze, exponent, distance;
        logic swap, sign, subtract;
        logic [65:0] shifted;
        logic [34:0] left, right, sum;
        // S2 对阶前规格化乘积。零乘积的指数哨兵保持 -256。
        pm = p.mant[31] ? p.mant : p.mant << 1;
        pe = p.exp + 11'(p.mant[31]);
        zm = {1'b1,p.z[14:0],16'b0};
        ze = 11'(p.z[22:15]);
        if (p.z[22:15] == 0) begin
            zm = 0;
            ze = -256;
        end
        swap = ze > pe || (ze == pe && zm > pm);
        sign = swap ? p.z[23] : p.sign;
        subtract = p.sign^p.z[23];
        exponent = swap ? ze : pe;
        distance = swap ? ze-pe : pe-ze;
        big = swap ? zm : pm;
        small_m = swap ? pm : zm;
        shifted = {small_m,34'b0} >> (distance > 33 ? 33 : distance[5:0]);
        left = {1'b0,big,2'b0};
        right = {1'b0,shifted[65:33],|shifted[32:0]};
        sum = subtract ? left-right : left+right;
        return {sign,exponent,sum};
    endfunction
    function automatic ufp24_t fp_fma_normal(input fma_sum_t s);
        logic [34:0] normalized;
        logic [5:0] lead;
        lead = 0;
        for (int i = 0; i < 35; i++) if (s.mag[i]) lead = 6'(i);
        normalized = s.mag << (34-lead);
        if (s.mag == 0) return 0;
        return fp_pack(s.sign,$signed(s.exp)+$signed({5'b0,lead})-11'sd33,normalized[33:19]);
    endfunction
    function automatic ufp24_t fp_fma(input ufp24_t x, y, z);
        return fp_fma_normal(fp_fma_sum(fp_fma_mul(x,y,z)));
    endfunction
    function automatic logic [7:0] fp_quant(input ufp24_t x);
        logic [15:0] mag;
        if (x[22:15] < 126) return 0;
        mag = {1'b1,x[14:0]} >> (141-x[22:15]);
        mag = (mag + 1'b1) >> 1;
        if (x[22:15] >= 134 || mag > 127) mag = 127;
        return x[23] ? -mag[7:0] : mag[7:0];
    endfunction

    // 从阵列归约末拍到 product_valid，含共享入口 1 拍及 PE 运算 4 拍。
    localparam int DOT_LATENCY = 5;
endpackage

`default_nettype wire
