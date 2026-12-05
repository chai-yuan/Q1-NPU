`default_nettype none

/*
============================================================================
q1_pkg (Q1-NPU v3 公共参数、指令集编码与错误码定义包)
----------------------------------------------------------------------------
模块职责：
- 集中定义 Q1-NPU v3 架构的全局硬件几何常量、128-bit ISA 操作码与子字段枚举、
  环形信号量方向索引以及控制寄存器错误码位定义。
- 供 SoC 壳层、取指译码单元与三大执行引擎共同引用，避免跨模块魔数分散。
============================================================================
*/
package q1_pkg;

    // ------------------------------------------------------------------------
    // 核心标识与默认几何参数
    // ------------------------------------------------------------------------
    localparam logic [31:0] Q1_CORE_MAGIC_ID    = 32'h5131_5633; // ASCII "Q1V3"

    localparam int unsigned Q1_INSN_WIDTH       = 128;
    localparam int unsigned Q1_DMA_DATA_WIDTH   = 64;
    localparam int unsigned Q1_ADDR_WIDTH       = 32;
    localparam int unsigned Q1_STRIDE_WIDTH     = 32;
    localparam int unsigned Q1_DMA_LEN_WIDTH    = 16;

    localparam int unsigned Q1_M_VEC            = 4;
    localparam int unsigned Q1_N_VEC            = 4;
    localparam int unsigned Q1_K_GROUP          = 128;
    localparam int unsigned Q1_MAX_ROWS         = 32;
    localparam int unsigned Q1_MAX_COLS         = 128;
    localparam int unsigned Q1_WEIGHT_WIDTH     = 144;
    localparam int unsigned Q1_PWL_ENTRIES      = 66;
    localparam int unsigned Q1_FIFO_DEPTH       = 32;
    localparam int unsigned Q1_SEM_WIDTH        = 8;

    // ------------------------------------------------------------------------
    // 128-bit ISA 操作码定义 (lo[3:0])
    // ------------------------------------------------------------------------
    typedef enum logic [3:0] {
        Q1_OP_LOAD   = 4'h1,
        Q1_OP_GEMM   = 4'h2,
        Q1_OP_STORE  = 4'h3,
        Q1_OP_SYNC   = 4'h4,
        Q1_OP_FINISH = 4'hF
    } q1_opcode_e;

    // ------------------------------------------------------------------------
    // OP_LOAD 目标存储体编码 (lo[10:8])
    // ------------------------------------------------------------------------
    typedef enum logic [2:0] {
        Q1_DST_WGT            = 3'd0,
        Q1_DST_ACT            = 3'd1,
        Q1_DST_AUX_MAT        = 3'd2,
        Q1_DST_AUX_SCALE_BIAS = 3'd3,
        Q1_DST_PWL_LUT        = 3'd4
    } q1_load_dst_e;

    // ------------------------------------------------------------------------
    // OP_LOAD 激活源数据格式编码 (lo[13:12], dst_target == Q1_DST_ACT)
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        Q1_ACT_FMT_BF16    = 2'd0,
        Q1_ACT_FMT_INT8    = 2'd1,
        Q1_ACT_FMT_Q8_G128 = 2'd2
    } q1_act_fmt_e;

    // ------------------------------------------------------------------------
    // OP_STORE 单目激活模式编码 (lo[13:12])
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        Q1_ACT_MODE_NONE    = 2'd0,
        Q1_ACT_MODE_RELU    = 2'd1,
        Q1_ACT_MODE_PWL_LUT = 2'd2
    } q1_act_mode_e;

    // ------------------------------------------------------------------------
    // OP_STORE 二元融合模式编码 (lo[15:14])
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        Q1_FUSE_NONE = 2'd0,
        Q1_FUSE_ADD  = 2'd1,
        Q1_FUSE_MUL  = 2'd2
    } q1_fuse_mode_e;

    // ------------------------------------------------------------------------
    // OP_STORE 输出格式编码 (lo[16])
    // ------------------------------------------------------------------------
    typedef enum logic {
        Q1_OUT_FMT_BF16    = 1'b0,
        Q1_OUT_FMT_Q8_G128 = 1'b1
    } q1_out_fmt_e;

    // ------------------------------------------------------------------------
    // OP_SYNC 目标队列编码 (lo[9:8])
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        Q1_QUEUE_LOAD    = 2'd0,
        Q1_QUEUE_COMPUTE = 2'd1,
        Q1_QUEUE_STORE   = 2'd2
    } q1_queue_id_e;

    // ------------------------------------------------------------------------
    // ERR_CODE 错误码位索引
    // ------------------------------------------------------------------------
    localparam int unsigned Q1_ERR_DECODE_BIT       = 0;
    localparam int unsigned Q1_ERR_SEM_OVERFLOW_BIT = 1;
    localparam int unsigned Q1_ERR_AXI_RD_BIT       = 2;
    localparam int unsigned Q1_ERR_AXI_WR_BIT       = 3;
    localparam int unsigned Q1_ERR_BUSY_LAUNCH_BIT  = 4;
    localparam int unsigned Q1_ERR_CODE_WIDTH       = 5;

endpackage

`default_nettype wire
