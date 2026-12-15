`default_nettype none

// v4 模块间的线束定义。仅 insn_t 对应外部编码，其余结构均为片内接口。
// packed 数组下标 0 在最低位。每个结构只含一个方向的信号。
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
        logic       decode_err;
        logic       sem_overflow;
        logic [3:0] engine_fault;
        logic [3:0] retire;     // 各向量均按 queue_e 索引，FINISH 单独由 done 计数
        logic [3:0] engine_busy;
        logic [3:0] active;
        logic [3:0] wait_sem;
        logic [3:0] wait_dma;
        logic [3:0] wait_fetch;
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
    typedef struct packed {
        logic         en;
        logic         bank;
        logic [1:0]   col;
        logic [6:0]   addr;
        logic [143:0] data;
    } wgt_wr_t;
    typedef struct packed {
        logic       en;
        logic       bank;
        logic [6:0] addr;
    } wgt_rd_t;
    typedef logic [3:0][143:0] wgt_row_t;

    typedef struct packed {
        logic        dequant_en;
        bf16_t [3:0] scale;     // G128 使用槽 0，G32 按 K 的顺序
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
        W_Q1, W_TQ1, W_W2, W_Q4, W_FP4, W_I8
    } weight_e;
    typedef struct packed {
        logic [2:0][31:0] lut; // 每轮两张 16 项位表，正负互斥
        logic [1:0]       passes;
        logic             radix3;
        logic             scale_bf16;
        logic signed [3:0] exp_bias;
    } codebook_t;
    typedef struct packed {
        weight_e    fmt;
        logic [2:0] step;       // 本次归约内的执行序号，从 0 递增
        logic       last;
        logic       split32;    // 产出两个独立缩放的 G32 部分和
    } dot_step_t;
    typedef logic [63:0][7:0] act_slice_t;
    typedef logic [63:0][1:0] trits_t; // 00=0，01=+1，10=-1
    typedef struct packed {
        logic [511:0] codes;    // 本列当前 64 个元素，按格式紧排，低位起
        logic [1:0][15:0] scale;
    } weight_slice_t;
    typedef struct packed {
        logic       bank;
        logic [7:0] addr;
        logic [3:0] mask;       // 物理宏使能
        logic       decode_1d;  // 将阵列第 0 行送到 mask 指定的单宏
        logic       accum;      // 0 覆盖，1 读加写
        logic       split32;
    } acc_tag_t;

    // VPU 内部。微操作保持 16 位，R/M/S/C 子字段见 POSTPROC_DRAFT §3.4。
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
        logic [9:0]  addr;      // Acc 四元组号，VSP/Act 数据字地址
        logic        src;       // VSP 读口 0 或 1
        logic [1:0]  reg_id;    // VLD 返回目标
    } vmem_req_t;
endpackage

`default_nettype wire
