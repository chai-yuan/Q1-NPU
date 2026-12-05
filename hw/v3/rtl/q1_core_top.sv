`default_nettype none

/*
============================================================================
q1_core_top (Q1-NPU v3 协议无关计算核心顶层)
----------------------------------------------------------------------------
模块职责与边界：
- 组装 Q1-NPU v3 协议无关计算核心的全部功能子模块与片上双区单端口 1RW SRAM，
  对外暴露宿主机提交/状态/性能计数接口、两路 64-bit 外部读通道 (Fetch / Load)
  与一路 64-bit 外部写通道 (Store)。
- 内部包含以下主要组成部分：
  - 指令前端 q1_fetch_unit 与三条 32 深 128-bit 指令队列 (Load / Compute / Store FIFO)
  - 环形信号量管理单元 q1_semaphore_unit（6 个 8-bit 无符号计数器）
  - 三大解耦执行引擎：q1_load_engine、q1_compute_engine 与 q1_store_engine
  - 四组双区单端口 1RW SRAM Wrapper：Wgt Bank0/1 (每区 2x 256x144b)、
    Act Bank0/1 (每区 1024x128b 数据 + 128x33b Scale/Dequant 表)、
    Acc Bank0/1 (每区 4x 256x128b)、Aux Bank0/1 (每区 1024x128b) 以及
    全局常驻 66x32b PWL LUT 寄存器组
- 片上数据流保持严格单向无环：Load -> Wgt/Act -> Compute -> Acc -> Store，
  以及 Load -> Aux/PWL -> Store；跨引擎的 1RW SRAM 访问互斥由指令流信号量
  约束保证，本顶层仅做按 bank 选择的单端口读写口合流。
- 收到来自 q1_soc_ctrl 的 abort 信号后，内部各前端与执行引擎停止启动新指令，
  禁止退休指令、发布信号量或报 core_done，待外层 DMA 排空后由 reset 统一清理。
----------------------------------------------------------------------------
  宿主机接口: launch/abort/cfg_insn_* (入); busy/done/err/perf (出)
  外部接口: fetch_rd_* / load_rd_* (64b 读), store_wr_* (64b 写)

             fetch_rd_* (64b 读)
                       |
                       v
  +----------------------------------------+
  |             q1_fetch_unit              |
  |        128b 指令拼装 / 译码分派        |
  +----+---------------+----------------+--+
       v               v                v
  [Load FIFO]     [Comp FIFO]     [Store FIFO]   (各 32 x 128b)
       v               v                v
  +-------------+ +-------------+ +----------------+
  | q1_load_    | | q1_compute_ | | q1_store_      |
  | engine      | | engine      | | engine+Epilogue|
  | + BF16 量化 | | 4x4 阵列    | | + 4 路 PWL     |
  +----+--------+ +----+--------+ +-----+----------+
       | 写            | 读 / 写        | 读
       v               v                v
  +----------------------------------------------------------------------------+
  | Wgt SRAM 0/1  | Act SRAM 0/1  | Acc SRAM 0/1  | Aux SRAM 0/1  | PWL LUT    |
  | 2x256x144b    | 1024x128b     | 4x256x128b    | 1024x128b     | 66x32b Reg |
  | L写 / C读     | L写 / C读     | C读写 / S读   | L写 / S读     | L写/S读    |
  +----------------------------------------------------------------------------+
============================================================================
*/
module q1_core_top #(
    parameter int unsigned ADDR_WIDTH        = 32,
    parameter int unsigned DMA_DATA_WIDTH    = 64,
    parameter int unsigned DMA_LEN_WIDTH     = 16,
    parameter int unsigned INSN_FIFO_DEPTH   = 32,
    parameter int unsigned SRAM_READ_LATENCY = 1
) (
    input  wire                               clock,
    input  wire                               reset,

    // 宿主机提交控制、中止排空、状态、错误与性能剖析接口（对接 q1_soc_ctrl）
    input  wire                               abort,
    input  wire                               launch_valid,
    output wire                               launch_ready,
    input  wire [ADDR_WIDTH-1:0]              cfg_insn_addr,
    input  wire [31:0]                        cfg_insn_count,

    output wire                               core_busy,
    output wire                               core_done,
    output wire                               core_decode_err,
    output wire                               core_sem_overflow_err,
    output wire [1:0]                         insn_retire_inc,
    output wire                               perf_comp_active,
    output wire                               perf_load_busy,
    output wire                               perf_comp_stall,

    // Fetch 外部内存 64-bit 突发读接口
    output wire                               fetch_rd_cmd_valid,
    input  wire                               fetch_rd_cmd_ready,
    output wire [ADDR_WIDTH-1:0]              fetch_rd_cmd_addr,
    output wire [DMA_LEN_WIDTH-1:0]           fetch_rd_cmd_len,

    input  wire                               fetch_rd_data_valid,
    output wire                               fetch_rd_data_ready,
    input  wire [DMA_DATA_WIDTH-1:0]          fetch_rd_data,
    input  wire                               fetch_rd_data_last,
    input  wire                               fetch_rd_err,

    // Load 外部内存 64-bit 突发读接口
    output wire                               load_rd_cmd_valid,
    input  wire                               load_rd_cmd_ready,
    output wire [ADDR_WIDTH-1:0]              load_rd_cmd_addr,
    output wire [DMA_LEN_WIDTH-1:0]           load_rd_cmd_len,

    input  wire                               load_rd_data_valid,
    output wire                               load_rd_data_ready,
    input  wire [DMA_DATA_WIDTH-1:0]          load_rd_data,
    input  wire                               load_rd_data_last,
    input  wire                               load_rd_err,

    // Store 外部内存 64-bit 突发写接口
    output wire                               store_wr_cmd_valid,
    input  wire                               store_wr_cmd_ready,
    output wire [ADDR_WIDTH-1:0]              store_wr_cmd_addr,
    output wire [DMA_LEN_WIDTH-1:0]           store_wr_cmd_len,

    output wire                               store_wr_data_valid,
    input  wire                               store_wr_data_ready,
    output wire [DMA_DATA_WIDTH-1:0]          store_wr_data,
    output wire [(DMA_DATA_WIDTH/8)-1:0]      store_wr_data_strb,
    output wire                               store_wr_data_last,

    input  wire                               store_wr_done,
    input  wire                               store_wr_err
);
    import q1_pkg::*;

    localparam int unsigned FIFO_CNT_W = $clog2(INSN_FIFO_DEPTH + 1);

    // ------------------------------------------------------------------------
    // 指令前端与三条 32 深指令 FIFO
    // ------------------------------------------------------------------------
    wire        fetch_busy;
    wire        fetch_done;
    wire        decode_err;

    wire        lf_in_valid, lf_in_ready, lf_out_valid, lf_out_ready, lf_empty, lf_full;
    wire [127:0] lf_in_data, lf_out_data;
    wire [FIFO_CNT_W-1:0] lf_count;

    wire        cf_in_valid, cf_in_ready, cf_out_valid, cf_out_ready, cf_empty, cf_full;
    wire [127:0] cf_in_data, cf_out_data;
    wire [FIFO_CNT_W-1:0] cf_count;

    wire        sf_in_valid, sf_in_ready, sf_out_valid, sf_out_ready, sf_empty, sf_full;
    wire [127:0] sf_in_data, sf_out_data;
    wire [FIFO_CNT_W-1:0] sf_count;

    wire launch_fire = launch_valid && launch_ready;

    q1_fetch_unit #(
        .ADDR_WIDTH     (ADDR_WIDTH),
        .DMA_DATA_WIDTH (DMA_DATA_WIDTH),
        .DMA_LEN_WIDTH  (DMA_LEN_WIDTH),
        .INSN_WIDTH     (Q1_INSN_WIDTH)
    ) u_fetch_unit (
        .clock            (clock),
        .reset            (reset),
        .abort            (abort),
        .launch_valid     (launch_valid),
        .launch_ready     (launch_ready),
        .cfg_insn_addr    (cfg_insn_addr),
        .cfg_insn_count   (cfg_insn_count),
        .fetch_busy       (fetch_busy),
        .fetch_done       (fetch_done),
        .decode_err       (decode_err),
        .rd_cmd_valid     (fetch_rd_cmd_valid),
        .rd_cmd_ready     (fetch_rd_cmd_ready),
        .rd_cmd_addr      (fetch_rd_cmd_addr),
        .rd_cmd_len       (fetch_rd_cmd_len),
        .rd_data_valid    (fetch_rd_data_valid),
        .rd_data_ready    (fetch_rd_data_ready),
        .rd_data          (fetch_rd_data),
        .rd_data_last     (fetch_rd_data_last),
        .rd_err           (fetch_rd_err),
        .load_fifo_valid  (lf_in_valid),
        .load_fifo_ready  (lf_in_ready),
        .load_fifo_data   (lf_in_data),
        .comp_fifo_valid  (cf_in_valid),
        .comp_fifo_ready  (cf_in_ready),
        .comp_fifo_data   (cf_in_data),
        .store_fifo_valid (sf_in_valid),
        .store_fifo_ready (sf_in_ready),
        .store_fifo_data  (sf_in_data)
    );

    q1_sync_fifo #(
        .DATA_WIDTH (Q1_INSN_WIDTH),
        .DEPTH      (INSN_FIFO_DEPTH)
    ) u_load_fifo (
        .clock     (clock),
        .reset     (reset),
        .in_valid  (lf_in_valid),
        .in_ready  (lf_in_ready),
        .in_data   (lf_in_data),
        .out_valid (lf_out_valid),
        .out_ready (lf_out_ready),
        .out_data  (lf_out_data),
        .empty     (lf_empty),
        .full      (lf_full),
        .count     (lf_count)
    );

    q1_sync_fifo #(
        .DATA_WIDTH (Q1_INSN_WIDTH),
        .DEPTH      (INSN_FIFO_DEPTH)
    ) u_comp_fifo (
        .clock     (clock),
        .reset     (reset),
        .in_valid  (cf_in_valid),
        .in_ready  (cf_in_ready),
        .in_data   (cf_in_data),
        .out_valid (cf_out_valid),
        .out_ready (cf_out_ready),
        .out_data  (cf_out_data),
        .empty     (cf_empty),
        .full      (cf_full),
        .count     (cf_count)
    );

    q1_sync_fifo #(
        .DATA_WIDTH (Q1_INSN_WIDTH),
        .DEPTH      (INSN_FIFO_DEPTH)
    ) u_store_fifo (
        .clock     (clock),
        .reset     (reset),
        .in_valid  (sf_in_valid),
        .in_ready  (sf_in_ready),
        .in_data   (sf_in_data),
        .out_valid (sf_out_valid),
        .out_ready (sf_out_ready),
        .out_data  (sf_out_data),
        .empty     (sf_empty),
        .full      (sf_full),
        .count     (sf_count)
    );

    // ------------------------------------------------------------------------
    // 六向环形硬件信号量管理单元
    // ------------------------------------------------------------------------
    wire load_prev_avail, load_next_avail, load_pop_prev, load_pop_next, load_push_prev, load_push_next;
    wire comp_prev_avail, comp_next_avail, comp_pop_prev, comp_pop_next, comp_push_prev, comp_push_next;
    wire store_prev_avail, store_next_avail, store_pop_prev, store_pop_next, store_push_prev, store_push_next;
    wire sem_overflow_err;
    wire [Q1_SEM_WIDTH-1:0] dbg_sem_l2c, dbg_sem_c2l, dbg_sem_c2s, dbg_sem_s2c, dbg_sem_l2s, dbg_sem_s2l;

    q1_semaphore_unit #(
        .SEM_WIDTH (Q1_SEM_WIDTH)
    ) u_semaphore (
        .clock            (clock),
        .reset            (reset),
        .clear_all        (launch_fire),
        .load_prev_avail  (load_prev_avail),
        .load_next_avail  (load_next_avail),
        .load_pop_prev    (load_pop_prev),
        .load_pop_next    (load_pop_next),
        .load_push_prev   (load_push_prev),
        .load_push_next   (load_push_next),
        .comp_prev_avail  (comp_prev_avail),
        .comp_next_avail  (comp_next_avail),
        .comp_pop_prev    (comp_pop_prev),
        .comp_pop_next    (comp_pop_next),
        .comp_push_prev   (comp_push_prev),
        .comp_push_next   (comp_push_next),
        .store_prev_avail (store_prev_avail),
        .store_next_avail (store_next_avail),
        .store_pop_prev   (store_pop_prev),
        .store_pop_next   (store_pop_next),
        .store_push_prev  (store_push_prev),
        .store_push_next  (store_push_next),
        .sem_overflow_err (sem_overflow_err),
        .dbg_sem_l2c      (dbg_sem_l2c),
        .dbg_sem_c2l      (dbg_sem_c2l),
        .dbg_sem_c2s      (dbg_sem_c2s),
        .dbg_sem_s2c      (dbg_sem_s2c),
        .dbg_sem_l2s      (dbg_sem_l2s),
        .dbg_sem_s2l      (dbg_sem_s2l)
    );

    // ------------------------------------------------------------------------
    // 三大执行引擎互连信号
    // ------------------------------------------------------------------------
    wire        load_busy, load_retire;
    wire        comp_busy, comp_retire;
    wire        store_busy, store_retire, store_finish_done;

    // Wgt SRAM 信号
    wire        wgt_wr_bank, wgt_wr_en;
    wire [8:0]  wgt_wr_addr;
    wire [143:0] wgt_wr_data;
    wire        wgt_rd_bank, wgt_rd_en;
    wire [7:0]  wgt_rd_addr;
    wire [287:0] wgt_rd_data;

    // Act SRAM 信号
    wire        act_wr_bank, act_data_wen, act_scale_wen, act_dequant_wdata;
    wire [9:0]  act_data_waddr;
    wire [127:0] act_data_wdata;
    wire [6:0]  act_scale_waddr;
    wire [31:0] act_scale_wdata;

    wire        act_rd_bank, act_data_ren, act_scale_ren, act_dequant_rdata;
    wire [9:0]  act_data_raddr;
    wire [127:0] act_data_rdata;
    wire [6:0]  act_scale_raddr;
    wire [31:0] act_scale_rdata;

    // Acc SRAM 信号
    wire        comp_acc_bank;
    wire [3:0]  comp_acc_en, comp_acc_we;
    wire [7:0]  comp_acc_addr;
    wire [511:0] comp_acc_wdata, comp_acc_rdata;

    wire        store_acc_rd_bank, store_acc_rd_en;
    wire [1:0]  store_acc_rd_row_sel;
    wire [7:0]  store_acc_rd_addr;
    wire [127:0] store_acc_rd_data;

    // Aux SRAM 信号
    wire        aux_wr_bank, aux_wr_en;
    wire [9:0]  aux_wr_addr;
    wire [127:0] aux_wr_data;
    wire [15:0] aux_wr_wstrb;

    wire        aux_rd_bank, aux_rd_en;
    wire [9:0]  aux_rd_addr;
    wire [127:0] aux_rd_data;

    // 全局 PWL LUT 66 x 32b 寄存器组
    wire        pwl_wr_en;
    wire [5:0]  pwl_wr_pair_addr;
    wire [63:0] pwl_wr_data;
    logic [(Q1_PWL_ENTRIES*32)-1:0] pwl_lut_reg;

    always_ff @(posedge clock) begin
        if (reset) begin
            pwl_lut_reg <= '0;
        end else if (pwl_wr_en && (pwl_wr_pair_addr < 6'd33)) begin
            pwl_lut_reg[({pwl_wr_pair_addr, 1'b0})*32 +: 64] <= pwl_wr_data;
        end
    end

    // ------------------------------------------------------------------------
    // 四组双区单端口 1RW SRAM 例化与读写口合流
    // ------------------------------------------------------------------------
    // Wgt Bank 0 & Bank 1（每区 2 x 256x144b 偶/奇宏）
    logic wgt_rd_bank_d1;
    always_ff @(posedge clock) begin
        if (reset) wgt_rd_bank_d1 <= 1'b0;
        else if (wgt_rd_en) wgt_rd_bank_d1 <= wgt_rd_bank;
    end

    wire [143:0] wgt_b_even_q [0:1];
    wire [143:0] wgt_b_odd_q  [0:1];

    genvar b, r;
    generate
        for (b = 0; b < 2; b++) begin : g_wgt_bank
            wire wr_sel   = wgt_wr_en && (wgt_wr_bank == b[0]);
            wire rd_sel   = wgt_rd_en && (wgt_rd_bank == b[0]);
            wire even_we  = wr_sel && !wgt_wr_addr[0];
            wire odd_we   = wr_sel &&  wgt_wr_addr[0];
            wire [7:0] m_addr = wr_sel ? wgt_wr_addr[8:1] : wgt_rd_addr;

            q1_sram_1rw_wrapper #(
                .DATA_WIDTH   (Q1_WEIGHT_WIDTH),
                .DEPTH        (256),
                .READ_LATENCY (SRAM_READ_LATENCY),
                .USE_WSTRB    (1'b0)
            ) u_wgt_even (
                .clock (clock),
                .en    (even_we || rd_sel),
                .we    (even_we),
                .addr  (m_addr),
                .wdata (wgt_wr_data),
                .wstrb ('1),
                .rdata (wgt_b_even_q[b])
            );

            q1_sram_1rw_wrapper #(
                .DATA_WIDTH   (Q1_WEIGHT_WIDTH),
                .DEPTH        (256),
                .READ_LATENCY (SRAM_READ_LATENCY),
                .USE_WSTRB    (1'b0)
            ) u_wgt_odd (
                .clock (clock),
                .en    (odd_we || rd_sel),
                .we    (odd_we),
                .addr  (m_addr),
                .wdata (wgt_wr_data),
                .wstrb ('1),
                .rdata (wgt_b_odd_q[b])
            );
        end
    endgenerate
    assign wgt_rd_data = wgt_rd_bank_d1
                       ? {wgt_b_odd_q[1], wgt_b_even_q[1]}
                       : {wgt_b_odd_q[0], wgt_b_even_q[0]};

    // Act Bank 0 & Bank 1（每区 1024x128b 数据 + 128x33b Scale/Dequant）
    logic act_data_rd_bank_d1, act_scale_rd_bank_d1;
    always_ff @(posedge clock) begin
        if (reset) begin
            act_data_rd_bank_d1  <= 1'b0;
            act_scale_rd_bank_d1 <= 1'b0;
        end else begin
            if (act_data_ren)  act_data_rd_bank_d1  <= act_rd_bank;
            if (act_scale_ren) act_scale_rd_bank_d1 <= act_rd_bank;
        end
    end

    wire [127:0] act_data_q  [0:1];
    wire [32:0]  act_scale_q [0:1];

    generate
        for (b = 0; b < 2; b++) begin : g_act_bank
            wire d_we = act_data_wen  && (act_wr_bank == b[0]);
            wire d_re = act_data_ren  && (act_rd_bank == b[0]);
            wire s_we = act_scale_wen && (act_wr_bank == b[0]);
            wire s_re = act_scale_ren && (act_rd_bank == b[0]);

            q1_sram_1rw_wrapper #(
                .DATA_WIDTH   (128),
                .DEPTH        (1024),
                .READ_LATENCY (SRAM_READ_LATENCY),
                .USE_WSTRB    (1'b0)
            ) u_act_data (
                .clock (clock),
                .en    (d_we || d_re),
                .we    (d_we),
                .addr  (d_we ? act_data_waddr : act_data_raddr),
                .wdata (act_data_wdata),
                .wstrb ('1),
                .rdata (act_data_q[b])
            );

            q1_sram_1rw_wrapper #(
                .DATA_WIDTH   (33),
                .DEPTH        (128),
                .READ_LATENCY (SRAM_READ_LATENCY),
                .USE_WSTRB    (1'b0)
            ) u_act_scale (
                .clock (clock),
                .en    (s_we || s_re),
                .we    (s_we),
                .addr  (s_we ? act_scale_waddr : act_scale_raddr),
                .wdata ({act_dequant_wdata, act_scale_wdata}),
                .wstrb ('1),
                .rdata (act_scale_q[b])
            );
        end
    endgenerate
    assign act_data_rdata    = act_data_rd_bank_d1  ? act_data_q[1]         : act_data_q[0];
    assign act_scale_rdata   = act_scale_rd_bank_d1 ? act_scale_q[1][31:0]  : act_scale_q[0][31:0];
    assign act_dequant_rdata = act_scale_rd_bank_d1 ? act_scale_q[1][32]    : act_scale_q[0][32];

    // Acc Bank 0 & Bank 1（每区 4 x 256x128b 行宏）
    logic       comp_acc_bank_d1;
    logic       store_acc_bank_d1;
    logic [1:0] store_acc_row_d1;
    always_ff @(posedge clock) begin
        if (reset) begin
            comp_acc_bank_d1  <= 1'b0;
            store_acc_bank_d1 <= 1'b0;
            store_acc_row_d1  <= 2'd0;
        end else begin
            if (|comp_acc_en) comp_acc_bank_d1 <= comp_acc_bank;
            if (store_acc_rd_en) begin
                store_acc_bank_d1 <= store_acc_rd_bank;
                store_acc_row_d1  <= store_acc_rd_row_sel;
            end
        end
    end

    wire [127:0] acc_q [0:1][0:3];

    generate
        for (b = 0; b < 2; b++) begin : g_acc_bank
            for (r = 0; r < 4; r++) begin : g_acc_row
                wire c_en = comp_acc_en[r] && (comp_acc_bank == b[0]);
                wire c_we = comp_acc_we[r] && (comp_acc_bank == b[0]);
                wire s_re = store_acc_rd_en && (store_acc_rd_bank == b[0]) &&
                            (store_acc_rd_row_sel == r[1:0]);

                q1_sram_1rw_wrapper #(
                    .DATA_WIDTH   (128),
                    .DEPTH        (256),
                    .READ_LATENCY (SRAM_READ_LATENCY),
                    .USE_WSTRB    (1'b0)
                ) u_acc_row (
                    .clock (clock),
                    .en    (c_en || s_re),
                    .we    (c_we),
                    .addr  (c_en ? comp_acc_addr : store_acc_rd_addr),
                    .wdata (comp_acc_wdata[r*128 +: 128]),
                    .wstrb ('1),
                    .rdata (acc_q[b][r])
                );
            end
        end
    endgenerate

    assign comp_acc_rdata = comp_acc_bank_d1
                          ? {acc_q[1][3], acc_q[1][2], acc_q[1][1], acc_q[1][0]}
                          : {acc_q[0][3], acc_q[0][2], acc_q[0][1], acc_q[0][0]};
    assign store_acc_rd_data = acc_q[store_acc_bank_d1][store_acc_row_d1];

    // Aux Bank 0 & Bank 1（每区 1024x128b，带字节写掩码）
    logic aux_rd_bank_d1;
    always_ff @(posedge clock) begin
        if (reset) aux_rd_bank_d1 <= 1'b0;
        else if (aux_rd_en) aux_rd_bank_d1 <= aux_rd_bank;
    end

    wire [127:0] aux_q [0:1];
    generate
        for (b = 0; b < 2; b++) begin : g_aux_bank
            wire a_we = aux_wr_en && (aux_wr_bank == b[0]);
            wire a_re = aux_rd_en && (aux_rd_bank == b[0]);

            q1_sram_1rw_wrapper #(
                .DATA_WIDTH   (128),
                .DEPTH        (1024),
                .READ_LATENCY (SRAM_READ_LATENCY),
                .USE_WSTRB    (1'b1)
            ) u_aux (
                .clock (clock),
                .en    (a_we || a_re),
                .we    (a_we),
                .addr  (a_we ? aux_wr_addr : aux_rd_addr),
                .wdata (aux_wr_data),
                .wstrb (aux_wr_wstrb),
                .rdata (aux_q[b])
            );
        end
    endgenerate
    assign aux_rd_data = aux_rd_bank_d1 ? aux_q[1] : aux_q[0];

    // ------------------------------------------------------------------------
    // 三大执行引擎实例化
    // ------------------------------------------------------------------------
    q1_load_engine #(
        .ADDR_WIDTH      (ADDR_WIDTH),
        .DMA_DATA_WIDTH  (DMA_DATA_WIDTH),
        .DMA_LEN_WIDTH   (DMA_LEN_WIDTH),
        .INSN_WIDTH      (Q1_INSN_WIDTH),
        .WEIGHT_WIDTH    (Q1_WEIGHT_WIDTH)
    ) u_load_engine (
        .clock             (clock),
        .reset             (reset),
        .abort             (abort),
        .fifo_valid        (lf_out_valid),
        .fifo_ready        (lf_out_ready),
        .fifo_data         (lf_out_data),
        .sem_prev_avail    (load_prev_avail),
        .sem_next_avail    (load_next_avail),
        .sem_pop_prev      (load_pop_prev),
        .sem_pop_next      (load_pop_next),
        .sem_push_prev     (load_push_prev),
        .sem_push_next     (load_push_next),
        .busy              (load_busy),
        .insn_retire       (load_retire),
        .perf_load_busy    (perf_load_busy),
        .rd_cmd_valid      (load_rd_cmd_valid),
        .rd_cmd_ready      (load_rd_cmd_ready),
        .rd_cmd_addr       (load_rd_cmd_addr),
        .rd_cmd_len        (load_rd_cmd_len),
        .rd_data_valid     (load_rd_data_valid),
        .rd_data_ready     (load_rd_data_ready),
        .rd_data           (load_rd_data),
        .rd_data_last      (load_rd_data_last),
        .rd_err            (load_rd_err),
        .wgt_wr_bank       (wgt_wr_bank),
        .wgt_wr_en         (wgt_wr_en),
        .wgt_wr_addr       (wgt_wr_addr),
        .wgt_wr_data       (wgt_wr_data),
        .act_wr_bank       (act_wr_bank),
        .act_data_wen      (act_data_wen),
        .act_data_waddr    (act_data_waddr),
        .act_data_wdata    (act_data_wdata),
        .act_scale_wen     (act_scale_wen),
        .act_scale_waddr   (act_scale_waddr),
        .act_scale_wdata   (act_scale_wdata),
        .act_dequant_wdata (act_dequant_wdata),
        .aux_wr_bank       (aux_wr_bank),
        .aux_wr_en         (aux_wr_en),
        .aux_wr_addr       (aux_wr_addr),
        .aux_wr_data       (aux_wr_data),
        .aux_wr_wstrb      (aux_wr_wstrb),
        .pwl_wr_en         (pwl_wr_en),
        .pwl_wr_pair_addr  (pwl_wr_pair_addr),
        .pwl_wr_data       (pwl_wr_data)
    );

    q1_compute_engine #(
        .INSN_WIDTH        (Q1_INSN_WIDTH),
        .M_VEC             (Q1_M_VEC),
        .N_VEC             (Q1_N_VEC),
        .K_GROUP           (Q1_K_GROUP),
        .WEIGHT_WIDTH      (Q1_WEIGHT_WIDTH),
        .SRAM_READ_LATENCY (SRAM_READ_LATENCY)
    ) u_compute_engine (
        .clock             (clock),
        .reset             (reset),
        .abort             (abort),
        .fifo_valid        (cf_out_valid),
        .fifo_ready        (cf_out_ready),
        .fifo_data         (cf_out_data),
        .sem_prev_avail    (comp_prev_avail),
        .sem_next_avail    (comp_next_avail),
        .sem_pop_prev      (comp_pop_prev),
        .sem_pop_next      (comp_pop_next),
        .sem_push_prev     (comp_push_prev),
        .sem_push_next     (comp_push_next),
        .busy              (comp_busy),
        .insn_retire       (comp_retire),
        .perf_comp_active  (perf_comp_active),
        .perf_comp_stall   (perf_comp_stall),
        .wgt_rd_bank       (wgt_rd_bank),
        .wgt_rd_en         (wgt_rd_en),
        .wgt_rd_addr       (wgt_rd_addr),
        .wgt_rd_data       (wgt_rd_data),
        .act_rd_bank       (act_rd_bank),
        .act_data_ren      (act_data_ren),
        .act_data_raddr    (act_data_raddr),
        .act_data_rdata    (act_data_rdata),
        .act_scale_ren     (act_scale_ren),
        .act_scale_raddr   (act_scale_raddr),
        .act_scale_rdata   (act_scale_rdata),
        .act_dequant_rdata (act_dequant_rdata),
        .acc_bank          (comp_acc_bank),
        .acc_en            (comp_acc_en),
        .acc_we            (comp_acc_we),
        .acc_addr          (comp_acc_addr),
        .acc_wdata         (comp_acc_wdata),
        .acc_rdata         (comp_acc_rdata)
    );

    wire core_has_err = decode_err || sem_overflow_err;

    q1_store_engine #(
        .ADDR_WIDTH        (ADDR_WIDTH),
        .DMA_DATA_WIDTH    (DMA_DATA_WIDTH),
        .DMA_LEN_WIDTH     (DMA_LEN_WIDTH),
        .INSN_WIDTH        (Q1_INSN_WIDTH),
        .PWL_ENTRIES       (Q1_PWL_ENTRIES),
        .SRAM_READ_LATENCY (SRAM_READ_LATENCY)
    ) u_store_engine (
        .clock           (clock),
        .reset           (reset),
        .abort           (abort),
        .fifo_valid      (sf_out_valid),
        .fifo_ready      (sf_out_ready),
        .fifo_data       (sf_out_data),
        .sem_prev_avail  (store_prev_avail),
        .sem_next_avail  (store_next_avail),
        .sem_pop_prev    (store_pop_prev),
        .sem_pop_next    (store_pop_next),
        .sem_push_prev   (store_push_prev),
        .sem_push_next   (store_push_next),
        .fetch_done      (fetch_done),
        .load_fifo_empty (lf_empty),
        .load_busy       (load_busy),
        .comp_fifo_empty (cf_empty),
        .comp_busy       (comp_busy),
        .core_has_err    (core_has_err),
        .busy            (store_busy),
        .insn_retire     (store_retire),
        .finish_done     (store_finish_done),
        .acc_rd_bank     (store_acc_rd_bank),
        .acc_rd_en       (store_acc_rd_en),
        .acc_rd_row_sel  (store_acc_rd_row_sel),
        .acc_rd_addr     (store_acc_rd_addr),
        .acc_rd_data     (store_acc_rd_data),
        .aux_rd_bank     (aux_rd_bank),
        .aux_rd_en       (aux_rd_en),
        .aux_rd_addr     (aux_rd_addr),
        .aux_rd_data     (aux_rd_data),
        .pwl_lut_flat    (pwl_lut_reg),
        .wr_cmd_valid    (store_wr_cmd_valid),
        .wr_cmd_ready    (store_wr_cmd_ready),
        .wr_cmd_addr     (store_wr_cmd_addr),
        .wr_cmd_len      (store_wr_cmd_len),
        .wr_data_valid   (store_wr_data_valid),
        .wr_data_ready   (store_wr_data_ready),
        .wr_data         (store_wr_data),
        .wr_data_strb    (store_wr_data_strb),
        .wr_data_last    (store_wr_data_last),
        .wr_done         (store_wr_done),
        .wr_err          (store_wr_err)
    );

    // 顶层状态与退休增量汇总
    assign core_busy             = fetch_busy || load_busy || comp_busy || store_busy ||
                                   !lf_empty  || !cf_empty || !sf_empty;
    assign core_done             = store_finish_done && !abort && !core_has_err;
    assign core_decode_err       = decode_err;
    assign core_sem_overflow_err = sem_overflow_err;
    assign insn_retire_inc       = {1'b0, load_retire} + {1'b0, comp_retire} + {1'b0, store_retire};

    wire _unused_dbg = &{
        1'b0, lf_full, cf_full, sf_full, lf_count, cf_count, sf_count,
        dbg_sem_l2c, dbg_sem_c2l, dbg_sem_c2s, dbg_sem_s2c, dbg_sem_l2s, dbg_sem_s2l
    };

endmodule

`default_nettype wire
