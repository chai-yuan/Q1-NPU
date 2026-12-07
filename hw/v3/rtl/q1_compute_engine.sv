`default_nettype none

/*
============================================================================
q1_compute_engine (Q1-NPU v3 分块矩阵乘累加执行引擎)
----------------------------------------------------------------------------
模块职责：
- 从 Compute FIFO 顺序取出 OP_GEMM 与目标为 Compute 队列的 OP_SYNC 指令，
  在满足信号量 pop_prev / pop_next 原子条件后启动执行，指令退休时发布对应 push 令牌。
- 按 k_groups 迭代组织多 K 块连续计算，驱动内部 4x4 二维十字广播微阵列
  (q1_core_array) 以 II = 2 锁步吞吐 128 维二值点积：
  - 激活后台影子预取：独立的 Act 预取器从 Act Bank 单读口顺序预取下一批 4 行激活与缩放因子
    至 shadow_row[0..3]，在当前行组扫完通道窗内（64 拍）隐藏 32 拍加载延迟，切组零气泡
  - 权重双拍预取：独立的 Wgt 预取器从 Wgt Bank 偶/奇两颗 1RW 宏同读 288-bit，2 拍拼装
    4 通道 576-bit 压入 2 深预取 FIFO，与微阵列发射完全重叠实现精确 II = 2
  - Acc Bank 单端口读写交替与写回跟踪：独占所选 Acc Bank 的 4 颗行宏，偶拍 4 宏同读
    旧部分和（首轮且 accum_en == 0 时跳过累加直接覆盖），奇拍 4 宏同写新 uFP32 部分和；
    每次向微阵列发射握手时将 {acc_addr, row_mask, do_accum} 压入内部保序小 FIFO，
    随微阵列结果按序弹出确定写回位置与掩码（acc_bank 在整条 GEMM 期间单独锁存）
  - 跨 K 轮全流水与末尾排空：因微阵列、meta/res FIFO 与单线程 Acc RMW 严格保序，
    跨 K 轮无需中途排空；仅在整条 GEMM 最后一笔发射完后等待 Acc 写回全部落盘再退休
- SRAM 固定下一拍返回。按读请求对齐返回有效位及对应元数据，并在发射计算前为结果和
  Acc 写回预留空间。阵列结果口没有 ready。
- 对外输出 comp_busy、insn_retire 脉冲，以及 perf_comp_active 与 perf_comp_stall
  性能计数使能；abort 拉高时停止启动新指令且禁止退休或发布信号量。
============================================================================
*/
module q1_compute_engine #(
    parameter int unsigned INSN_WIDTH        = 128,
    parameter int unsigned M_VEC             = 4,
    parameter int unsigned N_VEC             = 4,
    parameter int unsigned K_GROUP           = 128,
    parameter int unsigned WEIGHT_WIDTH      = 144,
    parameter int unsigned WGT_PAIR_ADDR_W   = 8,
    parameter int unsigned ACT_DATA_ADDR_W   = 10,
    parameter int unsigned ACT_BLK_ADDR_W    = 7,
    parameter int unsigned ACC_ADDR_W        = 8,
    parameter int unsigned SRAM_READ_LATENCY = 1
) (
    input  wire                             clock,
    input  wire                             reset,
    input  wire                             abort,

    // 来自 Compute FIFO 的 128-bit 指令输入接口
    input  wire                             fifo_valid,
    output wire                             fifo_ready,
    input  wire [INSN_WIDTH-1:0]            fifo_data,

    // 环形信号量握手接口 (prev = Load, next = Store)
    input  wire                             sem_prev_avail,
    input  wire                             sem_next_avail,
    output wire                             sem_pop_prev,
    output wire                             sem_pop_next,
    output wire                             sem_push_prev,
    output wire                             sem_push_next,

    // 引擎状态与性能计数接口
    output wire                             busy,
    output wire                             insn_retire,
    output wire                             perf_comp_active,
    output wire                             perf_comp_stall,

    // Wgt SRAM 偶/奇双宏同读接口（每拍返回 2 通道 288-bit）
    output wire                             wgt_rd_bank,
    output wire                             wgt_rd_en,
    output wire [WGT_PAIR_ADDR_W-1:0]       wgt_rd_addr,
    input  wire [(2*WEIGHT_WIDTH)-1:0]      wgt_rd_data,

    // Act SRAM 数据宏与 Scale 表读接口
    output wire                             act_rd_bank,
    output wire                             act_data_ren,
    output wire [ACT_DATA_ADDR_W-1:0]       act_data_raddr,
    input  wire [127:0]                     act_data_rdata,
    output wire                             act_scale_ren,
    output wire [ACT_BLK_ADDR_W-1:0]        act_scale_raddr,
    input  wire [31:0]                      act_scale_rdata,
    input  wire                             act_dequant_rdata,

    // Acc SRAM 四行宏并发读写接口（每行宏 128-bit = 4 通道 uFP32）
    output wire                             acc_bank,
    output wire [M_VEC-1:0]                 acc_en,
    output wire [M_VEC-1:0]                 acc_we,
    output wire [ACC_ADDR_W-1:0]            acc_addr,
    output wire [(M_VEC*N_VEC*32)-1:0]      acc_wdata,
    input  wire [(M_VEC*N_VEC*32)-1:0]      acc_rdata
);
    import q1_pkg::*;
    import q1_fp_math::*;

    localparam int unsigned META_W     = ACC_ADDR_W + M_VEC + 1; // 8 + 4 + 1 = 13
    localparam int unsigned RES_DATAW  = M_VEC * N_VEC * 32;     // 512
    localparam int unsigned RES_FIFO_W = META_W + RES_DATAW;     // 525
    localparam int unsigned WGT_GRP_W  = N_VEC * WEIGHT_WIDTH;   // 576
    localparam int unsigned FIFO_D     = 16;

    typedef enum logic [1:0] {
        C_IDLE   = 2'd0,
        C_RUN    = 2'd1,
        C_DRAIN  = 2'd2,
        C_RETIRE = 2'd3
    } comp_state_e;

    comp_state_e state;

    // 锁存的 GEMM 指令字段
    logic       push_prev_q;
    logic       push_next_q;
    logic       act_bank_q;
    logic       wgt_bank_q;
    logic       acc_bank_q;
    logic       accum_en_q;
    logic [3:0] k_groups_q;
    logic [7:0] rows_m_q;
    logic [5:0] num_ch_grps_q;  // ceil(cols_n / 4), 1..32
    logic [3:0] num_row_grps_q; // ceil(rows_m / 4), 1..8
    logic [6:0] act_slot_base_q;
    logic [6:0] act_k_stride_q;
    logic [1:0] wgt_slot_base_q;

    // 阵列发射端循环索引与活跃行缓冲
    logic [2:0]                   kt_q;
    logic [2:0]                   row_grp_q;
    logic [4:0]                   ch_grp_q;
    logic                         act_active_valid_q;
    logic [M_VEC-1:0]             act_row_mask_q;
    logic [(M_VEC*K_GROUP*8)-1:0] act_row_data_q;
    logic [(M_VEC*32)-1:0]        act_row_scale_q;
    logic [M_VEC-1:0]             act_row_dequant_q;

    // Act 后台影子预取器状态与影子行缓冲
    logic                         act_pf_busy_q;
    logic [2:0]                   act_pf_kt_q;
    logic [2:0]                   act_pf_rg_q;
    logic [1:0]                   act_ld_row_q;
    logic [2:0]                   act_ld_slice_q;
    logic                         act_ld_req_done_q;
    logic                         act_rsp_valid_q;
    logic [1:0]                   act_rsp_row_q;
    logic [2:0]                   act_rsp_slice_q;
    logic                         act_rsp_scale_q;
    logic                         shadow_ready_q;
    logic [M_VEC-1:0]             shadow_row_mask_q;
    logic [(M_VEC*K_GROUP*8)-1:0] shadow_row_data_q;
    logic [(M_VEC*32)-1:0]        shadow_row_scale_q;
    logic [M_VEC-1:0]             shadow_row_dequant_q;

    // Wgt 双拍预取器状态与拼装缓冲
    logic                         wgt_pf_active_q;
    logic [2:0]                   wgt_pf_kt_q;
    logic [2:0]                   wgt_pf_rg_q;
    logic [4:0]                   wgt_pf_cg_q;
    logic                         wgt_pf_phase_hi_q;
    logic [(2*WEIGHT_WIDTH)-1:0]  wgt_lo_pair_q;
    logic                         wgt_rsp_is_lo_q;
    logic                         wgt_rsp_is_hi_q;

    // 队头指令信号量检查
    wire       head_pop_prev = fifo_data[4];
    wire       head_pop_next = fifo_data[5];
    wire [3:0] head_opcode   = fifo_data[3:0];
    wire       sem_can_issue = (!head_pop_prev || sem_prev_avail) &&
                               (!head_pop_next || sem_next_avail);
    wire       issue_fire    = (state == C_IDLE) && !abort && fifo_valid && sem_can_issue;

    assign fifo_ready      = issue_fire;
    assign sem_pop_prev    = issue_fire && head_pop_prev;
    assign sem_pop_next    = issue_fire && head_pop_next;

    wire retire_fire       = (state == C_RETIRE) && !abort;
    assign sem_push_prev   = retire_fire && push_prev_q;
    assign sem_push_next   = retire_fire && push_next_q;
    assign insn_retire     = retire_fire;
    assign busy            = (state != C_IDLE);
    assign perf_comp_stall = (state == C_IDLE) && !abort && fifo_valid && !sem_can_issue;

    // ------------------------------------------------------------------------
    // 4x4 计算微阵列 + 保序元数据 FIFO + 结果写回 FIFO
    // ------------------------------------------------------------------------
    wire                     arr_wgt_ready;
    wire                     arr_out_valid;
    wire [RES_DATAW-1:0]     arr_out_ufp32;
    wire                     arr_busy;
    wire                     arr_active_pulse;

    wire                     meta_in_ready;
    wire                     meta_out_valid;
    wire [META_W-1:0]        meta_out_data;
    wire                     meta_empty;
    wire                     meta_full;
    wire [4:0]               meta_count;

    wire                     res_in_ready;
    wire                     res_out_valid;
    wire [RES_FIFO_W-1:0]    res_out_data;
    wire                     res_empty;
    wire                     res_full;
    wire [4:0]               res_count;

    wire                     wgt_fifo_in_ready;
    wire                     wgt_fifo_out_valid;
    wire [WGT_GRP_W-1:0]     wgt_fifo_out_data;
    wire                     wgt_fifo_empty;
    wire                     wgt_fifo_full;
    wire [1:0]               wgt_fifo_count;

    // 发射前确保结果 FIFO 预留空间足够容纳所有在途计算
    wire [5:0] total_outstanding = {1'b0, meta_count} + {1'b0, res_count};
    wire       can_reserve_issue = (total_outstanding < 6'(FIFO_D - 2)) && meta_in_ready;
    wire       arr_wgt_valid     = (state == C_RUN) && act_active_valid_q &&
                                   wgt_fifo_out_valid && !abort && can_reserve_issue;
    wire       arr_issue_fire    = arr_wgt_valid && arr_wgt_ready;

    wire [ACC_ADDR_W-1:0] cur_acc_addr = {row_grp_q, ch_grp_q};
    wire                  cur_do_accum = accum_en_q || (kt_q != 3'd0);
    wire [META_W-1:0]     cur_meta     = {cur_acc_addr, act_row_mask_q, cur_do_accum};

    q1_sync_fifo #(
        .DATA_WIDTH (WGT_GRP_W),
        .DEPTH      (2)
    ) u_wgt_fifo (
        .clock     (clock),
        .reset     (reset || abort),
        .in_valid  (wgt_rsp_is_hi_q),
        .in_ready  (wgt_fifo_in_ready),
        .in_data   ({wgt_rd_data, wgt_lo_pair_q}),
        .out_valid (wgt_fifo_out_valid),
        .out_ready (arr_issue_fire),
        .out_data  (wgt_fifo_out_data),
        .empty     (wgt_fifo_empty),
        .full      (wgt_fifo_full),
        .count     (wgt_fifo_count)
    );

    q1_core_array #(
        .M_VEC        (M_VEC),
        .N_VEC        (N_VEC),
        .K_GROUP      (K_GROUP),
        .WEIGHT_WIDTH (WEIGHT_WIDTH)
    ) u_core_array (
        .clock              (clock),
        .reset              (reset || abort),
        .act_row_mask       (act_row_mask_q),
        .act_row_data       (act_row_data_q),
        .act_row_scale      (act_row_scale_q),
        .act_row_dequant    (act_row_dequant_q),
        .wgt_valid          (arr_wgt_valid),
        .wgt_ready          (arr_wgt_ready),
        .wgt_group_data     (wgt_fifo_out_data),
        .out_valid          (arr_out_valid),
        .out_ufp32          (arr_out_ufp32),
        .array_busy         (arr_busy),
        .active_issue_pulse (arr_active_pulse)
    );

    q1_sync_fifo #(
        .DATA_WIDTH (META_W),
        .DEPTH      (FIFO_D)
    ) u_meta_fifo (
        .clock     (clock),
        .reset     (reset || abort),
        .in_valid  (arr_issue_fire),
        .in_ready  (meta_in_ready),
        .in_data   (cur_meta),
        .out_valid (meta_out_valid),
        .out_ready (arr_out_valid),
        .out_data  (meta_out_data),
        .empty     (meta_empty),
        .full      (meta_full),
        .count     (meta_count)
    );

    q1_sync_fifo #(
        .DATA_WIDTH (RES_FIFO_W),
        .DEPTH      (FIFO_D)
    ) u_res_fifo (
        .clock     (clock),
        .reset     (reset || abort),
        .in_valid  (arr_out_valid && meta_out_valid),
        .in_ready  (res_in_ready),
        .in_data   ({meta_out_data, arr_out_ufp32}),
        .out_valid (res_out_valid),
        .out_ready (acc_pop_res),
        .out_data  (res_out_data),
        .empty     (res_empty),
        .full      (res_full),
        .count     (res_count)
    );

    wire _unused_fifo_flags = &{
        1'b0, meta_full, res_in_ready, res_full,
        wgt_fifo_in_ready, wgt_fifo_empty, wgt_fifo_full
    };
    assign perf_comp_active = arr_active_pulse && !abort;

    // ------------------------------------------------------------------------
    // Acc Bank 单端口读改写状态机（直接覆盖 1 拍，累加 2 拍：偶拍读 -> 奇拍加写）
    // ------------------------------------------------------------------------
    typedef enum logic {
        ACC_IDLE = 1'b0,
        ACC_WR   = 1'b1
    } acc_state_e;

    acc_state_e               acc_state;
    logic [META_W-1:0]        acc_pend_meta_q;
    logic [RES_DATAW-1:0]     acc_pend_new_q;

    wire [META_W-1:0]         res_head_meta  = res_out_data[RES_DATAW +: META_W];
    wire [RES_DATAW-1:0]      res_head_data  = res_out_data[RES_DATAW-1:0];
    wire [ACC_ADDR_W-1:0]     res_head_addr  = res_head_meta[M_VEC+1 +: ACC_ADDR_W];
    wire [M_VEC-1:0]          res_head_rmask = res_head_meta[1 +: M_VEC];
    wire                      res_head_accum = res_head_meta[0];

    wire [ACC_ADDR_W-1:0]     pend_addr      = acc_pend_meta_q[M_VEC+1 +: ACC_ADDR_W];
    wire [M_VEC-1:0]          pend_rmask     = acc_pend_meta_q[1 +: M_VEC];

    wire acc_direct_wr = (acc_state == ACC_IDLE) && res_out_valid && !res_head_accum && !abort;
    wire acc_start_rd  = (acc_state == ACC_IDLE) && res_out_valid &&  res_head_accum && !abort;
    wire acc_do_rmw_wr = (acc_state == ACC_WR)   && !abort;
    wire acc_pop_res   = acc_direct_wr || acc_start_rd;

    logic [RES_DATAW-1:0] acc_sum_c;
    always_comb begin
        for (int i = 0; i < M_VEC * N_VEC; i++) begin
            acc_sum_c[i*32 +: 32] = ufp32_add(acc_rdata[i*32 +: 32], acc_pend_new_q[i*32 +: 32]);
        end
    end

    assign acc_bank  = acc_bank_q;
    assign acc_en    = acc_do_rmw_wr ? pend_rmask
                     : (acc_direct_wr || acc_start_rd) ? res_head_rmask
                     : {M_VEC{1'b0}};
    assign acc_we    = acc_do_rmw_wr ? pend_rmask
                     : acc_direct_wr ? res_head_rmask
                     : {M_VEC{1'b0}};
    assign acc_addr  = acc_do_rmw_wr ? pend_addr : res_head_addr;
    assign acc_wdata = acc_do_rmw_wr ? acc_sum_c : res_head_data;

    always_ff @(posedge clock) begin
        if (reset || abort) begin
            acc_state       <= ACC_IDLE;
            acc_pend_meta_q <= '0;
            acc_pend_new_q  <= '0;
        end else begin
            case (acc_state)
                ACC_IDLE: begin
                    if (acc_start_rd) begin
                        acc_pend_meta_q <= res_head_meta;
                        acc_pend_new_q  <= res_head_data;
                        acc_state       <= ACC_WR;
                    end
                end
                ACC_WR: begin
                    acc_state <= ACC_IDLE;
                end
                default: acc_state <= ACC_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // Act 后台影子预取 / Wgt 双拍预取 SRAM 读口驱动
    // ------------------------------------------------------------------------
    wire [7:0] pf_row_idx  = {3'd0, act_pf_rg_q, 2'd0} + {6'd0, act_ld_row_q};
    wire       pf_row_en   = (pf_row_idx < rows_m_q);
    wire [6:0] pf_act_blk  = act_slot_base_q
                           + 7'(act_pf_kt_q * act_k_stride_q)
                           + pf_row_idx[6:0];

    assign act_rd_bank     = act_bank_q;
    assign act_data_ren    = (state == C_RUN) && act_pf_busy_q && !act_ld_req_done_q &&
                             pf_row_en && !abort;
    assign act_data_raddr  = {pf_act_blk, act_ld_slice_q};
    assign act_scale_ren   = (state == C_RUN) && act_pf_busy_q && !act_ld_req_done_q &&
                             pf_row_en && (act_ld_slice_q == 3'd0) && !abort;
    assign act_scale_raddr = pf_act_blk;

    // 预留空间检查：当前 FIFO 占用 + 正在返回的 HI 对 < 2 时可发起新的 LO 读
    wire [2:0] wgt_reserved     = {1'b0, wgt_fifo_count} + {2'd0, wgt_rsp_is_hi_q};
    wire       wgt_can_start_lo = (state == C_RUN) && wgt_pf_active_q && !wgt_pf_phase_hi_q &&
                                  (wgt_reserved < 3'd2) && !abort;
    wire       wgt_do_hi        = (state == C_RUN) && wgt_pf_active_q && wgt_pf_phase_hi_q && !abort;
    wire [1:0] wgt_pf_slot      = wgt_slot_base_q + wgt_pf_kt_q[1:0];

    assign wgt_rd_bank          = wgt_bank_q;
    assign wgt_rd_en            = wgt_can_start_lo || wgt_do_hi;
    assign wgt_rd_addr          = {wgt_pf_slot, wgt_pf_cg_q, wgt_pf_phase_hi_q};

    // 行组切换与指令结束判定
    wire last_ch_of_rg  = ({1'b0, ch_grp_q}  + 6'd1 == num_ch_grps_q);
    wire last_rg_of_kt  = ({1'b0, row_grp_q} + 4'd1 == num_row_grps_q);
    wire last_kt        = ({1'b0, kt_q}      + 4'd1 == k_groups_q);
    wire is_last_issue  = last_ch_of_rg && last_rg_of_kt && last_kt;

    wire swap_from_idle = (state == C_RUN) && !act_active_valid_q && shadow_ready_q;
    wire swap_on_issue  = (state == C_RUN) && arr_issue_fire && last_ch_of_rg &&
                          !is_last_issue && shadow_ready_q;
    wire do_shadow_swap = swap_from_idle || swap_on_issue;

    wire k_round_drained = !arr_busy && meta_empty && res_empty && (acc_state == ACC_IDLE);

    // ------------------------------------------------------------------------
    // 主控制状态机（Act 影子预取 + Wgt 双拍预取 + 阵列 II=2 并发发射）
    // ------------------------------------------------------------------------
    always_ff @(posedge clock) begin
        if (reset) begin
            state                <= C_IDLE;
            push_prev_q          <= 1'b0;
            push_next_q          <= 1'b0;
            act_bank_q           <= 1'b0;
            wgt_bank_q           <= 1'b0;
            acc_bank_q           <= 1'b0;
            accum_en_q           <= 1'b0;
            k_groups_q           <= 4'd0;
            rows_m_q             <= 8'd0;
            num_ch_grps_q        <= 6'd0;
            num_row_grps_q       <= 4'd0;
            act_slot_base_q      <= 7'd0;
            act_k_stride_q       <= 7'd0;
            wgt_slot_base_q      <= 2'd0;
            kt_q                 <= 3'd0;
            row_grp_q            <= 3'd0;
            ch_grp_q             <= 5'd0;
            act_active_valid_q   <= 1'b0;
            act_row_mask_q       <= '0;
            act_row_data_q       <= '0;
            act_row_scale_q      <= '0;
            act_row_dequant_q    <= '0;
            act_pf_busy_q        <= 1'b0;
            act_pf_kt_q          <= 3'd0;
            act_pf_rg_q          <= 3'd0;
            act_ld_row_q         <= 2'd0;
            act_ld_slice_q       <= 3'd0;
            act_ld_req_done_q    <= 1'b0;
            act_rsp_valid_q      <= 1'b0;
            act_rsp_row_q        <= 2'd0;
            act_rsp_slice_q      <= 3'd0;
            act_rsp_scale_q      <= 1'b0;
            shadow_ready_q       <= 1'b0;
            shadow_row_mask_q    <= '0;
            shadow_row_data_q    <= '0;
            shadow_row_scale_q   <= '0;
            shadow_row_dequant_q <= '0;
            wgt_pf_active_q      <= 1'b0;
            wgt_pf_kt_q          <= 3'd0;
            wgt_pf_rg_q          <= 3'd0;
            wgt_pf_cg_q          <= 5'd0;
            wgt_pf_phase_hi_q    <= 1'b0;
            wgt_lo_pair_q        <= '0;
            wgt_rsp_is_lo_q      <= 1'b0;
            wgt_rsp_is_hi_q      <= 1'b0;
        end else if (abort) begin
            state              <= C_IDLE;
            act_active_valid_q <= 1'b0;
            act_pf_busy_q      <= 1'b0;
            shadow_ready_q     <= 1'b0;
            act_rsp_valid_q    <= 1'b0;
            wgt_pf_active_q    <= 1'b0;
            wgt_pf_phase_hi_q  <= 1'b0;
            wgt_rsp_is_lo_q    <= 1'b0;
            wgt_rsp_is_hi_q    <= 1'b0;
        end else begin
            // 1 拍延迟 Act SRAM 返回写入影子行缓冲
            if (act_rsp_valid_q) begin
                shadow_row_data_q[(act_rsp_row_q * K_GROUP * 8 + act_rsp_slice_q * 128) +: 128]
                    <= act_data_rdata;
                if (act_rsp_scale_q) begin
                    shadow_row_scale_q[act_rsp_row_q * 32 +: 32] <= act_scale_rdata;
                    shadow_row_dequant_q[act_rsp_row_q]          <= act_dequant_rdata;
                end
            end
            act_rsp_valid_q <= act_data_ren;
            act_rsp_row_q   <= act_ld_row_q;
            act_rsp_slice_q <= act_ld_slice_q;
            act_rsp_scale_q <= act_scale_ren;

            // 1 拍延迟 Wgt SRAM 返回采样（HI 对直接组合拼装压入 u_wgt_fifo）
            if (wgt_rsp_is_lo_q) begin
                wgt_lo_pair_q <= wgt_rd_data;
            end
            wgt_rsp_is_lo_q <= wgt_can_start_lo;
            wgt_rsp_is_hi_q <= wgt_do_hi;

            case (state)
                C_IDLE: begin
                    if (issue_fire) begin
                        push_prev_q     <= fifo_data[6];
                        push_next_q     <= fifo_data[7];
                        act_bank_q      <= fifo_data[8];
                        wgt_bank_q      <= fifo_data[9];
                        acc_bank_q      <= fifo_data[10];
                        accum_en_q      <= fifo_data[11];
                        k_groups_q      <= fifo_data[15:12];
                        rows_m_q        <= fifo_data[23:16];
                        num_ch_grps_q   <= 6'((fifo_data[31:24] + 8'd3) >> 2);
                        num_row_grps_q  <= 4'((fifo_data[23:16] + 8'd3) >> 2);
                        act_slot_base_q <= fifo_data[38:32];
                        act_k_stride_q  <= fifo_data[46:40];
                        wgt_slot_base_q <= fifo_data[49:48];
                        kt_q            <= 3'd0;
                        row_grp_q       <= 3'd0;
                        ch_grp_q        <= 5'd0;

                        if (head_opcode == Q1_OP_SYNC) begin
                            state <= C_RETIRE;
                        end else begin
                            act_active_valid_q   <= 1'b0;
                            act_pf_busy_q        <= 1'b1;
                            act_pf_kt_q          <= 3'd0;
                            act_pf_rg_q          <= 3'd0;
                            act_ld_row_q         <= 2'd0;
                            act_ld_slice_q       <= 3'd0;
                            act_ld_req_done_q    <= 1'b0;
                            shadow_ready_q       <= 1'b0;
                            shadow_row_mask_q    <= '0;
                            wgt_pf_active_q      <= 1'b1;
                            wgt_pf_kt_q          <= 3'd0;
                            wgt_pf_rg_q          <= 3'd0;
                            wgt_pf_cg_q          <= 5'd0;
                            wgt_pf_phase_hi_q    <= 1'b0;
                            state                <= C_RUN;
                        end
                    end
                end

                C_RUN: begin
                    // ---- 子单元 1：Wgt 双拍预取器 ----
                    if (wgt_can_start_lo) begin
                        wgt_pf_phase_hi_q <= 1'b1;
                    end else if (wgt_do_hi) begin
                        wgt_pf_phase_hi_q <= 1'b0;
                        if ({1'b0, wgt_pf_cg_q} + 6'd1 == num_ch_grps_q) begin
                            wgt_pf_cg_q <= 5'd0;
                            if ({1'b0, wgt_pf_rg_q} + 4'd1 == num_row_grps_q) begin
                                wgt_pf_rg_q <= 3'd0;
                                if ({1'b0, wgt_pf_kt_q} + 4'd1 == k_groups_q) begin
                                    wgt_pf_active_q <= 1'b0;
                                end else begin
                                    wgt_pf_kt_q <= wgt_pf_kt_q + 3'd1;
                                end
                            end else begin
                                wgt_pf_rg_q <= wgt_pf_rg_q + 3'd1;
                            end
                        end else begin
                            wgt_pf_cg_q <= wgt_pf_cg_q + 5'd1;
                        end
                    end

                    // ---- 子单元 2：Act 后台影子预取器 ----
                    if (act_pf_busy_q) begin
                        if (!act_ld_req_done_q) begin
                            if (pf_row_en) begin
                                shadow_row_mask_q[act_ld_row_q] <= 1'b1;
                                if (act_ld_slice_q == 3'd7) begin
                                    act_ld_slice_q <= 3'd0;
                                    if (act_ld_row_q == 2'd3) begin
                                        act_ld_req_done_q <= 1'b1;
                                    end else begin
                                        act_ld_row_q <= act_ld_row_q + 2'd1;
                                    end
                                end else begin
                                    act_ld_slice_q <= act_ld_slice_q + 3'd1;
                                end
                            end else begin
                                // 尾部空行：前一有效行末切片恰在本拍落盘，立即就绪
                                act_ld_req_done_q <= 1'b1;
                                act_pf_busy_q     <= 1'b0;
                                shadow_ready_q    <= 1'b1;
                            end
                        end else begin
                            // 4 行满组末切片恰在本拍落盘，立即就绪
                            act_pf_busy_q  <= 1'b0;
                            shadow_ready_q <= 1'b1;
                        end
                    end

                    // ---- 子单元 3：影子行切入活跃行并启动下一组后台预取 ----
                    if (do_shadow_swap) begin
                        act_row_mask_q     <= shadow_row_mask_q;
                        act_row_data_q     <= shadow_row_data_q;
                        act_row_scale_q    <= shadow_row_scale_q;
                        act_row_dequant_q  <= shadow_row_dequant_q;
                        act_active_valid_q <= 1'b1;
                        shadow_ready_q     <= 1'b0;

                        if ({1'b0, act_pf_rg_q} + 4'd1 == num_row_grps_q) begin
                            if ({1'b0, act_pf_kt_q} + 4'd1 == k_groups_q) begin
                                act_pf_busy_q <= 1'b0;
                            end else begin
                                act_pf_kt_q       <= act_pf_kt_q + 3'd1;
                                act_pf_rg_q       <= 3'd0;
                                act_pf_busy_q     <= 1'b1;
                                act_ld_row_q      <= 2'd0;
                                act_ld_slice_q    <= 3'd0;
                                act_ld_req_done_q <= 1'b0;
                                shadow_row_mask_q <= '0;
                            end
                        end else begin
                            act_pf_rg_q       <= act_pf_rg_q + 3'd1;
                            act_pf_busy_q     <= 1'b1;
                            act_ld_row_q      <= 2'd0;
                            act_ld_slice_q    <= 3'd0;
                            act_ld_req_done_q <= 1'b0;
                            shadow_row_mask_q <= '0;
                        end
                    end

                    // ---- 子单元 4：阵列发射索引推进 ----
                    if (arr_issue_fire) begin
                        if (last_ch_of_rg) begin
                            ch_grp_q <= 5'd0;
                            if (is_last_issue) begin
                                act_active_valid_q <= 1'b0;
                                state              <= C_DRAIN;
                            end else begin
                                if (last_rg_of_kt) begin
                                    row_grp_q <= 3'd0;
                                    kt_q      <= kt_q + 3'd1;
                                end else begin
                                    row_grp_q <= row_grp_q + 3'd1;
                                end
                                if (!shadow_ready_q) begin
                                    act_active_valid_q <= 1'b0;
                                end
                            end
                        end else begin
                            ch_grp_q <= ch_grp_q + 5'd1;
                        end
                    end
                end

                C_DRAIN: begin
                    // 整条 GEMM 末尾排空：等待最后一笔 Acc 写回完成再退休发令牌
                    if (k_round_drained) begin
                        state <= C_RETIRE;
                    end
                end

                C_RETIRE: begin
                    state <= C_IDLE;
                end

                default: state <= C_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
