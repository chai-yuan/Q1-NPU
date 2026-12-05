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
  - 激活读取：按行组从 Act Bank 单读口顺序读入当前 4 行激活与缩放因子至行缓冲
  - 权重双宏预取：从 Wgt Bank 偶/奇两颗 1RW 宏同读 288-bit，2 拍凑齐 4 通道
    576-bit 送入微阵列列向广播
  - Acc Bank 单端口读写交替与写回跟踪：独占所选 Acc Bank 的 4 颗行宏，偶拍 4 宏同读
    旧部分和（首轮且 accum_en == 0 时跳过累加直接覆盖），奇拍 4 宏同写新 uFP32 部分和；
    每次向微阵列发射握手时将 {acc_addr, row_mask, do_accum} 压入内部保序小 FIFO，
    随微阵列结果按序弹出确定写回位置与掩码（acc_bank 在整条 GEMM 期间单独锁存）
  - 跨 K 轮同地址 RAW 防护：同一 K 轮内各通道组全流水发射，每轮 K 边界等待该轮最后一笔
    Acc 写回完成后再启动下一轮 K，避免 M/N 较小时跨轮读取尚未写回的旧部分和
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

    localparam int unsigned META_W    = ACC_ADDR_W + M_VEC + 1; // 8 + 4 + 1 = 13
    localparam int unsigned RES_DATAW = M_VEC * N_VEC * 32;     // 512
    localparam int unsigned RES_FIFO_W = META_W + RES_DATAW;    // 525
    localparam int unsigned FIFO_D    = 16;

    typedef enum logic [2:0] {
        C_IDLE      = 3'd0,
        C_LOAD_ACT  = 3'd1,
        C_WGT_RD_LO = 3'd2,
        C_WGT_RD_HI = 3'd3,
        C_ISSUE_ARR = 3'd4,
        C_DRAIN_K   = 3'd5,
        C_RETIRE    = 3'd6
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
    logic [5:0] num_ch_grps_q; // ceil(cols_n / 4), 1..32
    logic [3:0] num_row_grps_q; // ceil(rows_m / 4), 1..8
    logic [6:0] act_slot_base_q;
    logic [6:0] act_k_stride_q;
    logic [1:0] wgt_slot_base_q;

    // 循环索引
    logic [2:0] kt_q;
    logic [2:0] row_grp_q;
    logic [4:0] ch_grp_q;

    // Act 行缓冲加载状态
    logic [1:0]                 act_ld_row_q;
    logic [2:0]                 act_ld_slice_q;
    logic                       act_ld_req_done_q;
    logic                       act_rsp_valid_q;
    logic [1:0]                 act_rsp_row_q;
    logic [2:0]                 act_rsp_slice_q;
    logic                       act_rsp_scale_q;

    logic [M_VEC-1:0]           act_row_mask_q;
    logic [(M_VEC*K_GROUP*8)-1:0] act_row_data_q;
    logic [(M_VEC*32)-1:0]      act_row_scale_q;
    logic [M_VEC-1:0]           act_row_dequant_q;

    // 权重双宏拼装缓冲
    logic [(2*WEIGHT_WIDTH)-1:0] wgt_lo_pair_q;
    logic [(2*WEIGHT_WIDTH)-1:0] wgt_hi_pair_q;
    logic                        wgt_rsp_is_lo_q;
    logic                        wgt_rsp_is_hi_q;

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

    // 发射前确保结果 FIFO 预留空间足够容纳所有在途计算
    wire [5:0] total_outstanding = {1'b0, meta_count} + {1'b0, res_count};
    wire       can_reserve_issue = (total_outstanding < 6'(FIFO_D - 2)) && meta_in_ready;
    wire       arr_wgt_valid     = (state == C_ISSUE_ARR) && !wgt_rsp_is_hi_q && !abort && can_reserve_issue;
    wire       arr_issue_fire    = arr_wgt_valid && arr_wgt_ready;

    wire [ACC_ADDR_W-1:0] cur_acc_addr = {row_grp_q, ch_grp_q};
    wire                  cur_do_accum = accum_en_q || (kt_q != 3'd0);
    wire [META_W-1:0]     cur_meta     = {cur_acc_addr, act_row_mask_q, cur_do_accum};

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
        .wgt_group_data     ({wgt_hi_pair_q, wgt_lo_pair_q}),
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

    wire _unused_fifo_flags = &{1'b0, meta_full, res_in_ready, res_full};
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
    // Act / Wgt SRAM 读口驱动
    // ------------------------------------------------------------------------
    wire [7:0] cur_row_idx  = {3'd0, row_grp_q, 2'd0} + {6'd0, act_ld_row_q};
    wire       cur_row_en   = (cur_row_idx < rows_m_q);
    wire [6:0] cur_act_blk  = act_slot_base_q
                            + 7'(kt_q * act_k_stride_q)
                            + cur_row_idx[6:0];

    assign act_rd_bank     = act_bank_q;
    assign act_data_ren    = (state == C_LOAD_ACT) && !act_ld_req_done_q && cur_row_en && !abort;
    assign act_data_raddr  = {cur_act_blk, act_ld_slice_q};
    assign act_scale_ren   = (state == C_LOAD_ACT) && !act_ld_req_done_q && cur_row_en &&
                             (act_ld_slice_q == 3'd0) && !abort;
    assign act_scale_raddr = cur_act_blk;

    wire [1:0] cur_wgt_slot = wgt_slot_base_q + kt_q[1:0];
    assign wgt_rd_bank      = wgt_bank_q;
    assign wgt_rd_en        = ((state == C_WGT_RD_LO) || (state == C_WGT_RD_HI)) && !abort;
    assign wgt_rd_addr      = {cur_wgt_slot, ch_grp_q, (state == C_WGT_RD_HI)};

    wire k_round_drained = !arr_busy && meta_empty && res_empty && (acc_state == ACC_IDLE);

    // ------------------------------------------------------------------------
    // 主控制状态机
    // ------------------------------------------------------------------------
    always_ff @(posedge clock) begin
        if (reset) begin
            state             <= C_IDLE;
            push_prev_q       <= 1'b0;
            push_next_q       <= 1'b0;
            act_bank_q        <= 1'b0;
            wgt_bank_q        <= 1'b0;
            acc_bank_q        <= 1'b0;
            accum_en_q        <= 1'b0;
            k_groups_q        <= 4'd0;
            rows_m_q          <= 8'd0;
            num_ch_grps_q     <= 6'd0;
            num_row_grps_q    <= 4'd0;
            act_slot_base_q   <= 7'd0;
            act_k_stride_q    <= 7'd0;
            wgt_slot_base_q   <= 2'd0;
            kt_q              <= 3'd0;
            row_grp_q         <= 3'd0;
            ch_grp_q          <= 5'd0;
            act_ld_row_q      <= 2'd0;
            act_ld_slice_q    <= 3'd0;
            act_ld_req_done_q <= 1'b0;
            act_rsp_valid_q   <= 1'b0;
            act_rsp_row_q     <= 2'd0;
            act_rsp_slice_q   <= 3'd0;
            act_rsp_scale_q   <= 1'b0;
            act_row_mask_q    <= '0;
            act_row_data_q    <= '0;
            act_row_scale_q   <= '0;
            act_row_dequant_q <= '0;
            wgt_lo_pair_q     <= '0;
            wgt_hi_pair_q     <= '0;
            wgt_rsp_is_lo_q   <= 1'b0;
            wgt_rsp_is_hi_q   <= 1'b0;
        end else if (abort) begin
            state           <= C_IDLE;
            act_rsp_valid_q <= 1'b0;
            wgt_rsp_is_lo_q <= 1'b0;
            wgt_rsp_is_hi_q <= 1'b0;
        end else begin
            // 1 拍延迟 Act SRAM 返回采样
            if (act_rsp_valid_q) begin
                act_row_data_q[(act_rsp_row_q * K_GROUP * 8 + act_rsp_slice_q * 128) +: 128]
                    <= act_data_rdata;
                if (act_rsp_scale_q) begin
                    act_row_scale_q[act_rsp_row_q * 32 +: 32] <= act_scale_rdata;
                    act_row_dequant_q[act_rsp_row_q]          <= act_dequant_rdata;
                end
            end
            act_rsp_valid_q <= act_data_ren;
            act_rsp_row_q   <= act_ld_row_q;
            act_rsp_slice_q <= act_ld_slice_q;
            act_rsp_scale_q <= act_scale_ren;

            // 1 拍延迟 Wgt SRAM 返回采样
            if (wgt_rsp_is_lo_q) wgt_lo_pair_q <= wgt_rd_data;
            if (wgt_rsp_is_hi_q) wgt_hi_pair_q <= wgt_rd_data;
            wgt_rsp_is_lo_q <= (state == C_WGT_RD_LO);
            wgt_rsp_is_hi_q <= (state == C_WGT_RD_HI);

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
                            act_ld_row_q      <= 2'd0;
                            act_ld_slice_q    <= 3'd0;
                            act_ld_req_done_q <= 1'b0;
                            act_row_mask_q    <= '0;
                            act_row_data_q    <= '0;
                            act_row_scale_q   <= '0;
                            act_row_dequant_q <= '0;
                            state             <= C_LOAD_ACT;
                        end
                    end
                end

                C_LOAD_ACT: begin
                    if (!act_ld_req_done_q) begin
                        if (cur_row_en) begin
                            act_row_mask_q[act_ld_row_q] <= 1'b1;
                        end
                        if (act_ld_slice_q == 3'd7 || !cur_row_en) begin
                            act_ld_slice_q <= 3'd0;
                            if (act_ld_row_q == 2'd3) begin
                                act_ld_req_done_q <= 1'b1;
                            end else begin
                                act_ld_row_q <= act_ld_row_q + 2'd1;
                            end
                        end else begin
                            act_ld_slice_q <= act_ld_slice_q + 3'd1;
                        end
                    end else if (!act_rsp_valid_q) begin
                        ch_grp_q <= 5'd0;
                        state    <= C_WGT_RD_LO;
                    end
                end

                C_WGT_RD_LO: begin
                    state <= C_WGT_RD_HI;
                end

                C_WGT_RD_HI: begin
                    state <= C_ISSUE_ARR;
                end

                C_ISSUE_ARR: begin
                    // 等 wgt_hi_pair_q 采样完成后即可向阵列发射
                    if (!wgt_rsp_is_hi_q && arr_issue_fire) begin
                        if ({1'b0, ch_grp_q} + 6'd1 == num_ch_grps_q) begin
                            if ({1'b0, row_grp_q} + 4'd1 == num_row_grps_q) begin
                                state <= C_DRAIN_K;
                            end else begin
                                row_grp_q         <= row_grp_q + 3'd1;
                                act_ld_row_q      <= 2'd0;
                                act_ld_slice_q    <= 3'd0;
                                act_ld_req_done_q <= 1'b0;
                                act_row_mask_q    <= '0;
                                act_row_data_q    <= '0;
                                act_row_scale_q   <= '0;
                                act_row_dequant_q <= '0;
                                state             <= C_LOAD_ACT;
                            end
                        end else begin
                            ch_grp_q <= ch_grp_q + 5'd1;
                            state    <= C_WGT_RD_LO;
                        end
                    end
                end

                C_DRAIN_K: begin
                    // K 轮边界排空：等待本轮最后一笔 Acc 写回完成
                    if (k_round_drained) begin
                        if ({1'b0, kt_q} + 4'd1 == k_groups_q) begin
                            state <= C_RETIRE;
                        end else begin
                            kt_q              <= kt_q + 3'd1;
                            row_grp_q         <= 3'd0;
                            act_ld_row_q      <= 2'd0;
                            act_ld_slice_q    <= 3'd0;
                            act_ld_req_done_q <= 1'b0;
                            act_row_mask_q    <= '0;
                            act_row_data_q    <= '0;
                            act_row_scale_q   <= '0;
                            act_row_dequant_q <= '0;
                            state             <= C_LOAD_ACT;
                        end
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
