`default_nettype none

/*
============================================================================
q1_load_engine (Q1-NPU v3 外部数据搬运与输入量化执行引擎)
----------------------------------------------------------------------------
模块职责：
- 从 Load FIFO 顺序取出 OP_LOAD 与目标为 Load 队列的 OP_SYNC 指令，在满足
  信号量 pop_prev / pop_next 原子条件后启动执行，指令退休时发布对应 push 令牌。
- 通过 64-bit Load DMA 读通道按 2D 步长 (dram_addr / dram_stride) 读取外部数据，
  并按 dst_target 路由至片上目标存储体：
  - WGT：将紧密排列的 18B/通道 Q1_0 权重经 64b -> 144b 拼装写入指定 Wgt Bank
    的奇/偶 1RW 宏，末尾不足 4 通道整组的部分自动写零补齐。dram_stride 为 0 时，
    DDR 相邻 K 块的步长为 align_up(18*N, 8)，块内维持 18B 紧排
  - ACT：经内部 q1_input_quantizer 完成 BF16 在线动态量化、INT8 直通或
    Q8_G128 解包，按 act_k_stride 写入指定 Act Bank 数据宏与 Scale 表
  - AUX_MAT / AUX_SCALE_BIAS：拼装 128-bit 字并写入指定 Aux Bank 对应地址区
    （AUX_MAT 的默认 DDR 行步长为 align_up(2*N, 8)）
  - PWL_LUT：连续读取 264B (33 拍 64-bit) 写入全局 66x32b PWL 系数寄存器组
- 对外输出 load_busy、insn_retire 脉冲以及 perf_load_busy 性能计数使能；
  abort 拉高时停止启动新指令并禁止退休或发布信号量。
============================================================================
*/
module q1_load_engine #(
    parameter int unsigned ADDR_WIDTH      = 32,
    parameter int unsigned DMA_DATA_WIDTH  = 64,
    parameter int unsigned DMA_LEN_WIDTH   = 16,
    parameter int unsigned INSN_WIDTH      = 128,
    parameter int unsigned WEIGHT_WIDTH    = 144,
    parameter int unsigned WGT_CH_ADDR_W   = 9,
    parameter int unsigned ACT_DATA_ADDR_W = 10,
    parameter int unsigned ACT_BLK_ADDR_W  = 7,
    parameter int unsigned AUX_ADDR_W      = 10,
    parameter int unsigned PWL_PAIR_ADDR_W = 6
) (
    input  wire                        clock,
    input  wire                        reset,
    input  wire                        abort,

    // 来自 Load FIFO 的 128-bit 指令输入接口
    input  wire                        fifo_valid,
    output wire                        fifo_ready,
    input  wire [INSN_WIDTH-1:0]       fifo_data,

    // 环形信号量握手接口 (prev = Store, next = Compute)
    input  wire                        sem_prev_avail,
    input  wire                        sem_next_avail,
    output wire                        sem_pop_prev,
    output wire                        sem_pop_next,
    output wire                        sem_push_prev,
    output wire                        sem_push_next,

    // 引擎状态与性能计数接口
    output wire                        busy,
    output wire                        insn_retire,
    output wire                        perf_load_busy,

    // 外部内存 64-bit 突发读接口（低优先级 Load 通道）
    output wire                        rd_cmd_valid,
    input  wire                        rd_cmd_ready,
    output wire [ADDR_WIDTH-1:0]       rd_cmd_addr,
    output wire [DMA_LEN_WIDTH-1:0]    rd_cmd_len,

    input  wire                        rd_data_valid,
    output wire                        rd_data_ready,
    input  wire [DMA_DATA_WIDTH-1:0]   rd_data,
    input  wire                        rd_data_last,
    input  wire                        rd_err,

    // Wgt SRAM 写口（wgt_wr_addr[0] 选奇偶宏，高位选宏内地址）
    output wire                        wgt_wr_bank,
    output wire                        wgt_wr_en,
    output wire [WGT_CH_ADDR_W-1:0]    wgt_wr_addr,
    output wire [WEIGHT_WIDTH-1:0]     wgt_wr_data,

    // Act SRAM 数据宏与 Scale 表写口
    output wire                        act_wr_bank,
    output wire                        act_data_wen,
    output wire [ACT_DATA_ADDR_W-1:0]  act_data_waddr,
    output wire [127:0]                act_data_wdata,
    output wire                        act_scale_wen,
    output wire [ACT_BLK_ADDR_W-1:0]   act_scale_waddr,
    output wire [31:0]                 act_scale_wdata,
    output wire                        act_dequant_wdata,

    // Aux SRAM 写口（128-bit 字加字节写掩码）
    output wire                        aux_wr_bank,
    output wire                        aux_wr_en,
    output wire [AUX_ADDR_W-1:0]       aux_wr_addr,
    output wire [127:0]                aux_wr_data,
    output wire [15:0]                 aux_wr_wstrb,

    // 全局 PWL LUT 写口（每拍写入相邻 2 项 {entry_hi, entry_lo}）
    output wire                        pwl_wr_en,
    output wire [PWL_PAIR_ADDR_W-1:0]  pwl_wr_pair_addr,
    output wire [63:0]                 pwl_wr_data
);
    import q1_pkg::*;

    wire _unused_rd_err = &{1'b0, rd_err};

    typedef enum logic [2:0] {
        L_IDLE       = 3'd0,
        L_ISSUE_DMA  = 3'd1,
        L_RECV_WGT   = 3'd2,
        L_WGT_PAD    = 3'd3,
        L_RECV_ACT   = 3'd4,
        L_RECV_AUX   = 3'd5,
        L_RECV_PWL   = 3'd6,
        L_RETIRE     = 3'd7
    } load_state_e;

    load_state_e            state;

    // 锁存的指令字段
    logic                   push_prev_q;
    logic                   push_next_q;
    logic [2:0]             dst_target_q;
    logic                   dst_bank_q;
    logic [1:0]             src_fmt_q;
    logic [7:0]             sram_slot_q;
    logic [7:0]             count_outer_q;
    logic [15:0]            count_inner_q;
    logic [7:0]             act_k_stride_q;
    logic [ADDR_WIDTH-1:0]  outer_base_q;
    logic [ADDR_WIDTH-1:0]  outer_stride_q;
    logic [ADDR_WIDTH-1:0]  dram_stride_q;

    // 外层与内层循环进度
    logic [7:0]             outer_idx_q;
    logic [7:0]             inner_idx_q;
    logic [ADDR_WIDTH-1:0]  cur_dma_addr_q;
    logic [DMA_LEN_WIDTH-1:0] cur_dma_len_q;

    // 权重 64b -> 144b 拼装缓存（最多暂存 25 字节 = 200 bit）
    logic [199:0]           wgt_gear_buf_q;
    logic [4:0]             wgt_gear_bytes_q;
    logic [7:0]             wgt_chan_idx_q;
    logic [7:0]             wgt_pad_end_q;
    logic                   wgt_dma_done_q;

    // Aux 64b -> 128b 拼装缓存
    logic [63:0]            aux_lo_q;
    logic                   aux_has_lo_q;
    logic [4:0]             aux_word_idx_q;

    // PWL 拍计数
    logic [5:0]             pwl_beat_q;

    // 队头指令信号量原子检查
    wire       head_pop_prev = fifo_data[4];
    wire       head_pop_next = fifo_data[5];
    wire [3:0] head_opcode   = fifo_data[3:0];
    wire       sem_can_issue = (!head_pop_prev || sem_prev_avail) &&
                               (!head_pop_next || sem_next_avail);
    wire       issue_fire    = (state == L_IDLE) && !abort && fifo_valid && sem_can_issue;

    assign fifo_ready    = issue_fire;
    assign sem_pop_prev  = issue_fire && head_pop_prev;
    assign sem_pop_next  = issue_fire && head_pop_next;

    wire retire_fire     = (state == L_RETIRE) && !abort;
    assign sem_push_prev = retire_fire && push_prev_q;
    assign sem_push_next = retire_fire && push_next_q;
    assign insn_retire   = retire_fire;
    assign busy          = (state != L_IDLE);
    assign perf_load_busy = (state == L_ISSUE_DMA) || (state == L_RECV_WGT) ||
                            (state == L_RECV_ACT)  || (state == L_RECV_AUX) ||
                            (state == L_RECV_PWL);

    // 子模块：激活流式动态量化器
    wire        q_blk_start = (state == L_ISSUE_DMA) && (dst_target_q == Q1_DST_ACT) &&
                              rd_cmd_valid && rd_cmd_ready;
    wire        q_blk_busy;
    wire        q_blk_done;
    wire        q_in_ready;
    wire        q_slice_valid;
    wire [2:0]  q_slice_idx;
    wire [127:0] q_slice_data;
    wire        q_scale_valid;
    wire [31:0] q_scale_ufp32;
    wire        q_dequant_en;

    q1_input_quantizer #(
        .DMA_DATA_WIDTH (DMA_DATA_WIDTH)
    ) u_input_quantizer (
        .clock           (clock),
        .reset           (reset || abort),
        .blk_start       (q_blk_start),
        .cfg_src_fmt     (src_fmt_q),
        .blk_busy        (q_blk_busy),
        .blk_done        (q_blk_done),
        .in_valid        ((state == L_RECV_ACT) && rd_data_valid),
        .in_ready        (q_in_ready),
        .in_data         (rd_data),
        .out_slice_valid (q_slice_valid),
        .out_slice_ready (1'b1),
        .out_slice_idx   (q_slice_idx),
        .out_slice_data  (q_slice_data),
        .out_scale_valid (q_scale_valid),
        .out_scale_ready (1'b1),
        .out_scale_ufp32 (q_scale_ufp32),
        .out_dequant_en  (q_dequant_en)
    );
    wire _unused_q_busy = q_blk_busy;

    // 各类目标的 DMA 读拍数与默认步长辅助计算
    wire [15:0] wgt_beats_per_tile = ((count_inner_q * 16'd18) + 16'd7) >> 3;
    wire [15:0] aux_beats_per_row  = (count_inner_q + 16'd3) >> 2;
    wire [15:0] act_beats_per_grp  = (src_fmt_q == Q1_ACT_FMT_BF16)    ? 16'd32
                                   : (src_fmt_q == Q1_ACT_FMT_Q8_G128) ? 16'd17
                                   :                                     16'd16;

    wire [ADDR_WIDTH-1:0] act_stride_128 = ADDR_WIDTH'(count_inner_q) << 7;
    wire [ADDR_WIDTH-1:0] default_act_stride = (src_fmt_q == Q1_ACT_FMT_BF16)
                                              ? (act_stride_128 << 1)
                                              : (src_fmt_q == Q1_ACT_FMT_Q8_G128)
                                                ? act_stride_128 + (ADDR_WIDTH'(count_inner_q) << 3)
                                                : act_stride_128;
    wire [ADDR_WIDTH-1:0] default_outer_stride = (dst_target_q == Q1_DST_ACT)
                                                ? default_act_stride
                                                : (dst_target_q == Q1_DST_WGT)
                                                  ? ADDR_WIDTH'({wgt_beats_per_tile, 3'd0})
                                                  : ADDR_WIDTH'({aux_beats_per_row, 3'd0});
    wire [ADDR_WIDTH-1:0] next_outer_addr = outer_base_q + outer_stride_q;

    // DMA 命令与数据握手
    assign rd_cmd_valid  = (state == L_ISSUE_DMA) && !abort;
    assign rd_cmd_addr   = cur_dma_addr_q;
    assign rd_cmd_len    = cur_dma_len_q;

    wire wgt_can_emit    = (wgt_gear_bytes_q >= 5'd18) && (wgt_chan_idx_q < count_inner_q[7:0]);
    // A record written to SRAM frees 18 bytes before the incoming beat is appended.
    wire wgt_need_beat   = !wgt_dma_done_q && (wgt_can_emit || wgt_gear_bytes_q < 5'd18);
    wire [199:0] wgt_rem_data = wgt_can_emit ? (wgt_gear_buf_q >> WEIGHT_WIDTH) : wgt_gear_buf_q;
    wire [4:0] wgt_rem_bytes = wgt_can_emit ? wgt_gear_bytes_q - 5'd18 : wgt_gear_bytes_q;

    assign rd_data_ready = !abort && (
        ((state == L_RECV_WGT) && wgt_need_beat) ||
        ((state == L_RECV_ACT) && q_in_ready)    ||
        (state == L_RECV_AUX)                    ||
        (state == L_RECV_PWL)
    );

    // Wgt SRAM 写口驱动
    wire [1:0] wgt_cur_slot = sram_slot_q[1:0] + outer_idx_q[1:0];
    assign wgt_wr_bank = dst_bank_q;
    assign wgt_wr_en   = !abort && (
        ((state == L_RECV_WGT) && wgt_can_emit) ||
        ((state == L_WGT_PAD)  && (wgt_chan_idx_q < wgt_pad_end_q))
    );
    assign wgt_wr_addr = {wgt_cur_slot, wgt_chan_idx_q[6:0]};
    assign wgt_wr_data = (state == L_WGT_PAD) ? {WEIGHT_WIDTH{1'b0}} : wgt_gear_buf_q[WEIGHT_WIDTH-1:0];

    // Act SRAM 写口驱动
    wire [6:0] act_cur_blk = sram_slot_q[6:0]
                           + 7'(inner_idx_q[6:0] * act_k_stride_q[6:0])
                           + outer_idx_q[6:0];
    assign act_wr_bank       = dst_bank_q;
    assign act_data_wen      = !abort && (state == L_RECV_ACT) && q_slice_valid;
    assign act_data_waddr    = {act_cur_blk, q_slice_idx};
    assign act_data_wdata    = q_slice_data;
    assign act_scale_wen     = !abort && (state == L_RECV_ACT) && q_scale_valid;
    assign act_scale_waddr   = act_cur_blk;
    assign act_scale_wdata   = q_scale_ufp32;
    assign act_dequant_wdata = q_dequant_en;

    // Aux SRAM 写口驱动
    wire aux_beat_fire  = (state == L_RECV_AUX) && rd_data_valid && rd_data_ready;
    wire aux_emit_pair  = aux_beat_fire && aux_has_lo_q;
    wire aux_emit_odd   = aux_beat_fire && !aux_has_lo_q && rd_data_last;
    wire [AUX_ADDR_W-1:0] aux_target_addr = (dst_target_q == Q1_DST_AUX_MAT)
                                          ? {1'b0, outer_idx_q[4:0], aux_word_idx_q[3:0]}
                                          : (src_fmt_q[0]
                                             ? (10'd528 + {6'd0, aux_word_idx_q[3:0]})
                                             : (10'd512 + {6'd0, aux_word_idx_q[3:0]}));

    assign aux_wr_bank  = dst_bank_q;
    assign aux_wr_en    = !abort && (aux_emit_pair || aux_emit_odd);
    assign aux_wr_addr  = aux_target_addr;
    assign aux_wr_data  = aux_emit_pair ? {rd_data, aux_lo_q} : {64'd0, rd_data};
    assign aux_wr_wstrb = aux_emit_pair ? 16'hFFFF : 16'h00FF;

    // PWL LUT 写口驱动
    assign pwl_wr_en        = !abort && (state == L_RECV_PWL) && rd_data_valid && rd_data_ready;
    assign pwl_wr_pair_addr = pwl_beat_q;
    assign pwl_wr_data      = rd_data;

    always_ff @(posedge clock) begin
        if (reset) begin
            state            <= L_IDLE;
            push_prev_q      <= 1'b0;
            push_next_q      <= 1'b0;
            dst_target_q     <= 3'd0;
            dst_bank_q       <= 1'b0;
            src_fmt_q        <= 2'd0;
            sram_slot_q      <= 8'd0;
            count_outer_q    <= 8'd0;
            count_inner_q    <= 16'd0;
            act_k_stride_q   <= 8'd0;
            outer_base_q     <= '0;
            outer_stride_q   <= '0;
            dram_stride_q    <= '0;
            outer_idx_q      <= 8'd0;
            inner_idx_q      <= 8'd0;
            cur_dma_addr_q   <= '0;
            cur_dma_len_q    <= '0;
            wgt_gear_buf_q   <= '0;
            wgt_gear_bytes_q <= 5'd0;
            wgt_chan_idx_q   <= 8'd0;
            wgt_pad_end_q    <= 8'd0;
            wgt_dma_done_q   <= 1'b0;
            aux_lo_q         <= 64'd0;
            aux_has_lo_q     <= 1'b0;
            aux_word_idx_q   <= 5'd0;
            pwl_beat_q       <= 6'd0;
        end else if (abort) begin
            state <= L_IDLE;
        end else begin
            case (state)
                L_IDLE: begin
                    if (issue_fire) begin
                        push_prev_q    <= fifo_data[6];
                        push_next_q    <= fifo_data[7];
                        dst_target_q   <= fifo_data[10:8];
                        dst_bank_q     <= fifo_data[11];
                        src_fmt_q      <= fifo_data[13:12];
                        sram_slot_q    <= fifo_data[23:16];
                        count_outer_q  <= fifo_data[31:24];
                        count_inner_q  <= fifo_data[47:32];
                        act_k_stride_q <= fifo_data[55:48];
                        outer_base_q   <= fifo_data[95:64];
                        dram_stride_q  <= fifo_data[127:96];
                        outer_idx_q    <= 8'd0;
                        inner_idx_q    <= 8'd0;

                        if (head_opcode == Q1_OP_SYNC) begin
                            state <= L_RETIRE;
                        end else begin
                            cur_dma_addr_q <= fifo_data[95:64];
                            case (fifo_data[10:8])
                                Q1_DST_WGT:            cur_dma_len_q <= ((fifo_data[47:32] * 16'd18) + 16'd7) >> 3;
                                Q1_DST_ACT:            cur_dma_len_q <= (fifo_data[13:12] == Q1_ACT_FMT_BF16)    ? 16'd32
                                                                      : (fifo_data[13:12] == Q1_ACT_FMT_Q8_G128) ? 16'd17
                                                                      :                                            16'd16;
                                Q1_DST_AUX_MAT,
                                Q1_DST_AUX_SCALE_BIAS: cur_dma_len_q <= (fifo_data[47:32] + 16'd3) >> 2;
                                Q1_DST_PWL_LUT:        cur_dma_len_q <= 16'd33;
                                default:               cur_dma_len_q <= 16'd1;
                            endcase
                            wgt_pad_end_q <= ((fifo_data[39:32] + 8'd3) & 8'hFC);
                            state         <= L_ISSUE_DMA;
                        end
                    end
                end

                L_ISSUE_DMA: begin
                    outer_stride_q <= (dram_stride_q != '0) ? dram_stride_q : default_outer_stride;
                    if (rd_cmd_valid && rd_cmd_ready) begin
                        wgt_gear_buf_q   <= '0;
                        wgt_gear_bytes_q <= 5'd0;
                        wgt_chan_idx_q   <= 8'd0;
                        wgt_dma_done_q   <= 1'b0;
                        aux_has_lo_q     <= 1'b0;
                        aux_word_idx_q   <= 5'd0;
                        pwl_beat_q       <= 6'd0;

                        case (dst_target_q)
                            Q1_DST_WGT:            state <= L_RECV_WGT;
                            Q1_DST_ACT:            state <= L_RECV_ACT;
                            Q1_DST_AUX_MAT,
                            Q1_DST_AUX_SCALE_BIAS: state <= L_RECV_AUX;
                            Q1_DST_PWL_LUT:        state <= L_RECV_PWL;
                            default:               state <= L_RETIRE;
                        endcase
                    end
                end

                L_RECV_WGT: begin
                    if (wgt_can_emit) begin
                        wgt_chan_idx_q   <= wgt_chan_idx_q + 8'd1;
                    end
                    if (rd_data_valid && rd_data_ready) begin
                        wgt_gear_buf_q   <= wgt_rem_data | ({136'd0, rd_data} << {wgt_rem_bytes, 3'b000});
                        wgt_gear_bytes_q <= wgt_rem_bytes + 5'd8;
                        if (rd_data_last) begin
                            wgt_dma_done_q <= 1'b1;
                        end
                    end else if (wgt_can_emit) begin
                        wgt_gear_buf_q   <= wgt_rem_data;
                        wgt_gear_bytes_q <= wgt_rem_bytes;
                    end

                    if (wgt_dma_done_q && (wgt_chan_idx_q == count_inner_q[7:0])) begin
                        if (wgt_chan_idx_q < wgt_pad_end_q) begin
                            state <= L_WGT_PAD;
                        end else if (outer_idx_q + 8'd1 == count_outer_q) begin
                            state <= L_RETIRE;
                        end else begin
                            outer_idx_q    <= outer_idx_q + 8'd1;
                            outer_base_q   <= next_outer_addr;
                            cur_dma_addr_q <= next_outer_addr;
                            cur_dma_len_q  <= wgt_beats_per_tile;
                            state          <= L_ISSUE_DMA;
                        end
                    end
                end

                L_WGT_PAD: begin
                    if (wgt_chan_idx_q + 8'd1 >= wgt_pad_end_q) begin
                        if (outer_idx_q + 8'd1 == count_outer_q) begin
                            state <= L_RETIRE;
                        end else begin
                            outer_idx_q    <= outer_idx_q + 8'd1;
                            outer_base_q   <= next_outer_addr;
                            cur_dma_addr_q <= next_outer_addr;
                            cur_dma_len_q  <= wgt_beats_per_tile;
                            state          <= L_ISSUE_DMA;
                        end
                    end else begin
                        wgt_chan_idx_q <= wgt_chan_idx_q + 8'd1;
                    end
                end

                L_RECV_ACT: begin
                    if (q_blk_done) begin
                        if (inner_idx_q + 8'd1 == count_inner_q[7:0]) begin
                            if (outer_idx_q + 8'd1 == count_outer_q) begin
                                state <= L_RETIRE;
                            end else begin
                                outer_idx_q    <= outer_idx_q + 8'd1;
                                inner_idx_q    <= 8'd0;
                                outer_base_q   <= next_outer_addr;
                                cur_dma_addr_q <= next_outer_addr;
                                cur_dma_len_q  <= act_beats_per_grp;
                                state          <= L_ISSUE_DMA;
                            end
                        end else begin
                            inner_idx_q    <= inner_idx_q + 8'd1;
                            cur_dma_addr_q <= cur_dma_addr_q + ADDR_WIDTH'({act_beats_per_grp, 3'd0});
                            cur_dma_len_q  <= act_beats_per_grp;
                            state          <= L_ISSUE_DMA;
                        end
                    end
                end

                L_RECV_AUX: begin
                    if (rd_data_valid && rd_data_ready) begin
                        if (aux_has_lo_q) begin
                            aux_has_lo_q   <= 1'b0;
                            aux_word_idx_q <= aux_word_idx_q + 5'd1;
                        end else begin
                            aux_lo_q     <= rd_data;
                            aux_has_lo_q <= 1'b1;
                        end

                        if (rd_data_last) begin
                            if ((dst_target_q == Q1_DST_AUX_MAT) && (outer_idx_q + 8'd1 < count_outer_q)) begin
                                outer_idx_q    <= outer_idx_q + 8'd1;
                                outer_base_q   <= next_outer_addr;
                                cur_dma_addr_q <= next_outer_addr;
                                cur_dma_len_q  <= aux_beats_per_row;
                                state          <= L_ISSUE_DMA;
                            end else begin
                                state <= L_RETIRE;
                            end
                        end
                    end
                end

                L_RECV_PWL: begin
                    if (rd_data_valid && rd_data_ready) begin
                        pwl_beat_q <= pwl_beat_q + 6'd1;
                        if (rd_data_last) begin
                            state <= L_RETIRE;
                        end
                    end
                end

                L_RETIRE: begin
                    state <= L_IDLE;
                end

                default: state <= L_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
