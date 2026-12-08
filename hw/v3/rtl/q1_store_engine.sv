`default_nettype none

/*
============================================================================
q1_store_engine (Q1-NPU v3 流式后处理写回与结束栅栏执行引擎)
----------------------------------------------------------------------------
模块职责：
- 从 Store FIFO 顺序取出 OP_STORE、目标为 Store 队列的 OP_SYNC 以及指令流
  末尾的 OP_FINISH，在满足信号量 pop_prev / pop_next 原子条件后启动执行。
- OP_STORE 执行流程：
  - 参数预取阶段：从所选 Aux Bank 预读启用的通道 scale (地址 512..527) 与
    bias (地址 528..543) 至私有 512B 缓存，在本条指令的全部 M 行间复用，避免
    流式阶段与 aux 融合矩阵产生 Aux SRAM 单端口读冲突
  - 流式处理阶段：按行优先顺序从 Acc Bank 每拍读出 4 通道 uFP32，启用融合时
    从 Aux Bank 预取 128-bit 辅助字，送入内部 4 路 q1_epilogue_pipe (II = 1)。
    两类 SRAM 读口固定下一拍返回，发出读请求前确保下游可接收返回数据。
  - 输出格式化与写回：BF16 模式每拍生成 64-bit (4x BF16)，尾拍只使能有效列的
    WSTRB。默认 DDR 行步长为 align_up(2*N, 8)。Q8_G128 模式 (要求 cols_n == 128)
    按行缓存 128 个输出并同步求 max_abs，量化到 [-127, +127] 后打包成 136B 写出。
  - 写回完成语义：须待本指令全部写数据交付且外部 BVALID/BREADY 全部成功返回
    后才退休并发布 push 令牌；若发生写响应错误则禁止发布令牌且不得报 DONE
- OP_FINISH 结束栅栏：按需消费 pop_prev 后，等待 Fetch 取指结束、Load/Compute
  队列与执行引擎排空以及先前 Store 全部退休；无错误时输出 finish_done 置 DONE。
============================================================================
*/
module q1_store_engine #(
    parameter int unsigned ADDR_WIDTH        = 32,
    parameter int unsigned DMA_DATA_WIDTH    = 64,
    parameter int unsigned DMA_LEN_WIDTH     = 16,
    parameter int unsigned INSN_WIDTH        = 128,
    parameter int unsigned ACC_ADDR_W        = 8,
    parameter int unsigned AUX_ADDR_W        = 10,
    parameter int unsigned PWL_ENTRIES       = 66,
    parameter int unsigned SRAM_READ_LATENCY = 1
) (
    input  wire                          clock,
    input  wire                          reset,
    input  wire                          abort,

    // 来自 Store FIFO 的 128-bit 指令输入接口
    input  wire                          fifo_valid,
    output wire                          fifo_ready,
    input  wire [INSN_WIDTH-1:0]         fifo_data,

    // 环形信号量握手接口 (prev = Compute, next = Load)
    input  wire                          sem_prev_avail,
    input  wire                          sem_next_avail,
    output wire                          sem_pop_prev,
    output wire                          sem_pop_next,
    output wire                          sem_push_prev,
    output wire                          sem_push_next,

    // OP_FINISH 排空栅栏所需的全局状态观测接口
    input  wire                          fetch_done,
    input  wire                          load_fifo_empty,
    input  wire                          load_busy,
    input  wire                          comp_fifo_empty,
    input  wire                          comp_busy,
    input  wire                          core_has_err,

    // 引擎状态与退休输出接口
    output wire                          busy,
    output wire                          insn_retire,
    output wire                          finish_done,

    // Acc SRAM 单字读接口（按 acc_rd_row_sel 选择 4 颗行宏之一，每拍读 4 通道 uFP32）
    output wire                          acc_rd_bank,
    output wire                          acc_rd_en,
    output wire [1:0]                    acc_rd_row_sel,
    output wire [ACC_ADDR_W-1:0]         acc_rd_addr,
    input  wire [127:0]                  acc_rd_data,

    // Aux SRAM 单端口读接口（用于预读 scale/bias 与流式读取 aux 融合矩阵）
    output wire                          aux_rd_bank,
    output wire                          aux_rd_en,
    output wire [AUX_ADDR_W-1:0]         aux_rd_addr,
    input  wire [127:0]                  aux_rd_data,

    // 全局常驻 PWL LUT 扁平只读总线 (66 项 x 32-bit {b_fp16, k_fp16})
    input  wire [(PWL_ENTRIES*32)-1:0]   pwl_lut_flat,

    // 外部内存 64-bit 突发写接口（独占 Store 通道）
    output wire                          wr_cmd_valid,
    input  wire                          wr_cmd_ready,
    output wire [ADDR_WIDTH-1:0]         wr_cmd_addr,
    output wire [DMA_LEN_WIDTH-1:0]      wr_cmd_len,

    output wire                          wr_data_valid,
    input  wire                          wr_data_ready,
    output wire [DMA_DATA_WIDTH-1:0]     wr_data,
    output wire [(DMA_DATA_WIDTH/8)-1:0] wr_data_strb,
    output wire                          wr_data_last,

    input  wire                          wr_done,
    input  wire                          wr_err
);
    import q1_pkg::*;
    import q1_fp_math::*;

    // Q8_G128 128 项倒数表（与输入量化一致，对 BF16 幅值精确）
    function automatic logic [15:0] recip127_lut(input logic [6:0] mant);
        case (mant)
            7'd0:   return 16'd65024; 7'd1:   return 16'd64520; 7'd2:   return 16'd64024; 7'd3:   return 16'd63535;
            7'd4:   return 16'd63054; 7'd5:   return 16'd62580; 7'd6:   return 16'd62113; 7'd7:   return 16'd61653;
            7'd8:   return 16'd61200; 7'd9:   return 16'd60753; 7'd10:  return 16'd60313; 7'd11:  return 16'd59879;
            7'd12:  return 16'd59451; 7'd13:  return 16'd59029; 7'd14:  return 16'd58614; 7'd15:  return 16'd58204;
            7'd16:  return 16'd57800; 7'd17:  return 16'd57401; 7'd18:  return 16'd57008; 7'd19:  return 16'd56620;
            7'd20:  return 16'd56237; 7'd21:  return 16'd55860; 7'd22:  return 16'd55488; 7'd23:  return 16'd55120;
            7'd24:  return 16'd54758; 7'd25:  return 16'd54400; 7'd26:  return 16'd54046; 7'd27:  return 16'd53698;
            7'd28:  return 16'd53354; 7'd29:  return 16'd53014; 7'd30:  return 16'd52678; 7'd31:  return 16'd52347;
            7'd32:  return 16'd52020; 7'd33:  return 16'd51697; 7'd34:  return 16'd51378; 7'd35:  return 16'd51062;
            7'd36:  return 16'd50751; 7'd37:  return 16'd50443; 7'd38:  return 16'd50140; 7'd39:  return 16'd49839;
            7'd40:  return 16'd49543; 7'd41:  return 16'd49250; 7'd42:  return 16'd48960; 7'd43:  return 16'd48674;
            7'd44:  return 16'd48391; 7'd45:  return 16'd48111; 7'd46:  return 16'd47834; 7'd47:  return 16'd47561;
            7'd48:  return 16'd47291; 7'd49:  return 16'd47024; 7'd50:  return 16'd46760; 7'd51:  return 16'd46498;
            7'd52:  return 16'd46240; 7'd53:  return 16'd45985; 7'd54:  return 16'd45732; 7'd55:  return 16'd45482;
            7'd56:  return 16'd45235; 7'd57:  return 16'd44990; 7'd58:  return 16'd44748; 7'd59:  return 16'd44509;
            7'd60:  return 16'd44272; 7'd61:  return 16'd44038; 7'd62:  return 16'd43806; 7'd63:  return 16'd43577;
            7'd64:  return 16'd43350; 7'd65:  return 16'd43125; 7'd66:  return 16'd42903; 7'd67:  return 16'd42683;
            7'd68:  return 16'd42465; 7'd69:  return 16'd42250; 7'd70:  return 16'd42036; 7'd71:  return 16'd41825;
            7'd72:  return 16'd41616; 7'd73:  return 16'd41409; 7'd74:  return 16'd41204; 7'd75:  return 16'd41001;
            7'd76:  return 16'd40800; 7'd77:  return 16'd40601; 7'd78:  return 16'd40404; 7'd79:  return 16'd40209;
            7'd80:  return 16'd40015; 7'd81:  return 16'd39824; 7'd82:  return 16'd39634; 7'd83:  return 16'd39446;
            7'd84:  return 16'd39260; 7'd85:  return 16'd39076; 7'd86:  return 16'd38893; 7'd87:  return 16'd38713;
            7'd88:  return 16'd38533; 7'd89:  return 16'd38356; 7'd90:  return 16'd38180; 7'd91:  return 16'd38005;
            7'd92:  return 16'd37833; 7'd93:  return 16'd37662; 7'd94:  return 16'd37492; 7'd95:  return 16'd37324;
            7'd96:  return 16'd37157; 7'd97:  return 16'd36992; 7'd98:  return 16'd36828; 7'd99:  return 16'd36666;
            7'd100: return 16'd36505; 7'd101: return 16'd36346; 7'd102: return 16'd36188; 7'd103: return 16'd36031;
            7'd104: return 16'd35876; 7'd105: return 16'd35722; 7'd106: return 16'd35569; 7'd107: return 16'd35418;
            7'd108: return 16'd35268; 7'd109: return 16'd35119; 7'd110: return 16'd34971; 7'd111: return 16'd34825;
            7'd112: return 16'd34680; 7'd113: return 16'd34536; 7'd114: return 16'd34393; 7'd115: return 16'd34252;
            7'd116: return 16'd34111; 7'd117: return 16'd33972; 7'd118: return 16'd33834; 7'd119: return 16'd33697;
            7'd120: return 16'd33561; 7'd121: return 16'd33426; 7'd122: return 16'd33293; 7'd123: return 16'd33160;
            7'd124: return 16'd33028; 7'd125: return 16'd32898; 7'd126: return 16'd32768; 7'd127: return 16'd32640;
        endcase
    endfunction

    function automatic logic [7:0] quant_bf16_elem(
        input logic [15:0] e,
        input logic [7:0]  max_exp,
        input logic [6:0]  max_mant,
        input logic [15:0] recip
    );
        logic [8:0]  ediff;
        logic [23:0] prod;
        logic [7:0]  mag;
        if (max_exp == 8'd0 || e[14:7] == 8'd0 || e[14:7] == 8'hFF) begin
            return 8'd0;
        end
        ediff = {1'b0, max_exp} - {1'b0, e[14:7]};
        if (ediff[8] || ediff >= 9'd8) begin
            return 8'd0;
        end
        if (e[14:0] >= {max_exp, max_mant}) begin
            mag = 8'd127;
        end else begin
            prod = {16'd0, 1'b1, e[6:0]} * {8'd0, recip};
            mag  = prod[23:16] >> ediff[2:0];
            if (mag > 8'd127) mag = 8'd127;
        end
        return (e[15] && (mag != 8'd0)) ? (~mag + 8'd1) : mag;
    endfunction

    typedef enum logic [3:0] {
        S_IDLE         = 4'd0,
        S_PRELOAD_SC   = 4'd1,
        S_PRELOAD_BI   = 4'd2,
        S_ROW_CMD      = 4'd3,
        S_ROW_STREAM   = 4'd4,
        S_Q8_EMIT      = 4'd5,
        S_ROW_WAIT_B   = 4'd6,
        S_FINISH_WAIT  = 4'd7,
        S_RETIRE       = 4'd8,
        S_Q8_SCALE     = 4'd9,
        S_Q8_FORMAT    = 4'd10,
        S_Q8_MAX       = 4'd11
    } store_state_e;

    store_state_e           state;

    // 锁存的指令字段
    logic                   push_prev_q;
    logic                   push_next_q;
    logic                   acc_bank_q;
    logic                   aux_bank_q;
    logic                   scale_en_q;
    logic                   bias_en_q;
    logic [1:0]             act_mode_q;
    logic [1:0]             fuse_mode_q;
    logic                   out_fmt_q;
    logic [7:0]             rows_m_q;
    logic [15:0]            cols_n_q;
    logic [ADDR_WIDTH-1:0]  dst_row_addr_q;
    logic [ADDR_WIDTH-1:0]  dst_stride_q;

    // 私有 512B 通道参数缓存 (128x BF16 scale + 128x BF16 bias)
    logic [15:0]            scale_cache [0:127];
    logic [15:0]            bias_cache  [0:127];
    logic [4:0]             param_words_q; // ceil(cols_n / 8), 1..16
    logic [4:0]             param_req_q;
    logic                   param_rsp_valid_q;
    logic [3:0]             param_rsp_idx_q;
    logic                   param_rsp_is_bias_q;

    // 行流式处理索引与 1 拍 SRAM 返回对齐
    logic [5:0]             num_grps_q; // ceil(cols_n / 4), 1..32
    logic [4:0]             row_idx_q;
    logic [5:0]             rd_grp_q;
    logic                   sram_rsp_valid_q;
    logic [4:0]             sram_rsp_grp_q;
    logic                   sram_rsp_last_q;
    logic                   sram_rsp_aux_hi_q;
    logic [127:0]           aux_word_hold_q;
    logic                   row_feed_done_q;

    // Q8_G128 行缓冲（128 个 BF16 输出 + 最大幅值 + 17 拍写出）
    logic [15:0]            q8_bf16_buf [0:127];
    logic [14:0]            q8_max_bf16_q;
    logic [14:0]            q8_beat_max_q;
    logic                   q8_beat_valid_q;
    logic [4:0]             q8_wr_grp_q;
    logic [4:0]             q8_emit_beat_q;
    logic [15:0]            q8_scale_bf16_q;
    logic [15:0]            q8_recip_q;
    logic [31:0]            q8_scale_ufp32_q;

    // 队头信号量原子检查
    wire       head_pop_prev = fifo_data[4];
    wire       head_pop_next = fifo_data[5];
    wire [3:0] head_opcode   = fifo_data[3:0];
    wire       sem_can_issue = (!head_pop_prev || sem_prev_avail) &&
                               (!head_pop_next || sem_next_avail);
    wire       issue_fire    = (state == S_IDLE) && !abort && fifo_valid && sem_can_issue;

    assign fifo_ready    = issue_fire;
    assign sem_pop_prev  = issue_fire && head_pop_prev;
    assign sem_pop_next  = issue_fire && head_pop_next;

    wire finish_ready_to_retire = (state == S_FINISH_WAIT) && !abort && !core_has_err &&
                                  fetch_done && load_fifo_empty && !load_busy &&
                                  comp_fifo_empty && !comp_busy;
    wire retire_fire            = ((state == S_RETIRE) && !abort) || finish_ready_to_retire;

    assign sem_push_prev = (state == S_RETIRE) && !abort && push_prev_q;
    assign sem_push_next = (state == S_RETIRE) && !abort && push_next_q;
    assign insn_retire   = retire_fire;
    assign finish_done   = finish_ready_to_retire;
    assign busy          = (state != S_IDLE);

    // ------------------------------------------------------------------------
    // 4 路流式 Epilogue 流水线实例化
    // ------------------------------------------------------------------------
    wire        ep_in_ready;
    wire        ep_out_valid;
    wire        ep_out_ready;
    wire [127:0] ep_out_ufp32;
    wire [63:0] ep_out_bf16;
    wire [3:0]  ep_out_mask;
    wire        ep_out_last;

    // 组内 4 通道有效掩码
    function automatic logic [3:0] calc_lane_mask(
        input logic [4:0]  grp,
        input logic [15:0] cols_n
    );
        logic [3:0] m;
        for (int l = 0; l < 4; l++) begin
            m[l] = (({9'd0, grp, 2'd0} + 16'(l)) < cols_n);
        end
        return m;
    endfunction

    wire [63:0] cur_scale_4 = {
        scale_cache[{sram_rsp_grp_q, 2'd3}],
        scale_cache[{sram_rsp_grp_q, 2'd2}],
        scale_cache[{sram_rsp_grp_q, 2'd1}],
        scale_cache[{sram_rsp_grp_q, 2'd0}]
    };
    wire [63:0] cur_bias_4 = {
        bias_cache[{sram_rsp_grp_q, 2'd3}],
        bias_cache[{sram_rsp_grp_q, 2'd2}],
        bias_cache[{sram_rsp_grp_q, 2'd1}],
        bias_cache[{sram_rsp_grp_q, 2'd0}]
    };
    wire [63:0] cur_aux_4 = sram_rsp_aux_hi_q ? aux_word_hold_q[127:64] : aux_rd_data[63:0];

    q1_epilogue_pipe #(
        .LANES       (4),
        .PWL_ENTRIES (PWL_ENTRIES)
    ) u_epilogue_pipe (
        .clock         (clock),
        .reset         (reset || abort),
        .cfg_scale_en  (scale_en_q),
        .cfg_bias_en   (bias_en_q),
        .cfg_act_mode  (act_mode_q),
        .cfg_fuse_mode (fuse_mode_q),
        .pwl_lut_flat  (pwl_lut_flat),
        .in_valid      (sram_rsp_valid_q),
        .in_ready      (ep_in_ready),
        .in_acc_ufp32  (acc_rd_data),
        .in_scale_bf16 (cur_scale_4),
        .in_bias_bf16  (cur_bias_4),
        .in_aux_bf16   (cur_aux_4),
        .in_lane_mask  (calc_lane_mask(sram_rsp_grp_q, cols_n_q)),
        .in_row_last   (sram_rsp_last_q),
        .out_valid     (ep_out_valid),
        .out_ready     (ep_out_ready),
        .out_ufp32     (ep_out_ufp32),
        .out_bf16      (ep_out_bf16),
        .out_lane_mask (ep_out_mask),
        .out_row_last  (ep_out_last)
    );
    wire _unused_ep_ufp32 = &{1'b0, ep_out_ufp32};

    assign ep_out_ready = (out_fmt_q == Q1_OUT_FMT_BF16)
                        ? ((state == S_ROW_STREAM) && wr_data_ready && !abort)
                        : (state == S_ROW_STREAM);

    // Acc / Aux SRAM 读口控制（ep_in_ready 为高时当前返回字本拍即被消费，可连续 II = 1 发读请求）
    wire can_issue_stream_rd = (state == S_ROW_STREAM) && !abort && !row_feed_done_q &&
                               ep_in_ready;
    wire need_aux_rd         = (fuse_mode_q != Q1_FUSE_NONE) && !rd_grp_q[0];

    assign acc_rd_bank    = acc_bank_q;
    assign acc_rd_en      = can_issue_stream_rd;
    assign acc_rd_row_sel = row_idx_q[1:0];
    assign acc_rd_addr    = {row_idx_q[4:2], rd_grp_q[4:0]};

    wire param_sc_rd = (state == S_PRELOAD_SC) && (param_req_q < param_words_q) && !abort;
    wire param_bi_rd = (state == S_PRELOAD_BI) && (param_req_q < param_words_q) && !abort;

    assign aux_rd_bank = aux_bank_q;
    assign aux_rd_en   = param_sc_rd || param_bi_rd || (can_issue_stream_rd && need_aux_rd);
    assign aux_rd_addr = param_sc_rd ? (10'd512 + {6'd0, param_req_q[3:0]})
                       : param_bi_rd ? (10'd528 + {6'd0, param_req_q[3:0]})
                       :               {1'b0, row_idx_q, rd_grp_q[4:1]};

    // 外部写通道命令与数据驱动
    wire [15:0]           bf16_row_beats = (cols_n_q + 16'd3) >> 2;
    wire [ADDR_WIDTH-1:0] eff_row_stride = (dst_stride_q != '0)
                                         ? dst_stride_q
                                         : (out_fmt_q == Q1_OUT_FMT_Q8_G128
                                            ? ADDR_WIDTH'(136)
                                            : {13'd0, bf16_row_beats, 3'd0});

    assign wr_cmd_valid = (state == S_ROW_CMD) && !abort;
    assign wr_cmd_addr  = dst_row_addr_q;
    assign wr_cmd_len   = (out_fmt_q == Q1_OUT_FMT_Q8_G128) ? 16'd17 : bf16_row_beats;

    // Q8_G128 单拍 8 字节打包
    logic [63:0] q8_pack_beat;
    always_comb begin
        logic [3:0] data_b;
        data_b = q8_emit_beat_q[3:0] - 4'd1;
        if (q8_emit_beat_q == 5'd0) begin
            q8_pack_beat = {48'd0, q8_scale_bf16_q};
        end else begin
            for (int i = 0; i < 8; i++) begin
                q8_pack_beat[i*8 +: 8] = quant_bf16_elem(
                    q8_bf16_buf[{data_b, i[2:0]}],
                    q8_max_bf16_q[14:7],
                    q8_max_bf16_q[6:0],
                    q8_recip_q
                );
            end
        end
    end

    wire [7:0] bf16_wstrb = {
        {2{ep_out_mask[3]}},
        {2{ep_out_mask[2]}},
        {2{ep_out_mask[1]}},
        {2{ep_out_mask[0]}}
    };

    assign wr_data_valid = !abort && (
        ((state == S_ROW_STREAM) && (out_fmt_q == Q1_OUT_FMT_BF16) && ep_out_valid) ||
        (state == S_Q8_EMIT)
    );
    assign wr_data      = (state == S_Q8_EMIT) ? q8_pack_beat : ep_out_bf16;
    assign wr_data_strb = (state == S_Q8_EMIT) ? 8'hFF        : bf16_wstrb;
    assign wr_data_last = (state == S_Q8_EMIT) ? (q8_emit_beat_q == 5'd16) : ep_out_last;

    // Q8_G128 接收拍最大幅值计算
    logic [14:0] ep_beat_max_mag;
    always_comb begin
        logic [14:0] m [0:3];
        logic [14:0] m01, m23;
        for (int i = 0; i < 4; i++) begin
            logic [14:0] em;
            em   = ep_out_bf16[i*16 +: 15];
            m[i] = ((em[14:7] != 8'h00) && (em[14:7] != 8'hFF)) ? em : 15'd0;
        end
        m01             = (m[0] >= m[1]) ? m[0] : m[1];
        m23             = (m[2] >= m[3]) ? m[2] : m[3];
        ep_beat_max_mag = (m01 >= m23)   ? m01  : m23;
    end

    // Q8_G128 scale = ufp32_to_bf16(max_bf16 / 127)
    wire [31:0] q8_max_ufp32  = bf16_to_ufp32({1'b0, q8_max_bf16_q});
    wire [31:0] q8_inv127     = 32'h3C01_0204; // 1.0 / 127.0 in IEEE FP32

    always_ff @(posedge clock) begin
        if (reset) begin
            state               <= S_IDLE;
            push_prev_q         <= 1'b0;
            push_next_q         <= 1'b0;
            acc_bank_q          <= 1'b0;
            aux_bank_q          <= 1'b0;
            scale_en_q          <= 1'b0;
            bias_en_q           <= 1'b0;
            act_mode_q          <= 2'd0;
            fuse_mode_q         <= 2'd0;
            out_fmt_q           <= 1'b0;
            rows_m_q            <= 8'd0;
            cols_n_q            <= 16'd0;
            dst_row_addr_q      <= '0;
            dst_stride_q        <= '0;
            param_words_q       <= 5'd0;
            param_req_q         <= 5'd0;
            param_rsp_valid_q   <= 1'b0;
            param_rsp_idx_q     <= 4'd0;
            param_rsp_is_bias_q <= 1'b0;
            num_grps_q          <= 6'd0;
            row_idx_q           <= 5'd0;
            rd_grp_q            <= 6'd0;
            sram_rsp_valid_q    <= 1'b0;
            sram_rsp_grp_q      <= 5'd0;
            sram_rsp_last_q     <= 1'b0;
            sram_rsp_aux_hi_q   <= 1'b0;
            aux_word_hold_q     <= 128'd0;
            row_feed_done_q     <= 1'b0;
            q8_max_bf16_q       <= 15'd0;
            q8_beat_valid_q     <= 1'b0;
            q8_wr_grp_q         <= 5'd0;
            q8_emit_beat_q      <= 5'd0;
            q8_scale_bf16_q     <= 16'd0;
            q8_recip_q          <= 16'd0;
        end else if (abort) begin
            state             <= S_IDLE;
            param_rsp_valid_q <= 1'b0;
            sram_rsp_valid_q  <= 1'b0;
            q8_beat_valid_q   <= 1'b0;
        end else begin
            q8_beat_valid_q <= (state == S_ROW_STREAM) && (out_fmt_q == Q1_OUT_FMT_Q8_G128)
                               && ep_out_valid && ep_out_ready;
            q8_beat_max_q <= ep_beat_max_mag;
            if (q8_beat_valid_q && q8_beat_max_q > q8_max_bf16_q) begin
                q8_max_bf16_q <= q8_beat_max_q;
            end
            // 参数预取 1 拍返回采样
            if (param_rsp_valid_q) begin
                for (int i = 0; i < 8; i++) begin
                    if (param_rsp_is_bias_q) begin
                        bias_cache[{param_rsp_idx_q, i[2:0]}] <= aux_rd_data[i*16 +: 16];
                    end else begin
                        scale_cache[{param_rsp_idx_q, i[2:0]}] <= aux_rd_data[i*16 +: 16];
                    end
                end
            end
            param_rsp_valid_q   <= param_sc_rd || param_bi_rd;
            param_rsp_idx_q     <= param_req_q[3:0];
            param_rsp_is_bias_q <= param_bi_rd;

            // 流式阶段 SRAM 1 拍返回对齐
            if (sram_rsp_valid_q && !sram_rsp_aux_hi_q && (fuse_mode_q != Q1_FUSE_NONE)) begin
                aux_word_hold_q <= aux_rd_data;
            end

            case (state)
                S_IDLE: begin
                    sram_rsp_valid_q <= 1'b0;
                    if (issue_fire) begin
                        push_prev_q   <= fifo_data[6];
                        push_next_q   <= fifo_data[7];
                        acc_bank_q    <= fifo_data[8];
                        aux_bank_q    <= fifo_data[9];
                        scale_en_q    <= fifo_data[10];
                        bias_en_q     <= fifo_data[11];
                        act_mode_q    <= fifo_data[13:12];
                        fuse_mode_q   <= fifo_data[15:14];
                        out_fmt_q     <= fifo_data[16];
                        rows_m_q      <= fifo_data[31:24];
                        cols_n_q      <= fifo_data[47:32];
                        dst_row_addr_q <= fifo_data[95:64];
                        dst_stride_q  <= fifo_data[127:96];
                        param_words_q <= 5'((fifo_data[47:32] + 16'd7) >> 3);
                        num_grps_q    <= 6'((fifo_data[47:32] + 16'd3) >> 2);
                        row_idx_q     <= 5'd0;
                        param_req_q   <= 5'd0;

                        if (head_opcode == Q1_OP_SYNC) begin
                            state <= S_RETIRE;
                        end else if (head_opcode == Q1_OP_FINISH) begin
                            state <= S_FINISH_WAIT;
                        end else if (fifo_data[10]) begin
                            state <= S_PRELOAD_SC;
                        end else if (fifo_data[11]) begin
                            state <= S_PRELOAD_BI;
                        end else begin
                            state <= S_ROW_CMD;
                        end
                    end
                end

                S_PRELOAD_SC: begin
                    if (param_req_q < param_words_q) begin
                        param_req_q <= param_req_q + 5'd1;
                    end else if (!param_rsp_valid_q) begin
                        param_req_q <= 5'd0;
                        state       <= bias_en_q ? S_PRELOAD_BI : S_ROW_CMD;
                    end
                end

                S_PRELOAD_BI: begin
                    if (param_req_q < param_words_q) begin
                        param_req_q <= param_req_q + 5'd1;
                    end else if (!param_rsp_valid_q) begin
                        state <= S_ROW_CMD;
                    end
                end

                S_ROW_CMD: begin
                    if (wr_cmd_valid && wr_cmd_ready) begin
                        rd_grp_q         <= 6'd0;
                        row_feed_done_q  <= 1'b0;
                        sram_rsp_valid_q <= 1'b0;
                        q8_max_bf16_q    <= 15'd0;
                        q8_wr_grp_q      <= 5'd0;
                        state            <= S_ROW_STREAM;
                    end
                end

                S_ROW_STREAM: begin
                    if (can_issue_stream_rd) begin
                        sram_rsp_valid_q  <= 1'b1;
                        sram_rsp_grp_q    <= rd_grp_q[4:0];
                        sram_rsp_last_q   <= (rd_grp_q + 6'd1 == num_grps_q);
                        sram_rsp_aux_hi_q <= rd_grp_q[0];
                        if (rd_grp_q + 6'd1 == num_grps_q) begin
                            row_feed_done_q <= 1'b1;
                        end else begin
                            rd_grp_q <= rd_grp_q + 6'd1;
                        end
                    end else if (sram_rsp_valid_q && ep_in_ready) begin
                        sram_rsp_valid_q <= 1'b0;
                    end

                    if (out_fmt_q == Q1_OUT_FMT_BF16) begin
                        if (ep_out_valid && ep_out_ready && ep_out_last) begin
                            state <= S_ROW_WAIT_B;
                        end
                    end else begin
                        if (ep_out_valid && ep_out_ready) begin
                            for (int i = 0; i < 4; i++) begin
                                q8_bf16_buf[{q8_wr_grp_q, i[1:0]}] <= ep_out_bf16[i*16 +: 16];
                            end
                            if (ep_out_last) begin
                                state <= S_Q8_MAX;
                            end else begin
                                q8_wr_grp_q <= q8_wr_grp_q + 5'd1;
                            end
                        end
                    end
                end

                S_Q8_MAX: begin
                    // The registered last beat updates the row maximum here.
                    state <= S_Q8_SCALE;
                end

                S_Q8_SCALE: begin
                    q8_scale_ufp32_q <= ufp32_mul(q8_max_ufp32, q8_inv127);
                    q8_recip_q       <= recip127_lut(q8_max_bf16_q[6:0]);
                    state            <= S_Q8_FORMAT;
                end

                S_Q8_FORMAT: begin
                    q8_scale_bf16_q <= ufp32_to_bf16(q8_scale_ufp32_q);
                    q8_emit_beat_q  <= 5'd0;
                    state           <= S_Q8_EMIT;
                end

                S_Q8_EMIT: begin
                    if (wr_data_valid && wr_data_ready) begin
                        if (q8_emit_beat_q == 5'd16) begin
                            state <= S_ROW_WAIT_B;
                        end else begin
                            q8_emit_beat_q <= q8_emit_beat_q + 5'd1;
                        end
                    end
                end

                S_ROW_WAIT_B: begin
                    if (wr_done) begin
                        if (wr_err) begin
                            // 写响应出错时禁止退休与发令牌，等待上层 DRAIN
                            state <= S_IDLE;
                        end else if ({3'd0, row_idx_q} + 8'd1 == rows_m_q) begin
                            state <= S_RETIRE;
                        end else begin
                            row_idx_q      <= row_idx_q + 5'd1;
                            dst_row_addr_q <= dst_row_addr_q + eff_row_stride;
                            state          <= S_ROW_CMD;
                        end
                    end
                end

                S_FINISH_WAIT: begin
                    if (finish_ready_to_retire) begin
                        state <= S_IDLE;
                    end
                end

                S_RETIRE: begin
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
