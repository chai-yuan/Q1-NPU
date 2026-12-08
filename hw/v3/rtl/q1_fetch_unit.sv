`default_nettype none

/*
============================================================================
q1_fetch_unit (Q1-NPU v3 指令突发预取、译码检查与三队列分派单元)
----------------------------------------------------------------------------
模块职责：
- 接收来自 q1_soc_ctrl 的 LAUNCH 提交请求（含 16-Byte 对齐的 INSN_ADDR 与
  非零 INSN_COUNT），通过高优先级 64-bit DMA 读通道以突发方式预取指令流。
- 将依次握手的两个 64-bit beat 按小端顺序拼装为 128-bit 无状态宏指令
  ({hi[127:64], lo[63:0]})。
- 对每条指令执行操作码合法性、保留位全零、地址对齐、槽位越界、OP_SYNC 目标
  队列合法性及 OP_FINISH 位置与依赖位合法性检查。最后一条必须为 OP_FINISH。
  发现非法字段时置位 decode_err 并停止继续派发。
- 按 opcode 将合法指令顺序派发至 Load FIFO、Compute FIFO 或 Store FIFO；
  目标 FIFO 满时在前端按序阻塞，不跳过当前指令，确保全局取指序与离线验证模型一致。
  编译器的前进性检查须计入派发阻塞对共享 AXI R 通道的影响。
============================================================================
*/
module q1_fetch_unit #(
    parameter int unsigned ADDR_WIDTH     = 32,
    parameter int unsigned DMA_DATA_WIDTH = 64,
    parameter int unsigned DMA_LEN_WIDTH  = 16,
    parameter int unsigned INSN_WIDTH     = 128
) (
    input  wire                      clock,
    input  wire                      reset,
    input  wire                      abort,

    // 提交启动与运行状态接口
    input  wire                      launch_valid,
    output wire                      launch_ready,
    input  wire [ADDR_WIDTH-1:0]     cfg_insn_addr,
    input  wire [31:0]               cfg_insn_count,

    output wire                      fetch_busy,
    output wire                      fetch_done,
    output wire                      decode_err,

    // 外部内存 64-bit 突发读接口（高优先级 Fetch 通道）
    output wire                      rd_cmd_valid,
    input  wire                      rd_cmd_ready,
    output wire [ADDR_WIDTH-1:0]     rd_cmd_addr,
    output wire [DMA_LEN_WIDTH-1:0]  rd_cmd_len,

    input  wire                      rd_data_valid,
    output wire                      rd_data_ready,
    input  wire [DMA_DATA_WIDTH-1:0] rd_data,
    input  wire                      rd_data_last,
    input  wire                      rd_err,

    // 分派至 Load FIFO 的 128-bit 指令接口
    output wire                      load_fifo_valid,
    input  wire                      load_fifo_ready,
    output wire [INSN_WIDTH-1:0]     load_fifo_data,

    // 分派至 Compute FIFO 的 128-bit 指令接口
    output wire                      comp_fifo_valid,
    input  wire                      comp_fifo_ready,
    output wire [INSN_WIDTH-1:0]     comp_fifo_data,

    // 分派至 Store FIFO 的 128-bit 指令接口
    output wire                      store_fifo_valid,
    input  wire                      store_fifo_ready,
    output wire [INSN_WIDTH-1:0]     store_fifo_data
);
    import q1_pkg::*;

    localparam int unsigned CHUNK_MAX_INSNS = 16;

    wire _unused_rd_meta = &{1'b0, rd_data_last, rd_err};

    typedef enum logic [2:0] {
        F_IDLE     = 3'd0,
        F_REQ_DMA  = 3'd1,
        F_RECV_LO  = 3'd2,
        F_RECV_HI  = 3'd3,
        F_DISPATCH = 3'd4,
        F_DONE     = 3'd5
    } fetch_state_e;

    fetch_state_e            state;
    logic [ADDR_WIDTH-1:0]   cur_addr_q;
    logic [31:0]             rem_insns_q;
    logic [4:0]              chunk_rem_q;
    logic [63:0]             insn_lo_q;
    logic [63:0]             insn_hi_q;
    logic                    decode_err_q;
    logic                    insn_legal_q;
    logic [7:0]              act_steps_q, act_stride_q;
    logic [9:0]              act_space_q;

    // 静态合法性检查函数
    function automatic logic check_insn_legal(
        input logic [127:0] insn,
        input logic         is_last,
        input logic         act_range_ok
    );
        logic [3:0]  op;
        logic [2:0]  dst_target;
        logic [1:0]  src_fmt;
        logic [7:0]  sram_slot;
        logic [7:0]  cnt_outer;
        logic [15:0] cnt_inner;
        logic [7:0]  act_stride;
        logic [31:0] dram_addr;
        logic [31:0] dram_stride;
        logic [3:0]  k_groups;
        logic [7:0]  rows_m;
        logic [7:0]  cols_n_g;
        logic [15:0] cols_n_s;
        logic [7:0]  act_base;
        logic [7:0]  gemm_stride;
        logic [1:0]  wgt_base;
        logic [1:0]  act_mode;
        logic [1:0]  fuse_mode;
        logic        out_fmt;
        logic [1:0]  target_q;

        op = insn[3:0];

        if (is_last) begin
            if (op != Q1_OP_FINISH) return 1'b0;
            if (insn[127:8] != 120'd0) return 1'b0;
            if (insn[7:5] != 3'b000) return 1'b0;
            return 1'b1;
        end else begin
            if (op == Q1_OP_FINISH) return 1'b0;
        end

        case (op)
            Q1_OP_LOAD: begin
                dst_target  = insn[10:8];
                src_fmt     = insn[13:12];
                sram_slot   = insn[23:16];
                cnt_outer   = insn[31:24];
                cnt_inner   = insn[47:32];
                act_stride  = insn[55:48];
                dram_addr   = insn[95:64];
                dram_stride = insn[127:96];

                if (insn[15:14] != 2'd0 || insn[63:56] != 8'd0) return 1'b0;
                if (dram_addr[2:0] != 3'd0 || dram_stride[2:0] != 3'd0) return 1'b0;

                case (dst_target)
                    Q1_DST_WGT: begin
                        if (src_fmt != 2'd0) return 1'b0;
                        if (sram_slot > 8'd3) return 1'b0;
                        if (cnt_outer < 8'd1 || cnt_outer > 8'd4) return 1'b0;
                        if (({1'b0, sram_slot} + {1'b0, cnt_outer}) > 9'd4) return 1'b0;
                        if (cnt_inner < 16'd1 || cnt_inner > 16'd128) return 1'b0;
                        if (act_stride != 8'd0) return 1'b0;
                        return 1'b1;
                    end
                    Q1_DST_ACT: begin
                        if (src_fmt > 2'd2) return 1'b0;
                        if (sram_slot > 8'd127) return 1'b0;
                        if (cnt_outer < 8'd1 || cnt_outer > 8'd32) return 1'b0;
                        if (cnt_inner < 16'd1 || cnt_inner > 16'd128) return 1'b0;
                        if (act_stride > 8'd127) return 1'b0;
                        return act_range_ok;
                    end
                    Q1_DST_AUX_MAT: begin
                        if (src_fmt != 2'd0 || sram_slot != 8'd0 || act_stride != 8'd0) return 1'b0;
                        if (cnt_outer < 8'd1 || cnt_outer > 8'd32) return 1'b0;
                        if (cnt_inner < 16'd1 || cnt_inner > 16'd128) return 1'b0;
                        return 1'b1;
                    end
                    Q1_DST_AUX_SCALE_BIAS: begin
                        if (src_fmt > 2'd1 || sram_slot != 8'd0 || act_stride != 8'd0) return 1'b0;
                        if (cnt_outer != 8'd1) return 1'b0;
                        if (cnt_inner < 16'd1 || cnt_inner > 16'd128) return 1'b0;
                        return 1'b1;
                    end
                    Q1_DST_PWL_LUT: begin
                        if (src_fmt != 2'd0 || sram_slot != 8'd0 || act_stride != 8'd0) return 1'b0;
                        if (cnt_outer != 8'd1 || cnt_inner != 16'd66) return 1'b0;
                        return 1'b1;
                    end
                    default: return 1'b0;
                endcase
            end

            Q1_OP_GEMM: begin
                k_groups    = insn[15:12];
                rows_m      = insn[23:16];
                cols_n_g    = insn[31:24];
                act_base    = insn[39:32];
                gemm_stride = insn[47:40];
                wgt_base    = insn[49:48];

                if (insn[127:50] != 78'd0) return 1'b0;
                if (k_groups < 4'd1 || k_groups > 4'd4) return 1'b0;
                if (rows_m < 8'd1 || rows_m > 8'd32) return 1'b0;
                if (cols_n_g < 8'd1 || cols_n_g > 8'd128) return 1'b0;
                if (act_base > 8'd127 || gemm_stride > 8'd127) return 1'b0;
                if (({3'd0, wgt_base} + {1'b0, k_groups}) > 5'd4) return 1'b0;
                return act_range_ok;
            end

            Q1_OP_STORE: begin
                act_mode    = insn[13:12];
                fuse_mode   = insn[15:14];
                out_fmt     = insn[16];
                rows_m      = insn[31:24];
                cols_n_s    = insn[47:32];
                dram_addr   = insn[95:64];
                dram_stride = insn[127:96];

                if (insn[23:17] != 7'd0 || insn[63:48] != 16'd0) return 1'b0;
                if (act_mode > 2'd2 || fuse_mode > 2'd2) return 1'b0;
                if (rows_m < 8'd1 || rows_m > 8'd32) return 1'b0;
                if (cols_n_s < 16'd1 || cols_n_s > 16'd128) return 1'b0;
                if (out_fmt && (cols_n_s != 16'd128)) return 1'b0;
                if (dram_addr[2:0] != 3'd0 || dram_stride[2:0] != 3'd0) return 1'b0;
                return 1'b1;
            end

            Q1_OP_SYNC: begin
                target_q = insn[9:8];
                if (target_q > 2'd2) return 1'b0;
                if (insn[127:10] != 118'd0) return 1'b0;
                return 1'b1;
            end

            default: return 1'b0;
        endcase
    endfunction

    wire [127:0] cur_insn      = {insn_hi_q, insn_lo_q};
    wire [3:0]   cur_op        = insn_lo_q[3:0];
    wire [1:0]   cur_sync_q    = insn_lo_q[9:8];
    wire         cur_is_last   = (rem_insns_q == 32'd1);
    // The Act address bounds use only the low beat. Prepare the operands
    // during that beat and latch the final decode when the high beat arrives.
    wire         low_is_gemm  = rd_data[3:0] == Q1_OP_GEMM;
    wire [7:0]   low_act_base = low_is_gemm ? rd_data[39:32] : rd_data[23:16];
    wire [7:0]   low_act_rows = low_is_gemm ? rd_data[23:16] : rd_data[31:24];
    wire [7:0]   low_act_k    = low_is_gemm ? {4'd0, rd_data[15:12]} : rd_data[39:32];
    wire [15:0]  act_span     = act_steps_q * act_stride_q;
    wire         act_range_ok = !act_space_q[9] && (act_span <= {6'd0, act_space_q});

    wire dst_is_load  = (cur_op == Q1_OP_LOAD) || ((cur_op == Q1_OP_SYNC) && (cur_sync_q == Q1_QUEUE_LOAD));
    wire dst_is_comp  = (cur_op == Q1_OP_GEMM) || ((cur_op == Q1_OP_SYNC) && (cur_sync_q == Q1_QUEUE_COMPUTE));
    wire dst_is_store = (cur_op == Q1_OP_STORE) || (cur_op == Q1_OP_FINISH) ||
                        ((cur_op == Q1_OP_SYNC) && (cur_sync_q == Q1_QUEUE_STORE));

    wire disp_valid = (state == F_DISPATCH) && !abort && !decode_err_q && insn_legal_q;
    wire disp_ready = (dst_is_load  && load_fifo_ready) ||
                      (dst_is_comp  && comp_fifo_ready) ||
                      (dst_is_store && store_fifo_ready);

    wire [4:0] next_chunk_insns = (rem_insns_q > 32'(CHUNK_MAX_INSNS))
                                ? 5'(CHUNK_MAX_INSNS)
                                : rem_insns_q[4:0];

    assign launch_ready     = !reset && !abort && ((state == F_IDLE) || (state == F_DONE));
    assign fetch_busy       = (state != F_IDLE) && (state != F_DONE);
    assign fetch_done       = (state == F_DONE) && !decode_err_q;
    assign decode_err       = decode_err_q;

    assign rd_cmd_valid     = (state == F_REQ_DMA) && !abort;
    assign rd_cmd_addr      = cur_addr_q;
    assign rd_cmd_len       = DMA_LEN_WIDTH'({next_chunk_insns, 1'b0});
    assign rd_data_ready    = ((state == F_RECV_LO) || (state == F_RECV_HI)) && !abort;

    assign load_fifo_valid  = disp_valid && dst_is_load;
    assign comp_fifo_valid  = disp_valid && dst_is_comp;
    assign store_fifo_valid = disp_valid && dst_is_store;
    assign load_fifo_data   = cur_insn;
    assign comp_fifo_data   = cur_insn;
    assign store_fifo_data  = cur_insn;

    always_ff @(posedge clock) begin
        if (reset) begin
            state        <= F_IDLE;
            cur_addr_q   <= '0;
            rem_insns_q  <= 32'd0;
            chunk_rem_q  <= 5'd0;
            insn_lo_q    <= 64'd0;
            insn_hi_q    <= 64'd0;
            decode_err_q <= 1'b0;
        end else if (abort) begin
            // 中止排空期间停止发新取指与派发
            state <= F_IDLE;
        end else begin
            case (state)
                F_IDLE, F_DONE: begin
                    if (launch_valid) begin
                        if ((cfg_insn_addr[3:0] != 4'd0) || (cfg_insn_count == 32'd0)) begin
                            decode_err_q <= 1'b1;
                            state        <= F_IDLE;
                        end else begin
                            decode_err_q <= 1'b0;
                            cur_addr_q   <= cfg_insn_addr;
                            rem_insns_q  <= cfg_insn_count;
                            state        <= F_REQ_DMA;
                        end
                    end
                end

                F_REQ_DMA: begin
                    if (rd_cmd_valid && rd_cmd_ready) begin
                        chunk_rem_q <= next_chunk_insns;
                        cur_addr_q  <= cur_addr_q + ADDR_WIDTH'({next_chunk_insns, 4'd0});
                        state       <= F_RECV_LO;
                    end
                end

                F_RECV_LO: begin
                    if (rd_data_valid && rd_data_ready) begin
                        insn_lo_q <= rd_data;
                        act_steps_q  <= low_act_k - 8'd1;
                        act_stride_q <= low_is_gemm ? rd_data[47:40] : rd_data[55:48];
                        act_space_q  <= 10'd128 - {2'd0, low_act_base} - {2'd0, low_act_rows};
                        state     <= F_RECV_HI;
                    end
                end

                F_RECV_HI: begin
                    if (rd_data_valid && rd_data_ready) begin
                        insn_hi_q <= rd_data;
                        insn_legal_q <= check_insn_legal({rd_data, insn_lo_q}, cur_is_last, act_range_ok);
                        state     <= F_DISPATCH;
                    end
                end

                F_DISPATCH: begin
                    if (!insn_legal_q) begin
                        decode_err_q <= 1'b1;
                        state        <= F_IDLE;
                    end else if (disp_ready) begin
                        rem_insns_q <= rem_insns_q - 32'd1;
                        chunk_rem_q <= chunk_rem_q - 5'd1;
                        if (rem_insns_q == 32'd1) begin
                            state <= F_DONE;
                        end else if (chunk_rem_q == 5'd1) begin
                            state <= F_REQ_DMA;
                        end else begin
                            state <= F_RECV_LO;
                        end
                    end
                end

                default: state <= F_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
