`default_nettype none

/*
============================================================================
bnn_output_writer (暂存 SRAM FP32 矩阵 -> RNE 转 BF16 64-bit 流式写回)
----------------------------------------------------------------------------
职责与改进：
- 面向统一 64-bit DMA 通路：每拍将 Result SRAM 的 4 × FP32 (128-bit) 经 IEEE RNE
  （次正规数 FTZ）转换为 4 × BF16 (64-bit) 直接对齐写出，尾拍按有效列数生成 2B 粒度掩码。
- 将原本非流水的 3 拍/拍串行读改造成 1 拍/拍连续流水读取 + 2 深度弹性 FIFO，
  使 M=1, N=128 (32 拍) 的写回耗时从 ~147 拍压缩至 ~36 拍。
============================================================================
*/
module bnn_output_writer #(
    parameter int unsigned ADDR_WIDTH         = 32,
    parameter int unsigned STRIDE_WIDTH       = 32,
    parameter int unsigned DMA_DATA_WIDTH     = 64,
    parameter int unsigned ODMA_FP32_NUM      = 4,
    parameter int unsigned MAX_ROWS           = 32,
    parameter int unsigned MAX_WEIGHT_GROUPS  = 32,
    parameter int unsigned MAX_OUT_CHANS      = MAX_WEIGHT_GROUPS * ODMA_FP32_NUM,
    parameter int unsigned ROW_COUNT_WIDTH    = $clog2(MAX_ROWS + 1),
    parameter int unsigned CHAN_COUNT_WIDTH   = $clog2(MAX_OUT_CHANS + 1),
    parameter int unsigned OSRAM_DEPTH        = MAX_ROWS * MAX_WEIGHT_GROUPS,
    parameter int unsigned OSRAM_ADDR_WIDTH   = $clog2(OSRAM_DEPTH),
    parameter int unsigned OSRAM_READ_LATENCY = 1,
    parameter int unsigned DMA_LEN_WIDTH      = 16
) (
    input  wire                             clock,
    input  wire                             reset,

    input  wire                             start,
    output wire                             busy,
    output wire                             done,
    input  wire [ADDR_WIDTH-1:0]            cfg_dst_base_addr,
    input  wire [STRIDE_WIDTH-1:0]          cfg_dst_row_stride,
    input  wire [ROW_COUNT_WIDTH-1:0]       cfg_row_num_m,
    input  wire [CHAN_COUNT_WIDTH-1:0]      cfg_weight_rows_n,

    output wire                             osram_ren,
    output wire [OSRAM_ADDR_WIDTH-1:0]      osram_raddr,
    input  wire [(ODMA_FP32_NUM*32)-1:0]    osram_rdata,

    output wire                             mem_wr_cmd_valid,
    input  wire                             mem_wr_cmd_ready,
    output wire [ADDR_WIDTH-1:0]            mem_wr_cmd_addr,
    output wire [DMA_LEN_WIDTH-1:0]         mem_wr_cmd_len,

    output wire                             mem_wr_data_valid,
    input  wire                             mem_wr_data_ready,
    output wire [DMA_DATA_WIDTH-1:0]        mem_wr_data,
    output wire [(DMA_DATA_WIDTH/8)-1:0]    mem_wr_data_strb,
    output wire                             mem_wr_data_last,

    input  wire                             mem_wr_done
);
    import bnn_fp_math::*;

    localparam int unsigned BEAT_BYTES = DMA_DATA_WIDTH / 8;

    // 保留与仿真探针兼容的 7 个枚举值（活跃流式传输统一处于 SEND_DATA）
    typedef enum logic [2:0] {
        IDLE,
        COMMAND,
        READ_REQUEST,
        READ_RETURN,
        SEND_DATA,
        WAIT_RESPONSE,
        ROW_COMPLETE
    } state_t;
    state_t state;

    logic                        done_reg;
    logic [ADDR_WIDTH-1:0]       row_addr;
    logic [ADDR_WIDTH-1:0]       row_stride;
    logic [ROW_COUNT_WIDTH-1:0]  rows_left;
    logic [DMA_LEN_WIDTH-1:0]    groups;
    logic [DMA_LEN_WIDTH-1:0]    req_left;
    logic [DMA_LEN_WIDTH-1:0]    beats_left;
    logic [BEAT_BYTES-1:0]       tail_strb;
    logic [OSRAM_ADDR_WIDTH-1:0] read_addr;

    // SRAM 读返回在途移位链 + 专拍锁存 osram_rdata（隔离真 SRAM T_cq）+ 4 深度弹性输出缓冲
    logic [OSRAM_READ_LATENCY-1:0] rd_pipe_valid;
    logic                          rd_latched_valid;
    logic [(ODMA_FP32_NUM*32)-1:0] rd_latched_data;
    logic [DMA_DATA_WIDTH-1:0]     fifo_data [0:3];
    logic [1:0]                    fifo_wptr;
    logic [1:0]                    fifo_rptr;
    logic [2:0]                    fifo_cnt;

    wire [63:0] cfg_groups = (64'(cfg_weight_rows_n) + 64'(ODMA_FP32_NUM) - 64'd1)
                           / 64'(ODMA_FP32_NUM);
    wire [63:0] cfg_tail_channels = (64'(cfg_weight_rows_n) - 64'd1)
                                  % 64'(ODMA_FP32_NUM) + 64'd1;

    logic [BEAT_BYTES-1:0] cfg_tail_strb;
    always_comb begin
        for (int byte_index = 0; byte_index < BEAT_BYTES; byte_index++)
            cfg_tail_strb[byte_index] = (64'(byte_index) < cfg_tail_channels * 64'd2);
    end

    logic [DMA_DATA_WIDTH-1:0] converted_bf16;
    always_comb begin
        for (int c = 0; c < ODMA_FP32_NUM; c++) begin
            converted_bf16[c*16 +: 16] = fp32_to_bf16_rne(rd_latched_data[c*32 +: 32]);
        end
    end

    // 统计 FIFO 已有项 + 在途未返回的 SRAM 读请求数，确保绝不溢出 4 深度缓冲
    logic [2:0] inflight_reads;
    always_comb begin
        inflight_reads = {2'd0, rd_latched_valid};
        for (int s = 0; s < OSRAM_READ_LATENCY; s++)
            inflight_reads = inflight_reads + {2'd0, rd_pipe_valid[s]};
    end

    wire wr_pop     = mem_wr_data_valid && mem_wr_data_ready;
    wire rd_push    = rd_latched_valid;
    wire can_issue  = (state == SEND_DATA) && (req_left != '0)
                    && ((fifo_cnt + inflight_reads - {2'd0, wr_pop}) < 3'd4);
    wire last_beat  = (beats_left == DMA_LEN_WIDTH'(1));

    assign busy              = !reset && (state != IDLE);
    assign done              = !reset && done_reg;
    assign osram_ren         = !reset && can_issue;
    assign osram_raddr       = read_addr;
    assign mem_wr_cmd_valid  = !reset && (state == COMMAND);
    assign mem_wr_cmd_addr   = row_addr;
    assign mem_wr_cmd_len    = groups;
    assign mem_wr_data_valid = !reset && (state == SEND_DATA) && (fifo_cnt != 3'd0);
    assign mem_wr_data       = reset ? '0 : fifo_data[fifo_rptr];
    assign mem_wr_data_strb  = reset ? '0 : (last_beat ? tail_strb : {BEAT_BYTES{1'b1}});
    assign mem_wr_data_last  = !reset && (state == SEND_DATA) && (fifo_cnt != 3'd0) && last_beat;

    always_ff @(posedge clock) begin
        if (reset) begin
            state         <= IDLE;
            done_reg      <= 1'b0;
            row_addr      <= '0;
            row_stride    <= '0;
            rows_left     <= '0;
            groups        <= '0;
            req_left      <= '0;
            beats_left    <= '0;
            tail_strb     <= '0;
            read_addr        <= '0;
            rd_pipe_valid    <= '0;
            rd_latched_valid <= 1'b0;
            rd_latched_data  <= '0;
            fifo_wptr        <= 2'd0;
            fifo_rptr        <= 2'd0;
            fifo_cnt         <= 3'd0;
            for (int k = 0; k < 4; k++) fifo_data[k] <= '0;
        end else begin
            done_reg <= 1'b0;

            rd_pipe_valid[0] <= osram_ren;
            for (int s = 1; s < OSRAM_READ_LATENCY; s++) begin
                rd_pipe_valid[s] <= rd_pipe_valid[s - 1];
            end

            rd_latched_valid <= rd_pipe_valid[OSRAM_READ_LATENCY-1];
            if (rd_pipe_valid[OSRAM_READ_LATENCY-1]) begin
                rd_latched_data <= osram_rdata;
            end

            if (rd_push) begin
                fifo_data[fifo_wptr] <= converted_bf16;
                fifo_wptr            <= fifo_wptr + 2'd1;
            end
            if (wr_pop) begin
                fifo_rptr <= fifo_rptr + 2'd1;
            end
            case ({rd_push, wr_pop})
                2'b10:   fifo_cnt <= fifo_cnt + 3'd1;
                2'b01:   fifo_cnt <= fifo_cnt - 3'd1;
                default: ;
            endcase

            case (state)
                IDLE: begin
                    if (start) begin
                        row_addr   <= cfg_dst_base_addr;
                        row_stride <= (cfg_dst_row_stride != '0)
                                    ? ADDR_WIDTH'(cfg_dst_row_stride)
                                    : ADDR_WIDTH'(cfg_groups * 64'(BEAT_BYTES));
                        rows_left  <= cfg_row_num_m;
                        groups     <= DMA_LEN_WIDTH'(cfg_groups);
                        tail_strb  <= cfg_tail_strb;
                        read_addr  <= '0;
                        fifo_wptr  <= 2'd0;
                        fifo_rptr  <= 2'd0;
                        fifo_cnt   <= 3'd0;
                        state      <= COMMAND;
                    end
                end

                COMMAND: begin
                    if (mem_wr_cmd_ready) begin
                        req_left   <= groups;
                        beats_left <= groups;
                        state      <= SEND_DATA;
                    end
                end

                SEND_DATA: begin
                    if (osram_ren) begin
                        read_addr <= read_addr + OSRAM_ADDR_WIDTH'(1);
                        req_left  <= req_left - DMA_LEN_WIDTH'(1);
                    end

                    if (wr_pop) begin
                        if (last_beat) begin
                            beats_left <= '0;
                            state      <= mem_wr_done ? ROW_COMPLETE : WAIT_RESPONSE;
                        end else begin
                            beats_left <= beats_left - DMA_LEN_WIDTH'(1);
                        end
                    end
                end

                WAIT_RESPONSE: begin
                    if (mem_wr_done)
                        state <= ROW_COMPLETE;
                end

                ROW_COMPLETE: begin
                    if (rows_left == ROW_COUNT_WIDTH'(1)) begin
                        rows_left <= '0;
                        done_reg  <= 1'b1;
                        state     <= IDLE;
                    end else begin
                        rows_left <= rows_left - ROW_COUNT_WIDTH'(1);
                        row_addr  <= row_addr + row_stride;
                        state     <= COMMAND;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    initial begin
        assert (DMA_DATA_WIDTH == ODMA_FP32_NUM * 16)
            else $fatal(1, "bnn_output_writer expects DMA_DATA_WIDTH == ODMA_FP32_NUM * 16");
    end
`else
    wire _unused_ok = &{1'b0, cfg_dst_row_stride};
`endif
endmodule

`default_nettype wire
