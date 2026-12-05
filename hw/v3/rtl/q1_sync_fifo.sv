`default_nettype none

/*
============================================================================
q1_sync_fifo (Q1-NPU v3 参数化同步 FIFO)
----------------------------------------------------------------------------
模块职责：
- 为指令前端派发后的 Load / Compute / Store 三条 32 深 128-bit 指令队列
  提供标准 valid/ready 同步缓冲，同时可复用于各执行引擎内部的数据/描述符队列。
- 支持同步复位与软复位清空，对外提供空满状态与当前占用计数以便观测与排空判断。
============================================================================
*/
module q1_sync_fifo #(
    parameter int unsigned DATA_WIDTH  = 128,
    parameter int unsigned DEPTH       = 32,
    parameter int unsigned COUNT_WIDTH = $clog2(DEPTH + 1)
) (
    input  wire                   clock,
    input  wire                   reset,

    // 入队侧接口
    input  wire                   in_valid,
    output wire                   in_ready,
    input  wire [DATA_WIDTH-1:0]  in_data,

    // 出队侧接口
    output wire                   out_valid,
    input  wire                   out_ready,
    output wire [DATA_WIDTH-1:0]  out_data,

    // 状态观测接口
    output wire                   empty,
    output wire                   full,
    output wire [COUNT_WIDTH-1:0] count
);

    localparam int unsigned PTR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1;

    logic [DATA_WIDTH-1:0]  mem [0:DEPTH-1];
    logic [PTR_W-1:0]       rd_ptr;
    logic [PTR_W-1:0]       wr_ptr;
    logic [COUNT_WIDTH-1:0] cnt_q;

    wire do_push = in_valid && in_ready;
    wire do_pop  = out_valid && out_ready;

    assign empty     = (cnt_q == '0);
    assign full      = (cnt_q == COUNT_WIDTH'(DEPTH));
    assign count     = cnt_q;

    assign in_ready  = !full;
    assign out_valid = !empty;
    assign out_data  = mem[rd_ptr];

    always_ff @(posedge clock) begin
        if (reset) begin
            rd_ptr <= '0;
            wr_ptr <= '0;
            cnt_q  <= '0;
        end else begin
            if (do_push) begin
                mem[wr_ptr] <= in_data;
                if (wr_ptr == PTR_W'(DEPTH - 1)) begin
                    wr_ptr <= '0;
                end else begin
                    wr_ptr <= wr_ptr + PTR_W'(1);
                end
            end

            if (do_pop) begin
                if (rd_ptr == PTR_W'(DEPTH - 1)) begin
                    rd_ptr <= '0;
                end else begin
                    rd_ptr <= rd_ptr + PTR_W'(1);
                end
            end

            case ({do_push, do_pop})
                2'b10:   cnt_q <= cnt_q + COUNT_WIDTH'(1);
                2'b01:   cnt_q <= cnt_q - COUNT_WIDTH'(1);
                default: cnt_q <= cnt_q;
            endcase
        end
    end

endmodule

`default_nettype wire
