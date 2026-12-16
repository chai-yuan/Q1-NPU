`default_nettype none

/*
============================================================================
q1_prim_fifo (Q1-NPU v4 平台抽象层：同步 FWFT FIFO 原语)
----------------------------------------------------------------------------
模块职责与设计边界：
- 隔离 SIM / FPGA（深度 >= 16 可映射分布式 LUTRAM）/ ASIC（紧凑 DFF 阵列）的
  同步 FIFO 物理实现，确保三平台保持严格周期级等价。
- 握手、空位与复位契约：
  - 首字直通（FWFT）：非空时持续展示队首 out_data，受阻（!out_ready）时保持
    输出稳定；空队时不设 in_data -> out_data 组合旁通；
  - 两端均在 valid && ready 拍完成传输；不设 out_ready -> in_ready 组合旁路
    （满队即 free_count == 0 时 in_ready 恒为 0），避免跨模块形成组合环；
  - free_count 输出拍初可用空位数（0..DEPTH）；
  - reset 为同步高有效，仅清读写指针与计数（不复位数据阵列），上层可将批次
    start 或 abort 清队信号直接或入 reset 实现同步 Flush。
============================================================================
*/
module q1_prim_fifo #(
    parameter int unsigned WIDTH = 128,
    parameter int unsigned DEPTH = 16
) (
    input  wire                       clock,
    input  wire                       reset,

    input  wire                       in_valid,
    output wire                       in_ready,
    input  wire [WIDTH-1:0]           in_data,

    output wire                       out_valid,
    input  wire                       out_ready,
    output wire [WIDTH-1:0]           out_data,

    output wire [$clog2(DEPTH+1)-1:0] free_count
);

    q1_plat_check u_plat_check ();

    localparam int unsigned PTR_W   = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam int unsigned COUNT_W = $clog2(DEPTH + 1);

    logic [PTR_W-1:0]   rd_ptr;
    logic [PTR_W-1:0]   wr_ptr;
    logic [COUNT_W-1:0] cnt_q;

    wire do_push = in_valid && in_ready;
    wire do_pop  = out_valid && out_ready;

    assign in_ready   = (cnt_q != COUNT_W'(DEPTH));
    assign out_valid  = (cnt_q != '0);
    assign free_count = COUNT_W'(DEPTH) - cnt_q;

    // 各平台共用握手与指针逻辑，显式回绕以支持非 2 的幂深度。
    function automatic logic [PTR_W-1:0] advance(input logic [PTR_W-1:0] ptr);
        return (ptr == PTR_W'(DEPTH - 1)) ? '0 : ptr + PTR_W'(1);
    endfunction

    always_ff @(posedge clock) begin
        if (reset) begin
            rd_ptr <= '0;
            wr_ptr <= '0;
            cnt_q  <= '0;
        end else begin
            if (do_push) begin
                wr_ptr <= advance(wr_ptr);
            end
            if (do_pop) begin
                rd_ptr <= advance(rd_ptr);
            end

            case ({do_push, do_pop})
                2'b10:   cnt_q <= cnt_q + COUNT_W'(1);
                2'b01:   cnt_q <= cnt_q - COUNT_W'(1);
                default: cnt_q <= cnt_q;
            endcase
        end
    end

    // 各平台共用同步写、组合读阵列，TARGET_ASIC_STUB 也保留队列数据。
    logic [WIDTH-1:0] mem [0:DEPTH-1];

    always_ff @(posedge clock) begin
        if (!reset && do_push) begin
            mem[wr_ptr] <= in_data;
        end
    end

    assign out_data = mem[rd_ptr];

endmodule

`default_nettype wire
