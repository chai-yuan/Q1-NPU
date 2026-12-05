`default_nettype none

/*
============================================================================
q1_sram_1rw_wrapper (Q1-NPU v3 通用单端口 1RW 同步 SRAM 浅包装)
----------------------------------------------------------------------------
模块职责：
- 统一封装片上 Wgt / Act / Acc / Aux 四类存储体所需的单端口 1RW 同步存储宏，
  严格遵循同拍非读即写、位宽 <= 160-bit、深度 <= 1024 的物理约束。
- 首版以 reg 阵列实现，不复位存储内容。后续接入编译器生成的 SRAM 宏时沿用本接口。
- 读延迟固定为 1 拍。第 n 拍采样 en && !we 和 addr，第 n+1 拍由请求方采样 rdata。
  请求方跟踪返回有效位，写拍或禁用拍不产生有效读返回。
- 支持可选字节写掩码 (wstrb)，当数据位宽不是 8 的整数倍或不需要字节写掩码时，
  上层可固定拉高全选掩码或通过参数关闭字节写掩码逻辑。
============================================================================
*/
module q1_sram_1rw_wrapper #(
    parameter int unsigned DATA_WIDTH   = 128,
    parameter int unsigned DEPTH        = 1024,
    parameter int unsigned ADDR_WIDTH   = $clog2(DEPTH),
    parameter int unsigned READ_LATENCY = 1,
    parameter bit          USE_WSTRB    = 1'b0,
    parameter int unsigned STRB_WIDTH   = (DATA_WIDTH + 7) / 8
) (
    input  wire                  clock,

    // 单端口 1RW 读写控制与数据接口
    input  wire                  en,
    input  wire                  we,
    input  wire [ADDR_WIDTH-1:0] addr,
    input  wire [DATA_WIDTH-1:0] wdata,
    input  wire [STRB_WIDTH-1:0] wstrb,
    output wire [DATA_WIDTH-1:0] rdata
);

    logic [DATA_WIDTH-1:0] mem [0:DEPTH-1];
    logic [DATA_WIDTH-1:0] rdata_q;

    generate
        if (USE_WSTRB) begin : g_wstrb
            always_ff @(posedge clock) begin
                if (en && we) begin
                    for (int b = 0; b < STRB_WIDTH; b++) begin
                        if (wstrb[b]) begin
                            for (int bit_i = 0; bit_i < 8; bit_i++) begin
                                if ((b * 8 + bit_i) < DATA_WIDTH) begin
                                    mem[addr][b * 8 + bit_i] <= wdata[b * 8 + bit_i];
                                end
                            end
                        end
                    end
                end
                if (en && !we) begin
                    rdata_q <= mem[addr];
                end
            end
        end else begin : g_no_wstrb
            wire _unused_wstrb = &{1'b0, wstrb};
            always_ff @(posedge clock) begin
                if (en && we) begin
                    mem[addr] <= wdata;
                end
                if (en && !we) begin
                    rdata_q <= mem[addr];
                end
            end
        end
    endgenerate

    assign rdata = rdata_q;

endmodule

`default_nettype wire
