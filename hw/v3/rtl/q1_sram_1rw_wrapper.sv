`default_nettype none

/*
============================================================================
q1_sram_1rw_wrapper (Q1-NPU v3 通用单端口 1RW 同步 SRAM 浅包装)
----------------------------------------------------------------------------
模块职责：
- 统一封装片上 Wgt / Act / Acc / Aux 四类存储体所需的单端口 1RW 同步存储宏，
  严格遵循同拍非读即写、位宽 <= 160-bit、深度 <= 1024 的物理约束。
- 编译模式：定义 TARGET_ASIC 时按 DATA_WIDTH/DEPTH/USE_WSTRB 自动选择 ICS55 真实宏；
  未定义时使用 reg 阵列仿真模型，不复位存储内容。
- 读延迟：TARGET_ASIC 仅支持 READ_LATENCY=1；仿真模型支持 0/1，
  其中 0 为组合读、1 为寄存输出；READ_LATENCY > 1 直接报错。
- 支持可选字节写掩码 (wstrb)，仅 1024x128 宏支持字节写；其余几何要求 USE_WSTRB=0。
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

`ifdef TARGET_ASIC

    logic [DATA_WIDTH-1:0] macro_q;

    generate
        if (DATA_WIDTH == 144 && DEPTH == 256 && USE_WSTRB == 0) begin : g_256x144
            ics55_ecos_sram_256x144_m4_ww u_sram (
                .CLK  (clock),
                .CEB  (~en),
                .GWEB (~we),
                .A    (addr[7:0]),
                .D    (wdata[143:0]),
                .MARE (1'b0),
                .MAR  (4'b1000),
                .Q    (macro_q[143:0])
            );
        end else if (DATA_WIDTH == 128 && DEPTH == 1024 && USE_WSTRB == 1) begin : g_1024x128_wstrb
            logic [127:0] web;
            always_comb begin
                for (int b = 0; b < STRB_WIDTH; b++) begin
                    web[b*8 +: 8] = {8{~wstrb[b]}};
                end
            end
            ics55_ecos_sram_1024x128_m4 u_sram (
                .CLK  (clock),
                .CEB  (~en),
                .GWEB (~we),
                .WEB  (web),
                .A    (addr[9:0]),
                .D    (wdata[127:0]),
                .MARE (1'b0),
                .MAR  (4'b1000),
                .Q    (macro_q[127:0])
            );
        end else if (DATA_WIDTH == 128 && DEPTH == 1024 && USE_WSTRB == 0) begin : g_1024x128_full
            ics55_ecos_sram_1024x128_m4 u_sram (
                .CLK  (clock),
                .CEB  (~en),
                .GWEB (~we),
                .WEB  (128'h0),
                .A    (addr[9:0]),
                .D    (wdata[127:0]),
                .MARE (1'b0),
                .MAR  (4'b1000),
                .Q    (macro_q[127:0])
            );
        end else if (DATA_WIDTH == 33 && DEPTH == 128 && USE_WSTRB == 0) begin : g_128x33
            ics55_ecos_sram_128x33_m4_ww u_sram (
                .CLK  (clock),
                .CEB  (~en),
                .GWEB (~we),
                .A    (addr[6:0]),
                .D    (wdata[32:0]),
                .MARE (1'b0),
                .MAR  (4'b1000),
                .Q    (macro_q[32:0])
            );
        end else if (DATA_WIDTH == 128 && DEPTH == 256 && USE_WSTRB == 0) begin : g_256x128
            ics55_ecos_sram_256x128_m4_ww u_sram (
                .CLK  (clock),
                .CEB  (~en),
                .GWEB (~we),
                .A    (addr[7:0]),
                .D    (wdata[127:0]),
                .MARE (1'b0),
                .MAR  (4'b1000),
                .Q    (macro_q[127:0])
            );
        end else begin : g_unsupported
            initial $error("Unsupported v3 SRAM geometry: DATA_WIDTH=%0d DEPTH=%0d USE_WSTRB=%0b",
                           DATA_WIDTH, DEPTH, USE_WSTRB);
            assign macro_q = '0;
        end
    endgenerate

    generate
        if (READ_LATENCY != 1) begin : g_asic_lat_check
            initial $error("TARGET_ASIC q1_sram_1rw_wrapper only supports READ_LATENCY=1 (got %0d)",
                           READ_LATENCY);
        end
    endgenerate

    assign rdata = macro_q;

`elsif TARGET_ASIC_STUB

    // 寄存器占位模型（仅用于剥离 SRAM 宏评估纯逻辑时序与面积）
    logic [DATA_WIDTH-1:0] stub_reg;
    generate
        if (USE_WSTRB) begin : g_stub_wstrb
            always_ff @(posedge clock) begin
                if (en) begin
                    stub_reg <= wdata ^ DATA_WIDTH'({we, addr, wstrb});
                end
            end
        end else begin : g_stub_no_wstrb
            wire _unused_wstrb = &{1'b0, wstrb};
            always_ff @(posedge clock) begin
                if (en) begin
                    stub_reg <= wdata ^ DATA_WIDTH'({we, addr});
                end
            end
        end
    endgenerate
    assign rdata = stub_reg;

`else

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

    generate
        if (READ_LATENCY > 1) begin : g_sim_lat_check
            initial $error("q1_sram_1rw_wrapper simulation model only supports READ_LATENCY=0/1 (got %0d)",
                           READ_LATENCY);
        end
    endgenerate

    assign rdata = (READ_LATENCY == 0) ? mem[addr] : rdata_q;

`endif

endmodule

`default_nettype wire
