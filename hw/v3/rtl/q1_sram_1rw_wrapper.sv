`default_nettype none

/*
============================================================================
q1_sram_1rw_wrapper (Q1-NPU v3 通用单端口 1RW 同步 SRAM 浅包装)
----------------------------------------------------------------------------
模块职责：
- 统一封装片上 Wgt / Act / Acc / Aux 四类存储体所需的单端口 1RW 同步存储宏，
  严格遵循同拍非读即写、位宽 <= 160-bit、深度 <= 1024 的物理约束。
- 编译模式（必须且仅能定义其一，否则编译/综合强制报错）：
  - `TARGET_ASIC`：按 DATA_WIDTH/DEPTH/USE_WSTRB 自动例化 ICS55 真实 SRAM 宏；
  - `TARGET_ASIC_STUB`：寄存器占位模型（剥离 SRAM 宏评估纯逻辑 PPA）；
  - `TARGET_FPGA`：显式例化 Xilinx `xpm_memory_spram` 原语（DEPTH<=128 映射为
    distributed LUTRAM，其余映射为 block RAM）；
  - `TARGET_SIM`：纯行为 reg 阵列仿真模型，不复位存储内容。
- 读延迟：TARGET_ASIC 仅支持 READ_LATENCY=1；TARGET_FPGA 支持 READ_LATENCY=1/2
  （2 拍时自动启用 BRAM 硬核输出寄存器 DOA_REG）；TARGET_SIM 支持 0/1。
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

    // 编译目标互斥与必选检查：必须且仅能定义 TARGET_ASIC / TARGET_ASIC_STUB / TARGET_FPGA / TARGET_SIM 之一
    localparam int unsigned TARGET_COUNT = 0
`ifdef TARGET_ASIC
        + 1
`endif
`ifdef TARGET_ASIC_STUB
        + 1
`endif
`ifdef TARGET_FPGA
        + 1
`endif
`ifdef TARGET_SIM
        + 1
`endif
        ;

    generate
        if (TARGET_COUNT != 1) begin : g_target_count_err
            ERROR_q1_sram_1rw_wrapper_must_define_exactly_one_TARGET_macro u_target_count_err();
        end
    endgenerate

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

`elsif TARGET_FPGA

    // Xilinx UltraScale+ / 7-Series 参数化单端口 SRAM 原语 (xpm_memory_spram)
    // - DEPTH <= 128（如 128x33 Act Scale 表）显式映射为 distributed LUTRAM（WRITE_MODE_A 必须为 read_first）
    // - 其余大容量存储体显式映射为 block RAM（WRITE_MODE_A = no_change，最低功耗与最佳时序）
    // - READ_LATENCY = 1 对应 DOA_REG = 0；READ_LATENCY = 2 对应启用 BRAM 硬核输出寄存器 DOA_REG = 1
    localparam bit          FPGA_USE_DIST     = (DEPTH <= 128);
    localparam int unsigned FPGA_MEM_PRIM     = FPGA_USE_DIST ? 1 : 2;  // 1=distributed, 2=block
    localparam int unsigned FPGA_WRITE_MODE   = FPGA_USE_DIST ? 1 : 2;  // 1=read_first, 2=no_change
    localparam int unsigned FPGA_BYTE_WR_W    = USE_WSTRB ? 8 : DATA_WIDTH;
    localparam int unsigned FPGA_WEA_W        = USE_WSTRB ? STRB_WIDTH : 1;

    generate
        if (READ_LATENCY != 1 && READ_LATENCY != 2) begin : g_fpga_lat_err
            ERROR_q1_sram_1rw_wrapper_TARGET_FPGA_unsupported_READ_LATENCY u_lat_err();
        end
        if (USE_WSTRB && ((DATA_WIDTH % 8) != 0)) begin : g_fpga_wstrb_err
            ERROR_q1_sram_1rw_wrapper_TARGET_FPGA_wstrb_requires_byte_aligned_width u_wstrb_err();
        end
    endgenerate

    wire [FPGA_WEA_W-1:0] fpga_wea;
    generate
        if (USE_WSTRB) begin : g_fpga_wea_wstrb
            assign fpga_wea = we ? wstrb : {FPGA_WEA_W{1'b0}};
        end else begin : g_fpga_wea_full
            wire _unused_wstrb = &{1'b0, wstrb};
            assign fpga_wea = we;
        end
    endgenerate

    generate
        if (1) begin : g_fpga_xpm
            xpm_memory_spram #(
                .ADDR_WIDTH_A        (ADDR_WIDTH),
                .AUTO_SLEEP_TIME     (0),
                .BYTE_WRITE_WIDTH_A  (FPGA_BYTE_WR_W),
                .CASCADE_HEIGHT      (0),
                .ECC_MODE            ("no_ecc"),
                .MEMORY_INIT_FILE    ("none"),
                .MEMORY_INIT_PARAM   ("0"),
                .MEMORY_OPTIMIZATION ("true"),
                .MEMORY_PRIMITIVE    (FPGA_MEM_PRIM),
                .MEMORY_SIZE         (DEPTH * DATA_WIDTH),
                .MESSAGE_CONTROL     (0),
                .READ_DATA_WIDTH_A   (DATA_WIDTH),
                .READ_LATENCY_A      (READ_LATENCY),
                .READ_RESET_VALUE_A  ("0"),
                .RST_MODE_A          ("SYNC"),
                .SIM_ASSERT_CHK      (0),
                .USE_MEM_INIT        (0),
                .WAKEUP_TIME         ("disable_sleep"),
                .WRITE_DATA_WIDTH_A  (DATA_WIDTH),
                .WRITE_MODE_A        (FPGA_WRITE_MODE)
            ) u_xpm_spram (
                .clka           (clock),
                .rsta           (1'b0),
                .ena            (en),
                .regcea         (1'b1),
                .wea            (fpga_wea),
                .addra          (addr),
                .dina           (wdata),
                .douta          (rdata),
                .injectsbiterra (1'b0),
                .injectdbiterra (1'b0),
                .sbiterra       (),
                .dbiterra       (),
                .sleep          (1'b0)
            );
        end
    endgenerate

`elsif TARGET_SIM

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

`else

    // 未命中任何目标宏时强制编译/综合失败，禁止静默回退到行为模型
    ERROR_q1_sram_1rw_wrapper_requires_TARGET_ASIC_FPGA_or_SIM u_missing_target_err();

`endif

endmodule

`default_nettype wire
