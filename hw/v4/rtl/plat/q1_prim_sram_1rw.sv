`default_nettype none

/*
============================================================================
q1_prim_sram_1rw (Q1-NPU v4 平台抽象层：同步单口 1RW SRAM 原语)
----------------------------------------------------------------------------
模块职责与设计边界：
- TARGET_ASIC 按深度和位宽直接例化 ICS55 整字写宏，业务 RTL 不区分平台。
- TARGET_ASIC_STUB 仅用于剥离 SRAM 宏后评估逻辑面积与时序，不保存存储内容。
- TARGET_FPGA 显式例化 Xilinx `xpm_memory_spram`：DEPTH<=128 映射 distributed LUTRAM，
  其余映射 block RAM，READ_LATENCY_A=1，保持与 SIM/ASIC 相同的 1 拍读延迟。
- TARGET_SIM / TARGET_FPGA / TARGET_ASIC 的读写时序约定：
  - 上升沿采样控制与地址；en == 1 时按 we 执行整字写（we=1）或整字读（we=0），
    读数据在下一拍 rdata 有效（固定 1 拍延迟）；
  - 存储内容不复位，空闲拍（en=0）与写拍（en=1 && we=1）的 rdata 值无约定；
  - Acc / VSP 所需的额外 1 拍出口采样寄存器属于上层存储模块，严禁在本原语内
    重复增加读延迟。
============================================================================
*/
module q1_prim_sram_1rw #(
    parameter int unsigned WIDTH = 128,
    parameter int unsigned DEPTH = 1024
) (
    input  wire                     clock,

    input  wire                     en,
    input  wire                     we,
    input  wire [$clog2(DEPTH)-1:0] addr,
    input  wire [WIDTH-1:0]         wdata,
    output wire [WIDTH-1:0]         rdata
);

    q1_plat_check u_plat_check ();

`ifdef TARGET_ASIC

    // CEB / GWEB 低有效；MARE=0 使用 Liberty 表征的默认读裕量。
    if (DEPTH == 1024 && WIDTH == 128) begin : g_act_data
        ics55_ecos_sram_1024x128_m4_ww u_sram (
            .CLK(clock), .CEB(~en), .GWEB(~we), .A(addr), .D(wdata), .Q(rdata),
            .MARE(1'b0), .MAR(4'b1000));
    end else if (DEPTH == 128 && WIDTH == 33) begin : g_act_scale_or_imem
        ics55_ecos_sram_128x33_m4_ww u_sram (
            .CLK(clock), .CEB(~en), .GWEB(~we), .A(addr), .D(wdata), .Q(rdata),
            .MARE(1'b0), .MAR(4'b1000));
    end else if (DEPTH == 256 && WIDTH == 32) begin : g_pwl
        ics55_ecos_sram_256x32_m4_ww u_sram (
            .CLK(clock), .CEB(~en), .GWEB(~we), .A(addr), .D(wdata), .Q(rdata),
            .MARE(1'b0), .MAR(4'b1000));
    end else if (DEPTH == 128 && WIDTH == 128) begin : g_wgt_data
        ics55_ecos_sram_128x128_m4_ww u_sram (
            .CLK(clock), .CEB(~en), .GWEB(~we), .A(addr), .D(wdata), .Q(rdata),
            .MARE(1'b0), .MAR(4'b1000));
    end else if (DEPTH == 64 && WIDTH == 128) begin : g_wgt_scale
        ics55_ecos_sram_64x128_m4_ww u_sram (
            .CLK(clock), .CEB(~en), .GWEB(~we), .A(addr), .D(wdata), .Q(rdata),
            .MARE(1'b0), .MAR(4'b1000));
    end else if (DEPTH == 256 && WIDTH == 96) begin : g_acc
        ics55_ecos_sram_256x96_m4_ww u_sram (
            .CLK(clock), .CEB(~en), .GWEB(~we), .A(addr), .D(wdata), .Q(rdata),
            .MARE(1'b0), .MAR(4'b1000));
    end else if (DEPTH == 512 && WIDTH == 128) begin : g_vsp
        ics55_ecos_sram_512x128_m4_ww u_sram (
            .CLK(clock), .CEB(~en), .GWEB(~we), .A(addr), .D(wdata), .Q(rdata),
            .MARE(1'b0), .MAR(4'b1000));
    end else if (DEPTH == 256 && WIDTH == 128) begin : g_vsp_compact
        ics55_ecos_sram_256x128_m4_ww u_sram (
            .CLK(clock), .CEB(~en), .GWEB(~we), .A(addr), .D(wdata), .Q(rdata),
            .MARE(1'b0), .MAR(4'b1000));
    end else begin : g_unsupported
        ERROR_q1_prim_sram_1rw_unsupported_ICS55_geometry u_geometry_err();
    end

`elsif TARGET_ASIC_STUB

    // 沿用 v3 单寄存器占位模型，保留控制、地址和数据路径。
    logic [WIDTH-1:0] stub_reg;

    always_ff @(posedge clock) begin
        if (en) begin
            stub_reg <= wdata ^ WIDTH'({we, addr});
        end
    end

    assign rdata = stub_reg;

`elsif TARGET_FPGA

    // 参照 v3 q1_sram_1rw_wrapper：显式例化 Xilinx XPM 单端口 SRAM。
    // DEPTH <= 32 映射 distributed LUTRAM，其余映射 block RAM；READ_LATENCY_A=1
    // 与 v4 原语固定 1 拍读延迟约定一致。
    localparam bit          FPGA_USE_DIST   = (DEPTH <= 32);
    localparam int unsigned FPGA_MEM_PRIM   = FPGA_USE_DIST ? 1 : 2;  // 1=distributed, 2=block
    localparam int unsigned FPGA_WRITE_MODE = FPGA_USE_DIST ? 1 : 2;  // 1=read_first, 2=no_change

    generate
        if (1) begin : g_fpga_xpm
            xpm_memory_spram #(
                .ADDR_WIDTH_A        ($clog2(DEPTH)),
                .AUTO_SLEEP_TIME     (0),
                .BYTE_WRITE_WIDTH_A  (WIDTH),
                .CASCADE_HEIGHT      (0),
                .ECC_MODE            ("no_ecc"),
                .MEMORY_INIT_FILE    ("none"),
                .MEMORY_INIT_PARAM   ("0"),
                .MEMORY_OPTIMIZATION ("true"),
                .MEMORY_PRIMITIVE    (FPGA_MEM_PRIM),
                .MEMORY_SIZE         (DEPTH * WIDTH),
                .MESSAGE_CONTROL     (0),
                .READ_DATA_WIDTH_A   (WIDTH),
                .READ_LATENCY_A      (1),
                .READ_RESET_VALUE_A  ("0"),
                .RST_MODE_A          ("SYNC"),
                .SIM_ASSERT_CHK      (0),
                .USE_MEM_INIT        (0),
                .WAKEUP_TIME         ("disable_sleep"),
                .WRITE_DATA_WIDTH_A  (WIDTH),
                .WRITE_MODE_A        (FPGA_WRITE_MODE)
            ) u_xpm_spram (
                .clka           (clock),
                .rsta           (1'b0),
                .ena            (en),
                .regcea         (1'b1),
                .wea            (we),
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

`else

    // TARGET_SIM 使用同步读写推断模板。
    logic [WIDTH-1:0] mem [0:DEPTH-1];
    logic [WIDTH-1:0] rdata_q;

    always_ff @(posedge clock) begin
        if (en && we) begin
            mem[addr] <= wdata;
        end
        if (en && !we) begin
            rdata_q <= mem[addr];
        end
    end

    assign rdata = rdata_q;

`endif

endmodule

`default_nettype wire
