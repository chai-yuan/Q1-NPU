`default_nettype none

/*
============================================================================
q1_soc_top (Q1-Probe: 平台接入、AXI4 带宽/延迟剖析与板级自检探针核)
----------------------------------------------------------------------------
定位与设计目标：
- 与 Q1-NPU v2/v3 的 q1_soc_top 保持 100% 一致的外部端口签名（ap_clk / ap_rst_n /
  irq / s_axi_control_* / m_axi_gmem_*），用于任何新平台（Zynq MPSoC / 大型 FPGA /
  ASIC 后端流程）的快速 Bring-up、驱动联调与真实内存延迟/带宽测绘。
- 零 SRAM 宏依赖，逻辑规模仅 ~1K LUT，FPGA 综合与生成比特流耗时极短；在板级环境与
  驱动验证通过后，可在 Vivado Block Design 中直接一键替换为真正的 q1_soc_top。
- 支持 4 种测试模式：
    0: MODE_NOP   — 不发 AXI 访存，测试 MMIO 读写、CORE_ID 与 IRQ 中断链路
    1: MODE_READ  — 顺序读测试（支持 1..8 Outstanding 与 4KiB 边界切分）+ 64b 校验和
    2: MODE_WRITE — 顺序写确定性样式（供 CPU 校验与 Cache 一致性验证）
    3: MODE_COPY  — 片上 64 深 FIFO 双向搬运（SRC -> DST）+ 64b 校验和
- 内置硬件延迟与反压计数器（AR->首拍 R 延迟 min/max/sum、WLAST->B 延迟 min/max/sum、
  AR/AW/W 反压拍数），实测参数可直接反哺 Verilator 仿真内存模型。
============================================================================
*/
module q1_soc_top #(
    parameter int unsigned C_S_AXI_CONTROL_ADDR_WIDTH = 16,
    parameter int unsigned C_S_AXI_CONTROL_DATA_WIDTH = 32,

    parameter int unsigned C_M_AXI_GMEM_ID_WIDTH      = 8,
    parameter int unsigned C_M_AXI_GMEM_ADDR_WIDTH    = 32,
    parameter int unsigned C_M_AXI_GMEM_DATA_WIDTH    = 64,
    parameter int unsigned C_M_AXI_GMEM_AWUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_GMEM_ARUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_GMEM_WUSER_WIDTH   = 1,
    parameter int unsigned C_M_AXI_GMEM_RUSER_WIDTH   = 1,
    parameter int unsigned C_M_AXI_GMEM_BUSER_WIDTH   = 1
) (
    // 全局时钟、同步低有效复位与中断
    input  wire                                       ap_clk,
    input  wire                                       ap_rst_n,
    output wire                                       irq,

    // 全局内存 AXI4 Full Master 接口 (m_axi_gmem_*)
    output wire                                       m_axi_gmem_AWVALID,
    input  wire                                       m_axi_gmem_AWREADY,
    output wire [C_M_AXI_GMEM_ADDR_WIDTH-1:0]         m_axi_gmem_AWADDR,
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_AWID,
    output wire [C_M_AXI_GMEM_AWUSER_WIDTH-1:0]       m_axi_gmem_AWUSER,
    output wire [7:0]                                 m_axi_gmem_AWLEN,
    output wire [2:0]                                 m_axi_gmem_AWSIZE,
    output wire [1:0]                                 m_axi_gmem_AWBURST,
    output wire [1:0]                                 m_axi_gmem_AWLOCK,
    output wire [3:0]                                 m_axi_gmem_AWCACHE,
    output wire [2:0]                                 m_axi_gmem_AWPROT,
    output wire [3:0]                                 m_axi_gmem_AWQOS,
    output wire [3:0]                                 m_axi_gmem_AWREGION,

    output wire                                       m_axi_gmem_WVALID,
    input  wire                                       m_axi_gmem_WREADY,
    output wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]         m_axi_gmem_WDATA,
    output wire [(C_M_AXI_GMEM_DATA_WIDTH/8)-1:0]     m_axi_gmem_WSTRB,
    output wire                                       m_axi_gmem_WLAST,
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_WID,
    output wire [C_M_AXI_GMEM_WUSER_WIDTH-1:0]        m_axi_gmem_WUSER,

    input  wire                                       m_axi_gmem_BVALID,
    output wire                                       m_axi_gmem_BREADY,
    input  wire [1:0]                                 m_axi_gmem_BRESP,
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_BID,
    input  wire [C_M_AXI_GMEM_BUSER_WIDTH-1:0]        m_axi_gmem_BUSER,

    output wire                                       m_axi_gmem_ARVALID,
    input  wire                                       m_axi_gmem_ARREADY,
    output wire [C_M_AXI_GMEM_ADDR_WIDTH-1:0]         m_axi_gmem_ARADDR,
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_ARID,
    output wire [C_M_AXI_GMEM_ARUSER_WIDTH-1:0]       m_axi_gmem_ARUSER,
    output wire [7:0]                                 m_axi_gmem_ARLEN,
    output wire [2:0]                                 m_axi_gmem_ARSIZE,
    output wire [1:0]                                 m_axi_gmem_ARBURST,
    output wire [1:0]                                 m_axi_gmem_ARLOCK,
    output wire [3:0]                                 m_axi_gmem_ARCACHE,
    output wire [2:0]                                 m_axi_gmem_ARPROT,
    output wire [3:0]                                 m_axi_gmem_ARQOS,
    output wire [3:0]                                 m_axi_gmem_ARREGION,

    input  wire                                       m_axi_gmem_RVALID,
    output wire                                       m_axi_gmem_RREADY,
    input  wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]         m_axi_gmem_RDATA,
    input  wire [1:0]                                 m_axi_gmem_RRESP,
    input  wire                                       m_axi_gmem_RLAST,
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_RID,
    input  wire [C_M_AXI_GMEM_RUSER_WIDTH-1:0]        m_axi_gmem_RUSER,

    // 宿主机控制 AXI4-Lite Slave 接口 (s_axi_control_*)
    input  wire                                       s_axi_control_AWVALID,
    output wire                                       s_axi_control_AWREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]      s_axi_control_AWADDR,

    input  wire                                       s_axi_control_WVALID,
    output wire                                       s_axi_control_WREADY,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]      s_axi_control_WDATA,
    input  wire [(C_S_AXI_CONTROL_DATA_WIDTH/8)-1:0]  s_axi_control_WSTRB,

    output wire                                       s_axi_control_BVALID,
    input  wire                                       s_axi_control_BREADY,
    output wire [1:0]                                 s_axi_control_BRESP,

    input  wire                                       s_axi_control_ARVALID,
    output wire                                       s_axi_control_ARREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]      s_axi_control_ARADDR,

    output wire                                       s_axi_control_RVALID,
    input  wire                                       s_axi_control_RREADY,
    output wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]      s_axi_control_RDATA,
    output wire [1:0]                                 s_axi_control_RRESP
);
    // ------------------------------------------------------------------------
    // 常量定义
    // ------------------------------------------------------------------------
    localparam logic [31:0] CORE_ID_VALUE   = 32'h5131_5052; // "Q1PR"
    localparam int unsigned BEAT_BYTES      = C_M_AXI_GMEM_DATA_WIDTH / 8;
    localparam int unsigned BEAT_SHIFT      = $clog2(BEAT_BYTES);
    localparam int unsigned BEATS_PER_4K    = 4096 / BEAT_BYTES;
    localparam int unsigned COPY_FIFO_DEPTH = 64;
    localparam int unsigned COPY_FIFO_PTRW  = $clog2(COPY_FIFO_DEPTH);
    localparam int unsigned COPY_MAX_BURST  = 32;
    localparam int unsigned MAX_OUT_CAP     = 8;

    localparam logic [1:0] MODE_NOP         = 2'd0;
    localparam logic [1:0] MODE_READ        = 2'd1;
    localparam logic [1:0] MODE_WRITE       = 2'd2;
    localparam logic [1:0] MODE_COPY        = 2'd3;

    // 寄存器字节偏移
    localparam logic [7:0] REG_CTRL_STATUS       = 8'h00;
    localparam logic [7:0] REG_CYCLE_CNT         = 8'h04;
    localparam logic [7:0] REG_CFG_MODE          = 8'h08;
    localparam logic [7:0] REG_CFG_BEATS         = 8'h0C;
    localparam logic [7:0] REG_DATA_BASE_LO      = 8'h10;
    localparam logic [7:0] REG_DATA_BASE_HI      = 8'h14;
    localparam logic [7:0] REG_SCRATCH           = 8'h18;
    localparam logic [7:0] REG_ERR_CODE          = 8'h1C;
    localparam logic [7:0] REG_CORE_ID           = 8'h20;
    localparam logic [7:0] REG_SRC_OFFSET        = 8'h24;
    localparam logic [7:0] REG_DST_OFFSET        = 8'h28;
    localparam logic [7:0] REG_AXI_ATTR          = 8'h2C;
    localparam logic [7:0] REG_CHECKSUM_LO       = 8'h30;
    localparam logic [7:0] REG_CHECKSUM_HI       = 8'h34;
    localparam logic [7:0] REG_AR_CNT            = 8'h38;
    localparam logic [7:0] REG_AW_CNT            = 8'h3C;
    localparam logic [7:0] REG_RD_FIRST_LAT_MIN  = 8'h40;
    localparam logic [7:0] REG_RD_FIRST_LAT_MAX  = 8'h44;
    localparam logic [7:0] REG_RD_FIRST_LAT_SLO  = 8'h48;
    localparam logic [7:0] REG_RD_FIRST_LAT_SHI  = 8'h4C;
    localparam logic [7:0] REG_WR_B_LAT_MIN      = 8'h50;
    localparam logic [7:0] REG_WR_B_LAT_MAX      = 8'h54;
    localparam logic [7:0] REG_WR_B_LAT_SLO      = 8'h58;
    localparam logic [7:0] REG_WR_B_LAT_SHI      = 8'h5C;
    localparam logic [7:0] REG_RD_STALL_CNT      = 8'h60;
    localparam logic [7:0] REG_WR_STALL_CNT      = 8'h64;

    wire clock = ap_clk;
    wire reset = ~ap_rst_n;

    wire _unused_inputs = &{
        1'b0,
        m_axi_gmem_BID,
        m_axi_gmem_BUSER,
        m_axi_gmem_RID,
        m_axi_gmem_RUSER
    };

    // ------------------------------------------------------------------------
    // 工具函数
    // ------------------------------------------------------------------------
    function automatic logic [31:0] apply_wstrb(
        input logic [31:0] old_val,
        input logic [31:0] new_val,
        input logic [3:0]  strb
    );
        logic [31:0] res;
        res[7:0]   = strb[0] ? new_val[7:0]   : old_val[7:0];
        res[15:8]  = strb[1] ? new_val[15:8]  : old_val[15:8];
        res[23:16] = strb[2] ? new_val[23:16] : old_val[23:16];
        res[31:24] = strb[3] ? new_val[31:24] : old_val[31:24];
        return res;
    endfunction

    function automatic logic [63:0] fold_to_64(
        input logic [C_M_AXI_GMEM_DATA_WIDTH-1:0] beat_data
    );
        logic [63:0] acc;
        acc = 64'd0;
        for (int i = 0; i < C_M_AXI_GMEM_DATA_WIDTH / 64; i++) begin
            acc = acc ^ beat_data[i*64 +: 64];
        end
        return acc;
    endfunction

    function automatic logic [63:0] step_checksum(
        input logic [63:0] cur,
        input logic [63:0] word
    );
        return {cur[62:0], cur[63]} ^ word;
    endfunction

    function automatic logic [C_M_AXI_GMEM_DATA_WIDTH-1:0] gen_write_pattern(
        input logic [31:0] seed,
        input logic [31:0] idx
    );
        logic [C_M_AXI_GMEM_DATA_WIDTH-1:0] pat;
        pat = '0;
        for (int i = 0; i < C_M_AXI_GMEM_DATA_WIDTH / 64; i++) begin
            logic [31:0] lane_idx;
            lane_idx = idx + 32'(i);
            pat[i*64 +: 64] = {~(seed + lane_idx), (seed ^ lane_idx)};
        end
        return pat;
    endfunction

    function automatic logic [8:0] calc_sub_burst(
        input logic [C_M_AXI_GMEM_ADDR_WIDTH-1:0] addr,
        input logic [31:0]                        rem_beats,
        input logic [8:0]                         max_burst
    );
        logic [9:0] beats_to_4k;
        logic [9:0] cap_a;
        logic [9:0] cap_b;
        beats_to_4k = 10'(BEATS_PER_4K) - {1'b0, addr[11:BEAT_SHIFT]};
        cap_a = (rem_beats > {23'd0, max_burst}) ? {1'b0, max_burst} : rem_beats[9:0];
        cap_b = (cap_a > beats_to_4k) ? beats_to_4k : cap_a;
        return cap_b[8:0];
    endfunction

    // ------------------------------------------------------------------------
    // 控制与状态寄存器
    // ------------------------------------------------------------------------
    typedef enum logic [1:0] {
        S_IDLE  = 2'd0,
        S_RUN   = 2'd1,
        S_DRAIN = 2'd2
    } top_state_e;

    top_state_e  state_q;
    logic        done_q;
    logic        error_q;
    logic        irq_en_q;
    logic [4:0]  err_code_q;

    logic [31:0] cycle_cnt_q;
    logic [31:0] cfg_mode_q;
    logic [31:0] cfg_beats_q;
    logic [31:0] data_base_lo_q;
    logic [31:0] data_base_hi_q;
    logic [31:0] scratch_q;
    logic [31:0] src_offset_q;
    logic [31:0] dst_offset_q;
    logic [31:0] axi_attr_q;

    logic [63:0] checksum_q;
    logic [31:0] ar_cnt_q;
    logic [31:0] aw_cnt_q;
    logic [31:0] rd_first_lat_min_q;
    logic [31:0] rd_first_lat_max_q;
    logic [63:0] rd_first_lat_sum_q;
    logic [31:0] wr_b_lat_min_q;
    logic [31:0] wr_b_lat_max_q;
    logic [63:0] wr_b_lat_sum_q;
    logic [31:0] rd_stall_cnt_q;
    logic [31:0] wr_stall_cnt_q;

    // 解析后的运行配置快照
    logic [1:0]  run_mode_q;
    logic [8:0]  run_burst_len_q;
    logic [3:0]  run_max_out_q;

    wire busy_w    = (state_q != S_IDLE);
    wire soc_busy  = busy_w;
    wire soc_done  = done_q;
    wire soc_error = error_q;
    assign irq     = irq_en_q && (done_q || error_q);

    // ------------------------------------------------------------------------
    // AXI4-Lite 从口握手
    // ------------------------------------------------------------------------
    logic                                  aw_held_q;
    logic [C_S_AXI_CONTROL_ADDR_WIDTH-1:0] aw_addr_q;
    logic                                  w_held_q;
    logic [31:0]                           w_data_q;
    logic [3:0]                            w_strb_q;
    logic                                  b_valid_q;

    logic                                  r_valid_q;
    logic [31:0]                           r_data_q;

    assign s_axi_control_AWREADY = !aw_held_q && !b_valid_q;
    assign s_axi_control_WREADY  = !w_held_q  && !b_valid_q;
    assign s_axi_control_BVALID  = b_valid_q;
    assign s_axi_control_BRESP   = 2'b00;

    assign s_axi_control_ARREADY = !r_valid_q;
    assign s_axi_control_RVALID  = r_valid_q;
    assign s_axi_control_RDATA   = r_data_q;
    assign s_axi_control_RRESP   = 2'b00;

    wire aw_fire = s_axi_control_AWVALID && s_axi_control_AWREADY;
    wire w_fire  = s_axi_control_WVALID  && s_axi_control_WREADY;
    wire wr_exec = (aw_held_q || aw_fire) && (w_held_q || w_fire) && !b_valid_q;

    wire [7:0]  wr_addr = aw_held_q ? aw_addr_q[7:0] : s_axi_control_AWADDR[7:0];
    wire [31:0] wr_data = w_held_q  ? w_data_q       : s_axi_control_WDATA;
    wire [3:0]  wr_strb = w_held_q  ? w_strb_q       : s_axi_control_WSTRB;

    wire ar_fire_ctrl = s_axi_control_ARVALID && s_axi_control_ARREADY;

    logic [31:0] ctrl_rd_mux;
    always_comb begin
        unique case (s_axi_control_ARADDR[7:0])
            REG_CTRL_STATUS:      ctrl_rd_mux = {23'd0, irq_en_q, 4'd0, error_q, busy_w, done_q, 1'b0};
            REG_CYCLE_CNT:        ctrl_rd_mux = cycle_cnt_q;
            REG_CFG_MODE:         ctrl_rd_mux = cfg_mode_q;
            REG_CFG_BEATS:        ctrl_rd_mux = cfg_beats_q;
            REG_DATA_BASE_LO:     ctrl_rd_mux = data_base_lo_q;
            REG_DATA_BASE_HI:     ctrl_rd_mux = data_base_hi_q;
            REG_SCRATCH:          ctrl_rd_mux = scratch_q;
            REG_ERR_CODE:         ctrl_rd_mux = {27'd0, err_code_q};
            REG_CORE_ID:          ctrl_rd_mux = CORE_ID_VALUE;
            REG_SRC_OFFSET:       ctrl_rd_mux = src_offset_q;
            REG_DST_OFFSET:       ctrl_rd_mux = dst_offset_q;
            REG_AXI_ATTR:         ctrl_rd_mux = axi_attr_q;
            REG_CHECKSUM_LO:      ctrl_rd_mux = checksum_q[31:0];
            REG_CHECKSUM_HI:      ctrl_rd_mux = checksum_q[63:32];
            REG_AR_CNT:           ctrl_rd_mux = ar_cnt_q;
            REG_AW_CNT:           ctrl_rd_mux = aw_cnt_q;
            REG_RD_FIRST_LAT_MIN: ctrl_rd_mux = rd_first_lat_min_q;
            REG_RD_FIRST_LAT_MAX: ctrl_rd_mux = rd_first_lat_max_q;
            REG_RD_FIRST_LAT_SLO: ctrl_rd_mux = rd_first_lat_sum_q[31:0];
            REG_RD_FIRST_LAT_SHI: ctrl_rd_mux = rd_first_lat_sum_q[63:32];
            REG_WR_B_LAT_MIN:     ctrl_rd_mux = wr_b_lat_min_q;
            REG_WR_B_LAT_MAX:     ctrl_rd_mux = wr_b_lat_max_q;
            REG_WR_B_LAT_SLO:     ctrl_rd_mux = wr_b_lat_sum_q[31:0];
            REG_WR_B_LAT_SHI:     ctrl_rd_mux = wr_b_lat_sum_q[63:32];
            REG_RD_STALL_CNT:     ctrl_rd_mux = rd_stall_cnt_q;
            REG_WR_STALL_CNT:     ctrl_rd_mux = wr_stall_cnt_q;
            default:              ctrl_rd_mux = 32'd0;
        endcase
    end

    // ------------------------------------------------------------------------
    // 片上 Copy FIFO（64 深，用于 MODE_COPY 解耦读写）
    // ------------------------------------------------------------------------
    logic [C_M_AXI_GMEM_DATA_WIDTH-1:0] copy_fifo_mem [0:COPY_FIFO_DEPTH-1];
    logic [COPY_FIFO_PTRW-1:0]          copy_wr_ptr_q;
    logic [COPY_FIFO_PTRW-1:0]          copy_rd_ptr_q;
    logic [COPY_FIFO_PTRW:0]            copy_cnt_q;
    logic [COPY_FIFO_PTRW:0]            copy_reserved_q; // 已被已发射 AW 预留的拍数

    wire copy_fifo_full  = (copy_cnt_q == (COPY_FIFO_PTRW+1)'(COPY_FIFO_DEPTH));
    wire copy_fifo_empty = (copy_cnt_q == '0);
    wire [COPY_FIFO_PTRW:0] copy_avail_for_aw = copy_cnt_q - copy_reserved_q;

    // ------------------------------------------------------------------------
    // AXI4 读通道状态机（支持 1..8 Outstanding AR）
    // ------------------------------------------------------------------------
    logic                                  rd_ar_valid_q;
    logic [C_M_AXI_GMEM_ADDR_WIDTH-1:0]    rd_ar_addr_q;
    logic [7:0]                            rd_ar_len_q;
    logic [C_M_AXI_GMEM_ADDR_WIDTH-1:0]    rd_next_addr_q;
    logic [31:0]                           rd_rem_beats_q;
    logic [3:0]                            rd_inflight_q;
    logic                                  rd_first_beat_q;

    logic [31:0]                           ar_ts_fifo [0:MAX_OUT_CAP-1];
    logic [2:0]                            ar_ts_wr_ptr_q;
    logic [2:0]                            ar_ts_rd_ptr_q;

    wire rd_mode_active = (run_mode_q == MODE_READ) || (run_mode_q == MODE_COPY);
    wire rd_ar_fire     = rd_ar_valid_q && m_axi_gmem_ARREADY;
    wire rd_r_ready_w   = (rd_inflight_q != 4'd0) &&
                          ((state_q == S_DRAIN) || (run_mode_q != MODE_COPY) || !copy_fifo_full);
    wire rd_r_fire      = m_axi_gmem_RVALID && rd_r_ready_w;
    wire rd_r_last_fire = rd_r_fire && m_axi_gmem_RLAST;

    // ------------------------------------------------------------------------
    // AXI4 写通道状态机（支持 1..8 Outstanding AW/B，W 按序消费 AW 队列）
    // ------------------------------------------------------------------------
    logic                                  wr_aw_valid_q;
    logic [C_M_AXI_GMEM_ADDR_WIDTH-1:0]    wr_aw_addr_q;
    logic [7:0]                            wr_aw_len_q;
    logic [C_M_AXI_GMEM_ADDR_WIDTH-1:0]    wr_next_addr_q;
    logic [31:0]                           wr_rem_beats_q;
    logic [3:0]                            wr_b_inflight_q;

    // AW -> W 长度保序队列
    logic [7:0]                            aw_len_fifo [0:MAX_OUT_CAP-1];
    logic [2:0]                            aw_len_wr_ptr_q;
    logic [2:0]                            aw_len_rd_ptr_q;
    logic [3:0]                            aw_len_cnt_q;

    // W 通道当前活跃突发
    logic                                  wr_w_active_q;
    logic [7:0]                            wr_w_rem_q;
    logic [31:0]                           wr_beat_idx_q;

    // WLAST -> B 时间戳保序队列
    logic [31:0]                           wlast_ts_fifo [0:MAX_OUT_CAP-1];
    logic [2:0]                            wlast_ts_wr_ptr_q;
    logic [2:0]                            wlast_ts_rd_ptr_q;

    wire wr_mode_active = (run_mode_q == MODE_WRITE) || (run_mode_q == MODE_COPY);
    wire wr_aw_fire     = wr_aw_valid_q && m_axi_gmem_AWREADY;
    wire wr_w_valid_w   = wr_w_active_q &&
                          ((run_mode_q != MODE_COPY) || !copy_fifo_empty || (state_q == S_DRAIN));
    wire wr_w_fire      = wr_w_valid_w && m_axi_gmem_WREADY;
    wire wr_w_last_w    = (wr_w_rem_q == 8'd0);
    wire wr_w_last_fire = wr_w_fire && wr_w_last_w;
    wire wr_b_ready_w   = (wr_b_inflight_q != 4'd0);
    wire wr_b_fire      = m_axi_gmem_BVALID && wr_b_ready_w;

    // 完成判定
    wire rd_all_done = !rd_mode_active ||
                       ((rd_rem_beats_q == 32'd0) && !rd_ar_valid_q && (rd_inflight_q == 4'd0));
    wire wr_all_done = !wr_mode_active ||
                       ((wr_rem_beats_q == 32'd0) && !wr_aw_valid_q &&
                        (aw_len_cnt_q == 4'd0) && !wr_w_active_q && (wr_b_inflight_q == 4'd0));
    wire drain_done  = !rd_ar_valid_q && (rd_inflight_q == 4'd0) &&
                       !wr_aw_valid_q && (aw_len_cnt_q == 4'd0) &&
                       !wr_w_active_q && (wr_b_inflight_q == 4'd0);

    // ------------------------------------------------------------------------
    // AXI4 Full Master 输出连线
    // ------------------------------------------------------------------------
    assign m_axi_gmem_ARVALID  = rd_ar_valid_q;
    assign m_axi_gmem_ARADDR   = rd_ar_addr_q;
    assign m_axi_gmem_ARID     = '0;
    assign m_axi_gmem_ARUSER   = '0;
    assign m_axi_gmem_ARLEN    = rd_ar_len_q;
    assign m_axi_gmem_ARSIZE   = 3'(BEAT_SHIFT);
    assign m_axi_gmem_ARBURST  = 2'b01; // INCR
    assign m_axi_gmem_ARLOCK   = 2'b00;
    assign m_axi_gmem_ARCACHE  = axi_attr_q[3:0];
    assign m_axi_gmem_ARPROT   = axi_attr_q[10:8];
    assign m_axi_gmem_ARQOS    = axi_attr_q[19:16];
    assign m_axi_gmem_ARREGION = 4'b0000;
    assign m_axi_gmem_RREADY   = rd_r_ready_w;

    assign m_axi_gmem_AWVALID  = wr_aw_valid_q;
    assign m_axi_gmem_AWADDR   = wr_aw_addr_q;
    assign m_axi_gmem_AWID     = '0;
    assign m_axi_gmem_AWUSER   = '0;
    assign m_axi_gmem_AWLEN    = wr_aw_len_q;
    assign m_axi_gmem_AWSIZE   = 3'(BEAT_SHIFT);
    assign m_axi_gmem_AWBURST  = 2'b01; // INCR
    assign m_axi_gmem_AWLOCK   = 2'b00;
    assign m_axi_gmem_AWCACHE  = axi_attr_q[7:4];
    assign m_axi_gmem_AWPROT   = axi_attr_q[14:12];
    assign m_axi_gmem_AWQOS    = axi_attr_q[23:20];
    assign m_axi_gmem_AWREGION = 4'b0000;

    assign m_axi_gmem_WVALID   = wr_w_valid_w;
    assign m_axi_gmem_WDATA    = (run_mode_q == MODE_COPY)
                                 ? (copy_fifo_empty ? '0 : copy_fifo_mem[copy_rd_ptr_q])
                                 : gen_write_pattern(scratch_q, wr_beat_idx_q);
    assign m_axi_gmem_WSTRB    = {BEAT_BYTES{1'b1}};
    assign m_axi_gmem_WLAST    = wr_w_last_w;
    assign m_axi_gmem_WID      = '0;
    assign m_axi_gmem_WUSER    = '0;
    assign m_axi_gmem_BREADY   = wr_b_ready_w;

    // ------------------------------------------------------------------------
    // 组合辅助：Launch 解析与合法性检查
    // ------------------------------------------------------------------------
    wire        wr_ctrl_reg   = wr_exec && (wr_addr == REG_CTRL_STATUS);
    wire        cmd_launch    = wr_ctrl_reg && wr_strb[0] && wr_data[0];
    wire        cmd_soft_rst  = wr_ctrl_reg && wr_strb[0] && wr_data[4];
    wire [1:0]  next_mode     = cfg_mode_q[1:0];
    wire [8:0]  raw_burst     = (cfg_mode_q[15:8] == 8'd0) ? 9'd256 : {1'b0, cfg_mode_q[15:8]};
    wire [3:0]  raw_out       = (cfg_mode_q[19:16] == 4'd0) ? 4'd1 :
                                ((cfg_mode_q[19:16] > 4'd8) ? 4'd8 : cfg_mode_q[19:16]);
    wire [63:0] full_base     = {data_base_hi_q, data_base_lo_q};
    wire [63:0] full_src_addr = full_base + {32'd0, src_offset_q};
    wire [63:0] full_dst_addr = full_base + {32'd0, dst_offset_q};
    wire        src_misalign  = (full_src_addr[BEAT_SHIFT-1:0] != '0);
    wire        dst_misalign  = (full_dst_addr[BEAT_SHIFT-1:0] != '0);
    wire        cfg_invalid   = (next_mode != MODE_NOP) &&
                                ((cfg_beats_q == 32'd0) ||
                                 ((next_mode == MODE_READ || next_mode == MODE_COPY) && src_misalign) ||
                                 ((next_mode == MODE_WRITE || next_mode == MODE_COPY) && dst_misalign));

    // ------------------------------------------------------------------------
    // 主时序逻辑
    // ------------------------------------------------------------------------
    always_ff @(posedge clock) begin
        if (reset) begin
            aw_held_q          <= 1'b0;
            aw_addr_q          <= '0;
            w_held_q           <= 1'b0;
            w_data_q           <= 32'd0;
            w_strb_q           <= 4'd0;
            b_valid_q          <= 1'b0;
            r_valid_q          <= 1'b0;
            r_data_q           <= 32'd0;

            state_q            <= S_IDLE;
            done_q             <= 1'b0;
            error_q            <= 1'b0;
            irq_en_q           <= 1'b0;
            err_code_q         <= 5'd0;

            cycle_cnt_q        <= 32'd0;
            cfg_mode_q         <= 32'h0001_1000; // MODE_NOP, burst=16, out=1
            cfg_beats_q        <= 32'd0;
            data_base_lo_q     <= 32'd0;
            data_base_hi_q     <= 32'd0;
            scratch_q          <= 32'd0;
            src_offset_q       <= 32'd0;
            dst_offset_q       <= 32'd0;
            axi_attr_q         <= 32'h0000_0033; // ARCACHE=3, AWCACHE=3, PROT=0, QOS=0

            checksum_q         <= 64'd0;
            ar_cnt_q           <= 32'd0;
            aw_cnt_q           <= 32'd0;
            rd_first_lat_min_q <= 32'hFFFF_FFFF;
            rd_first_lat_max_q <= 32'd0;
            rd_first_lat_sum_q <= 64'd0;
            wr_b_lat_min_q     <= 32'hFFFF_FFFF;
            wr_b_lat_max_q     <= 32'd0;
            wr_b_lat_sum_q     <= 64'd0;
            rd_stall_cnt_q     <= 32'd0;
            wr_stall_cnt_q     <= 32'd0;

            run_mode_q         <= MODE_NOP;
            run_burst_len_q    <= 9'd16;
            run_max_out_q      <= 4'd1;

            copy_wr_ptr_q      <= '0;
            copy_rd_ptr_q      <= '0;
            copy_cnt_q         <= '0;
            copy_reserved_q    <= '0;

            rd_ar_valid_q      <= 1'b0;
            rd_ar_addr_q       <= '0;
            rd_ar_len_q        <= 8'd0;
            rd_next_addr_q     <= '0;
            rd_rem_beats_q     <= 32'd0;
            rd_inflight_q      <= 4'd0;
            rd_first_beat_q    <= 1'b1;
            ar_ts_wr_ptr_q     <= 3'd0;
            ar_ts_rd_ptr_q     <= 3'd0;

            wr_aw_valid_q      <= 1'b0;
            wr_aw_addr_q       <= '0;
            wr_aw_len_q        <= 8'd0;
            wr_next_addr_q     <= '0;
            wr_rem_beats_q     <= 32'd0;
            wr_b_inflight_q    <= 4'd0;
            aw_len_wr_ptr_q    <= 3'd0;
            aw_len_rd_ptr_q    <= 3'd0;
            aw_len_cnt_q       <= 4'd0;
            wr_w_active_q      <= 1'b0;
            wr_w_rem_q         <= 8'd0;
            wr_beat_idx_q      <= 32'd0;
            wlast_ts_wr_ptr_q  <= 3'd0;
            wlast_ts_rd_ptr_q  <= 3'd0;
        end else begin
            // ----------------------------------------------------------------
            // AXI4-Lite 通道握手机制
            // ----------------------------------------------------------------
            if (b_valid_q && s_axi_control_BREADY) begin
                b_valid_q <= 1'b0;
            end
            if (wr_exec) begin
                aw_held_q <= 1'b0;
                w_held_q  <= 1'b0;
                b_valid_q <= 1'b1;
            end else begin
                if (aw_fire) begin
                    aw_held_q <= 1'b1;
                    aw_addr_q <= s_axi_control_AWADDR;
                end
                if (w_fire) begin
                    w_held_q <= 1'b1;
                    w_data_q <= s_axi_control_WDATA;
                    w_strb_q <= s_axi_control_WSTRB;
                end
            end

            if (r_valid_q && s_axi_control_RREADY) begin
                r_valid_q <= 1'b0;
            end
            if (ar_fire_ctrl) begin
                r_valid_q <= 1'b1;
                r_data_q  <= ctrl_rd_mux;
            end

            // ----------------------------------------------------------------
            // 寄存器写入（MMIO）
            // ----------------------------------------------------------------
            if (wr_exec) begin
                unique case (wr_addr)
                    REG_CTRL_STATUS: begin
                        if (wr_strb[0] && wr_data[1]) done_q  <= 1'b0;
                        if (wr_strb[0] && wr_data[3]) error_q <= 1'b0;
                        if (wr_strb[1])               irq_en_q <= wr_data[8];
                    end
                    REG_CYCLE_CNT:    if (!busy_w) cycle_cnt_q    <= apply_wstrb(cycle_cnt_q,    wr_data, wr_strb);
                    REG_CFG_MODE:     if (!busy_w) cfg_mode_q     <= apply_wstrb(cfg_mode_q,     wr_data, wr_strb);
                    REG_CFG_BEATS:    if (!busy_w) cfg_beats_q    <= apply_wstrb(cfg_beats_q,    wr_data, wr_strb);
                    REG_DATA_BASE_LO: if (!busy_w) data_base_lo_q <= apply_wstrb(data_base_lo_q, wr_data, wr_strb);
                    REG_DATA_BASE_HI: if (!busy_w) data_base_hi_q <= apply_wstrb(data_base_hi_q, wr_data, wr_strb);
                    REG_SCRATCH:                   scratch_q      <= apply_wstrb(scratch_q,      wr_data, wr_strb);
                    REG_SRC_OFFSET:   if (!busy_w) src_offset_q   <= apply_wstrb(src_offset_q,   wr_data, wr_strb);
                    REG_DST_OFFSET:   if (!busy_w) dst_offset_q   <= apply_wstrb(dst_offset_q,   wr_data, wr_strb);
                    REG_AXI_ATTR:     if (!busy_w) axi_attr_q     <= apply_wstrb(axi_attr_q,     wr_data, wr_strb);
                    default: ;
                endcase
            end

            // ----------------------------------------------------------------
            // 运行周期计数与总线反压计数
            // ----------------------------------------------------------------
            if (state_q == S_RUN) begin
                cycle_cnt_q <= cycle_cnt_q + 32'd1;
                if (rd_ar_valid_q && !m_axi_gmem_ARREADY) begin
                    rd_stall_cnt_q <= rd_stall_cnt_q + 32'd1;
                end
                if ((wr_aw_valid_q && !m_axi_gmem_AWREADY) || (wr_w_valid_w && !m_axi_gmem_WREADY)) begin
                    wr_stall_cnt_q <= wr_stall_cnt_q + 32'd1;
                end
            end

            // ----------------------------------------------------------------
            // Copy FIFO 推入与弹出
            // ----------------------------------------------------------------
            begin
                logic copy_push;
                logic copy_pop;
                copy_push = (state_q == S_RUN) && (run_mode_q == MODE_COPY) && rd_r_fire;
                copy_pop  = (run_mode_q == MODE_COPY) && wr_w_fire && !copy_fifo_empty;

                if (copy_push) begin
                    copy_fifo_mem[copy_wr_ptr_q] <= m_axi_gmem_RDATA;
                    copy_wr_ptr_q                <= copy_wr_ptr_q + 1'b1;
                end
                if (copy_pop) begin
                    copy_rd_ptr_q <= copy_rd_ptr_q + 1'b1;
                end
                if (copy_push && !copy_pop) begin
                    copy_cnt_q <= copy_cnt_q + 1'b1;
                end else if (!copy_push && copy_pop) begin
                    copy_cnt_q <= copy_cnt_q - 1'b1;
                end
            end

            // ----------------------------------------------------------------
            // AXI 读通道：AR 发射与 R 接收 + 延迟统计
            // ----------------------------------------------------------------
            begin
                logic [3:0] rd_inflight_next;
                rd_inflight_next = rd_inflight_q;
                if (rd_ar_fire) begin
                    rd_ar_valid_q             <= 1'b0;
                    ar_cnt_q                  <= ar_cnt_q + 32'd1;
                    ar_ts_fifo[ar_ts_wr_ptr_q] <= cycle_cnt_q;
                    ar_ts_wr_ptr_q            <= ar_ts_wr_ptr_q + 3'd1;
                    rd_inflight_next          = rd_inflight_next + 4'd1;
                end
                if (rd_r_last_fire) begin
                    rd_inflight_next          = rd_inflight_next - 4'd1;
                end
                rd_inflight_q <= rd_inflight_next;

                if (rd_r_fire) begin
                    if (state_q == S_RUN) begin
                        checksum_q <= step_checksum(checksum_q, fold_to_64(m_axi_gmem_RDATA));
                        if (rd_first_beat_q) begin
                            logic [31:0] rlat;
                            rlat = cycle_cnt_q - ar_ts_fifo[ar_ts_rd_ptr_q];
                            if (rlat < rd_first_lat_min_q) rd_first_lat_min_q <= rlat;
                            if (rlat > rd_first_lat_max_q) rd_first_lat_max_q <= rlat;
                            rd_first_lat_sum_q <= rd_first_lat_sum_q + {32'd0, rlat};
                        end
                    end
                    if (rd_first_beat_q) begin
                        ar_ts_rd_ptr_q <= ar_ts_rd_ptr_q + 3'd1;
                    end
                    rd_first_beat_q <= m_axi_gmem_RLAST;
                    if (m_axi_gmem_RRESP != 2'b00) begin
                        error_q       <= 1'b1;
                        err_code_q[2] <= 1'b1;
                        if (state_q == S_RUN) state_q <= S_DRAIN;
                    end
                end

                // 在 S_RUN 且 AR 空闲、未达 Outstanding 上限时发起下一笔 AR
                if ((state_q == S_RUN) && rd_mode_active &&
                    (!rd_ar_valid_q || rd_ar_fire) &&
                    (rd_rem_beats_q != 32'd0) &&
                    (rd_inflight_next < run_max_out_q)) begin
                    logic [8:0] sub_len;
                    sub_len = calc_sub_burst(rd_next_addr_q, rd_rem_beats_q, run_burst_len_q);
                    rd_ar_valid_q  <= 1'b1;
                    rd_ar_addr_q   <= rd_next_addr_q;
                    rd_ar_len_q    <= sub_len[7:0] - 8'd1;
                    rd_next_addr_q <= rd_next_addr_q + (C_M_AXI_GMEM_ADDR_WIDTH'(sub_len) << BEAT_SHIFT);
                    rd_rem_beats_q <= rd_rem_beats_q - {23'd0, sub_len};
                end
            end

            // ----------------------------------------------------------------
            // AXI 写通道：AW 发射、W 推送与 B 响应延迟统计
            // ----------------------------------------------------------------
            begin
                logic [3:0]              wr_b_inflight_next;
                logic [3:0]              aw_len_cnt_next;
                logic                    aw_push;
                logic                    aw_pop;
                logic [COPY_FIFO_PTRW:0] copy_res_next;

                wr_b_inflight_next = wr_b_inflight_q;
                aw_len_cnt_next    = aw_len_cnt_q;
                copy_res_next      = copy_reserved_q;
                aw_push            = 1'b0;
                aw_pop             = 1'b0;

                if (wr_aw_fire) begin
                    wr_aw_valid_q                 <= 1'b0;
                    aw_cnt_q                      <= aw_cnt_q + 32'd1;
                    aw_len_fifo[aw_len_wr_ptr_q]  <= wr_aw_len_q;
                    aw_len_wr_ptr_q               <= aw_len_wr_ptr_q + 3'd1;
                    aw_push                        = 1'b1;
                    wr_b_inflight_next             = wr_b_inflight_next + 4'd1;
                end

                // W 通道推进
                if (wr_w_fire) begin
                    wr_beat_idx_q <= wr_beat_idx_q + 32'd1;
                    if ((state_q == S_RUN) && (run_mode_q == MODE_WRITE)) begin
                        checksum_q <= step_checksum(checksum_q, fold_to_64(gen_write_pattern(scratch_q, wr_beat_idx_q)));
                    end
                    if ((run_mode_q == MODE_COPY) && (copy_res_next != '0)) begin
                        copy_res_next = copy_res_next - 1'b1;
                    end
                    if (wr_w_last_w) begin
                        wlast_ts_fifo[wlast_ts_wr_ptr_q] <= cycle_cnt_q;
                        wlast_ts_wr_ptr_q                <= wlast_ts_wr_ptr_q + 3'd1;
                        wr_w_active_q                    <= 1'b0;
                    end else begin
                        wr_w_rem_q <= wr_w_rem_q - 8'd1;
                    end
                end

                // 若 W 空闲（或刚发完 WLAST），从 aw_len_fifo 取下一笔突发
                if ((!wr_w_active_q || wr_w_last_fire) && (aw_len_cnt_q != 4'd0)) begin
                    wr_w_active_q   <= 1'b1;
                    wr_w_rem_q      <= aw_len_fifo[aw_len_rd_ptr_q];
                    aw_len_rd_ptr_q <= aw_len_rd_ptr_q + 3'd1;
                    aw_pop           = 1'b1;
                end

                if (aw_push && !aw_pop) begin
                    aw_len_cnt_next = aw_len_cnt_next + 4'd1;
                end else if (!aw_push && aw_pop) begin
                    aw_len_cnt_next = aw_len_cnt_next - 4'd1;
                end
                aw_len_cnt_q <= aw_len_cnt_next;

                // B 响应接收与写延迟统计
                if (wr_b_fire) begin
                    wr_b_inflight_next = wr_b_inflight_next - 4'd1;
                    if (state_q == S_RUN) begin
                        logic [31:0] blat;
                        blat = cycle_cnt_q - wlast_ts_fifo[wlast_ts_rd_ptr_q];
                        if (blat < wr_b_lat_min_q) wr_b_lat_min_q <= blat;
                        if (blat > wr_b_lat_max_q) wr_b_lat_max_q <= blat;
                        wr_b_lat_sum_q <= wr_b_lat_sum_q + {32'd0, blat};
                    end
                    wlast_ts_rd_ptr_q <= wlast_ts_rd_ptr_q + 3'd1;
                    if (m_axi_gmem_BRESP != 2'b00) begin
                        error_q       <= 1'b1;
                        err_code_q[3] <= 1'b1;
                        if (state_q == S_RUN) state_q <= S_DRAIN;
                    end
                end
                wr_b_inflight_q <= wr_b_inflight_next;

                // 发起下一笔 AW
                if ((state_q == S_RUN) && wr_mode_active &&
                    (!wr_aw_valid_q || wr_aw_fire) &&
                    (wr_rem_beats_q != 32'd0) &&
                    (wr_b_inflight_next < run_max_out_q)) begin
                    logic [8:0] wr_cap;
                    logic [8:0] sub_len;
                    logic       can_issue_aw;
                    wr_cap       = (run_mode_q == MODE_COPY && run_burst_len_q > 9'(COPY_MAX_BURST))
                                   ? 9'(COPY_MAX_BURST) : run_burst_len_q;
                    sub_len      = calc_sub_burst(wr_next_addr_q, wr_rem_beats_q, wr_cap);
                    can_issue_aw = (run_mode_q != MODE_COPY) ||
                                   ({2'd0, copy_avail_for_aw} >= sub_len);
                    if (can_issue_aw) begin
                        wr_aw_valid_q  <= 1'b1;
                        wr_aw_addr_q   <= wr_next_addr_q;
                        wr_aw_len_q    <= sub_len[7:0] - 8'd1;
                        wr_next_addr_q <= wr_next_addr_q + (C_M_AXI_GMEM_ADDR_WIDTH'(sub_len) << BEAT_SHIFT);
                        wr_rem_beats_q <= wr_rem_beats_q - {23'd0, sub_len};
                        if (run_mode_q == MODE_COPY) begin
                            copy_res_next = copy_res_next + (COPY_FIFO_PTRW+1)'(sub_len);
                        end
                    end
                end
                copy_reserved_q <= copy_res_next;
            end

            // ----------------------------------------------------------------
            // 顶层状态转移（LAUNCH / SOFT_RESET / DONE / DRAIN）
            // ----------------------------------------------------------------
            if (cmd_soft_rst) begin
                if (state_q == S_IDLE) begin
                    done_q     <= 1'b0;
                    error_q    <= 1'b0;
                    err_code_q <= 5'd0;
                end else begin
                    state_q <= S_DRAIN;
                end
            end else if (cmd_launch) begin
                if (state_q != S_IDLE) begin
                    error_q       <= 1'b1;
                    err_code_q[4] <= 1'b1;
                end else if (cfg_invalid) begin
                    done_q        <= 1'b0;
                    error_q       <= 1'b1;
                    err_code_q    <= 5'b0_0001;
                end else begin
                    // 清零本轮状态与剖析计数器
                    done_q             <= 1'b0;
                    error_q            <= 1'b0;
                    err_code_q         <= 5'd0;
                    cycle_cnt_q        <= 32'd0;
                    checksum_q         <= 64'd0;
                    ar_cnt_q           <= 32'd0;
                    aw_cnt_q           <= 32'd0;
                    rd_first_lat_min_q <= 32'hFFFF_FFFF;
                    rd_first_lat_max_q <= 32'd0;
                    rd_first_lat_sum_q <= 64'd0;
                    wr_b_lat_min_q     <= 32'hFFFF_FFFF;
                    wr_b_lat_max_q     <= 32'd0;
                    wr_b_lat_sum_q     <= 64'd0;
                    rd_stall_cnt_q     <= 32'd0;
                    wr_stall_cnt_q     <= 32'd0;

                    run_mode_q         <= next_mode;
                    run_burst_len_q    <= raw_burst;
                    run_max_out_q      <= raw_out;

                    copy_wr_ptr_q      <= '0;
                    copy_rd_ptr_q      <= '0;
                    copy_cnt_q         <= '0;
                    copy_reserved_q    <= '0;

                    rd_next_addr_q     <= full_src_addr[C_M_AXI_GMEM_ADDR_WIDTH-1:0];
                    rd_rem_beats_q     <= (next_mode == MODE_READ || next_mode == MODE_COPY) ? cfg_beats_q : 32'd0;
                    rd_first_beat_q    <= 1'b1;
                    ar_ts_wr_ptr_q     <= 3'd0;
                    ar_ts_rd_ptr_q     <= 3'd0;

                    wr_next_addr_q     <= full_dst_addr[C_M_AXI_GMEM_ADDR_WIDTH-1:0];
                    wr_rem_beats_q     <= (next_mode == MODE_WRITE || next_mode == MODE_COPY) ? cfg_beats_q : 32'd0;
                    aw_len_wr_ptr_q    <= 3'd0;
                    aw_len_rd_ptr_q    <= 3'd0;
                    aw_len_cnt_q       <= 4'd0;
                    wr_w_active_q      <= 1'b0;
                    wr_beat_idx_q      <= 32'd0;
                    wlast_ts_wr_ptr_q  <= 3'd0;
                    wlast_ts_rd_ptr_q  <= 3'd0;

                    if (next_mode == MODE_NOP) begin
                        done_q  <= 1'b1;
                        state_q <= S_IDLE;
                    end else begin
                        state_q <= S_RUN;
                    end
                end
            end else begin
                unique case (state_q)
                    S_RUN: begin
                        if (rd_all_done && wr_all_done) begin
                            done_q  <= 1'b1;
                            state_q <= S_IDLE;
                        end
                    end
                    S_DRAIN: begin
                        if (drain_done) begin
                            copy_wr_ptr_q   <= '0;
                            copy_rd_ptr_q   <= '0;
                            copy_cnt_q      <= '0;
                            copy_reserved_q <= '0;
                            state_q         <= S_IDLE;
                        end
                    end
                    default: ;
                endcase
            end
        end
    end
endmodule

`default_nettype wire
