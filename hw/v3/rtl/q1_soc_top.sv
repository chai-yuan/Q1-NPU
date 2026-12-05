`default_nettype none

/*
============================================================================
q1_soc_top (Q1-NPU v3 面向 SoC 接入与板级验证的 AXI 顶层封装)
----------------------------------------------------------------------------
模块职责与设计边界：
- 将协议无关计算核心 q1_core_top 封装为符合 Xilinx Vivado IPI 规范的标准
  AXI IP，对外保持 ap_clk / ap_rst_n / irq、s_axi_control_* (32-bit AXI4-Lite
  从口) 与 m_axi_gmem_* (64-bit AXI4 主口) 端口签名与既有验证基建兼容。
- 内部集成三个顶层子模块：
  - q1_soc_ctrl：实现控制状态寄存器、IDLE->RUN->DRAIN->IDLE 异常/软复位排空状态机、
    错误位图与性能剖析计数器
  - q1_core_top：封装取指前端、三条指令 FIFO、环形信号量、三大执行引擎与片上 1RW SRAM
  - q1_soc_dma：实现 Fetch / Load 两路读通道固定优先级仲裁、Store 独占写通道
    （写通道整子突发预缓存以支持安全中止排空）、全局基址重定位、4KiB 边界切分
    与最大突发长度切分

内部模块拓扑：
                 s_axi_control_* (AXI4-Lite Slave, 32b)
                                   |
                                   v
                 +------------------------------------+
   irq <---------|            q1_soc_ctrl             |
                 |  (控制状态 / 错误码 / 性能计数器)   |
                 +--------+------------------+--------+
                          | launch / status  | data_base / err / busy
                          v                  |
                 +-------------------+       |
                 |    q1_core_top    |       |
                 | (Q1-NPU v3 计算核) |       |
                 +--+------+------+--+       |
                    |      |      |          |
          fetch_rd  | load | store_wr        |
                    v      v      v          v
                 +------------------------------------+
                 |             q1_soc_dma             |
                 | (2读1写仲裁 + 4KiB/256拍突发切分)   |
                 +-----------------+------------------+
                                   |
                                   v
                   m_axi_gmem_* (AXI4 Master, 64b)
============================================================================
*/
module q1_soc_top #(
    // Xilinx Vivado IPI 标准 AXI 接口参数
    parameter int unsigned C_S_AXI_CONTROL_ADDR_WIDTH = 16,
    parameter int unsigned C_S_AXI_CONTROL_DATA_WIDTH = 32,

    parameter int unsigned C_M_AXI_GMEM_ID_WIDTH      = 8,
    parameter int unsigned C_M_AXI_GMEM_ADDR_WIDTH    = 32,
    parameter int unsigned C_M_AXI_GMEM_DATA_WIDTH    = 64,
    parameter int unsigned C_M_AXI_GMEM_AWUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_GMEM_ARUSER_WIDTH  = 1,
    parameter int unsigned C_M_AXI_GMEM_WUSER_WIDTH   = 1,
    parameter int unsigned C_M_AXI_GMEM_RUSER_WIDTH   = 1,
    parameter int unsigned C_M_AXI_GMEM_BUSER_WIDTH   = 1,

    // Shell 访存属性参数
    parameter int unsigned AXI_RD_MAX_BURST_LEN       = 256,
    parameter int unsigned AXI_WR_MAX_BURST_LEN       = 32,
    parameter int unsigned MAX_RD_OUTSTANDING         = 4,

    // Q1-NPU v3 核心透传参数
    parameter int unsigned CORE_ADDR_WIDTH            = 32,
    parameter int unsigned DMA_DATA_WIDTH             = 64,
    parameter int unsigned DMA_LEN_WIDTH              = 16,
    parameter int unsigned INSN_FIFO_DEPTH            = 32,
    parameter int unsigned SRAM_READ_LATENCY          = 1
) (
    // 全局时钟、同步低有效复位与中断
    input  wire                                       ap_clk,
    input  wire                                       ap_rst_n,
    output wire                                       irq,

    // 全局内存 AXI4 Full Master 接口 (m_axi_gmem_*)
    // Write Address Channel (AW)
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

    // Write Data Channel (W)
    output wire                                       m_axi_gmem_WVALID,
    input  wire                                       m_axi_gmem_WREADY,
    output wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]         m_axi_gmem_WDATA,
    output wire [(C_M_AXI_GMEM_DATA_WIDTH/8)-1:0]     m_axi_gmem_WSTRB,
    output wire                                       m_axi_gmem_WLAST,
    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_WID,
    output wire [C_M_AXI_GMEM_WUSER_WIDTH-1:0]        m_axi_gmem_WUSER,

    // Write Response Channel (B)
    input  wire                                       m_axi_gmem_BVALID,
    output wire                                       m_axi_gmem_BREADY,
    input  wire [1:0]                                 m_axi_gmem_BRESP,
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_BID,
    input  wire [C_M_AXI_GMEM_BUSER_WIDTH-1:0]        m_axi_gmem_BUSER,

    // Read Address Channel (AR)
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

    // Read Data Channel (R)
    input  wire                                       m_axi_gmem_RVALID,
    output wire                                       m_axi_gmem_RREADY,
    input  wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]         m_axi_gmem_RDATA,
    input  wire [1:0]                                 m_axi_gmem_RRESP,
    input  wire                                       m_axi_gmem_RLAST,
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]           m_axi_gmem_RID,
    input  wire [C_M_AXI_GMEM_RUSER_WIDTH-1:0]        m_axi_gmem_RUSER,

    // 宿主机控制 AXI4-Lite Slave 接口 (s_axi_control_*)
    // Write Address Channel (AW)
    input  wire                                       s_axi_control_AWVALID,
    output wire                                       s_axi_control_AWREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]      s_axi_control_AWADDR,

    // Write Data Channel (W)
    input  wire                                       s_axi_control_WVALID,
    output wire                                       s_axi_control_WREADY,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]      s_axi_control_WDATA,
    input  wire [(C_S_AXI_CONTROL_DATA_WIDTH/8)-1:0]  s_axi_control_WSTRB,

    // Write Response Channel (B)
    output wire                                       s_axi_control_BVALID,
    input  wire                                       s_axi_control_BREADY,
    output wire [1:0]                                 s_axi_control_BRESP,

    // Read Address Channel (AR)
    input  wire                                       s_axi_control_ARVALID,
    output wire                                       s_axi_control_ARREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]      s_axi_control_ARADDR,

    // Read Data Channel (R)
    output wire                                       s_axi_control_RVALID,
    input  wire                                       s_axi_control_RREADY,
    output wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]      s_axi_control_RDATA,
    output wire [1:0]                                 s_axi_control_RRESP
);
    wire clock      = ap_clk;
    wire ext_reset  = ~ap_rst_n;
    wire abort;
    wire soft_reset;
    wire core_reset = ext_reset || soft_reset;

    // q1_soc_ctrl <-> q1_core_top / q1_soc_dma 内部连线
    wire                             launch_valid;
    wire                             launch_ready;
    wire [CORE_ADDR_WIDTH-1:0]       cfg_insn_addr;
    wire [31:0]                      cfg_insn_count;

    wire                             core_busy;
    wire                             core_done;
    wire                             core_decode_err;
    wire                             core_sem_overflow_err;
    wire [1:0]                       insn_retire_inc;
    wire                             perf_comp_active;
    wire                             perf_load_busy;
    wire                             perf_comp_stall;

    wire [63:0]                      data_base_addr;
    wire                             dma_busy;
    wire                             axi_rd_err;
    wire                             axi_wr_err;

    // Fetch 读通道
    wire                             fetch_rd_cmd_valid;
    wire                             fetch_rd_cmd_ready;
    wire [CORE_ADDR_WIDTH-1:0]       fetch_rd_cmd_addr;
    wire [DMA_LEN_WIDTH-1:0]         fetch_rd_cmd_len;
    wire                             fetch_rd_data_valid;
    wire                             fetch_rd_data_ready;
    wire [DMA_DATA_WIDTH-1:0]        fetch_rd_data;
    wire                             fetch_rd_data_last;
    wire                             fetch_rd_err;

    // Load 读通道
    wire                             load_rd_cmd_valid;
    wire                             load_rd_cmd_ready;
    wire [CORE_ADDR_WIDTH-1:0]       load_rd_cmd_addr;
    wire [DMA_LEN_WIDTH-1:0]         load_rd_cmd_len;
    wire                             load_rd_data_valid;
    wire                             load_rd_data_ready;
    wire [DMA_DATA_WIDTH-1:0]        load_rd_data;
    wire                             load_rd_data_last;
    wire                             load_rd_err;

    // Store 写通道
    wire                             store_wr_cmd_valid;
    wire                             store_wr_cmd_ready;
    wire [CORE_ADDR_WIDTH-1:0]       store_wr_cmd_addr;
    wire [DMA_LEN_WIDTH-1:0]         store_wr_cmd_len;
    wire                             store_wr_data_valid;
    wire                             store_wr_data_ready;
    wire [DMA_DATA_WIDTH-1:0]        store_wr_data;
    wire [(DMA_DATA_WIDTH/8)-1:0]    store_wr_data_strb;
    wire                             store_wr_data_last;
    wire                             store_wr_done;
    wire                             store_wr_err;

    // 统一仿真观测状态线（兼容共享仿真顶层）
    wire                             soc_busy  = core_busy || dma_busy || abort;
    wire                             soc_done  = core_done;
    wire                             soc_error = core_decode_err || core_sem_overflow_err ||
                                                 axi_rd_err || axi_wr_err;
    wire                             _unused_soc_obs = &{1'b0, soc_busy, soc_done, soc_error};

    q1_soc_ctrl #(
        .C_S_AXI_ADDR_WIDTH (C_S_AXI_CONTROL_ADDR_WIDTH),
        .C_S_AXI_DATA_WIDTH (C_S_AXI_CONTROL_DATA_WIDTH),
        .CORE_ADDR_WIDTH    (CORE_ADDR_WIDTH)
    ) u_soc_ctrl (
        .clock                 (clock),
        .ext_reset             (ext_reset),
        .abort                 (abort),
        .soft_reset            (soft_reset),
        .irq                   (irq),
        .s_axi_control_AWVALID (s_axi_control_AWVALID),
        .s_axi_control_AWREADY (s_axi_control_AWREADY),
        .s_axi_control_AWADDR  (s_axi_control_AWADDR),
        .s_axi_control_WVALID  (s_axi_control_WVALID),
        .s_axi_control_WREADY  (s_axi_control_WREADY),
        .s_axi_control_WDATA   (s_axi_control_WDATA),
        .s_axi_control_WSTRB   (s_axi_control_WSTRB),
        .s_axi_control_BVALID  (s_axi_control_BVALID),
        .s_axi_control_BREADY  (s_axi_control_BREADY),
        .s_axi_control_BRESP   (s_axi_control_BRESP),
        .s_axi_control_ARVALID (s_axi_control_ARVALID),
        .s_axi_control_ARREADY (s_axi_control_ARREADY),
        .s_axi_control_ARADDR  (s_axi_control_ARADDR),
        .s_axi_control_RVALID  (s_axi_control_RVALID),
        .s_axi_control_RREADY  (s_axi_control_RREADY),
        .s_axi_control_RDATA   (s_axi_control_RDATA),
        .s_axi_control_RRESP   (s_axi_control_RRESP),
        .launch_valid          (launch_valid),
        .launch_ready          (launch_ready),
        .cfg_insn_addr         (cfg_insn_addr),
        .cfg_insn_count        (cfg_insn_count),
        .core_busy             (core_busy),
        .core_done             (core_done),
        .core_decode_err       (core_decode_err),
        .core_sem_overflow_err (core_sem_overflow_err),
        .insn_retire_inc       (insn_retire_inc),
        .perf_comp_active      (perf_comp_active),
        .perf_load_busy        (perf_load_busy),
        .perf_comp_stall       (perf_comp_stall),
        .data_base_addr        (data_base_addr),
        .dma_busy              (dma_busy),
        .axi_rd_err            (axi_rd_err),
        .axi_wr_err            (axi_wr_err)
    );

    q1_core_top #(
        .ADDR_WIDTH        (CORE_ADDR_WIDTH),
        .DMA_DATA_WIDTH    (DMA_DATA_WIDTH),
        .DMA_LEN_WIDTH     (DMA_LEN_WIDTH),
        .INSN_FIFO_DEPTH   (INSN_FIFO_DEPTH),
        .SRAM_READ_LATENCY (SRAM_READ_LATENCY)
    ) u_core (
        .clock                 (clock),
        .reset                 (core_reset),
        .abort                 (abort),
        .launch_valid          (launch_valid),
        .launch_ready          (launch_ready),
        .cfg_insn_addr         (cfg_insn_addr),
        .cfg_insn_count        (cfg_insn_count),
        .core_busy             (core_busy),
        .core_done             (core_done),
        .core_decode_err       (core_decode_err),
        .core_sem_overflow_err (core_sem_overflow_err),
        .insn_retire_inc       (insn_retire_inc),
        .perf_comp_active      (perf_comp_active),
        .perf_load_busy        (perf_load_busy),
        .perf_comp_stall       (perf_comp_stall),
        .fetch_rd_cmd_valid    (fetch_rd_cmd_valid),
        .fetch_rd_cmd_ready    (fetch_rd_cmd_ready),
        .fetch_rd_cmd_addr     (fetch_rd_cmd_addr),
        .fetch_rd_cmd_len      (fetch_rd_cmd_len),
        .fetch_rd_data_valid   (fetch_rd_data_valid),
        .fetch_rd_data_ready   (fetch_rd_data_ready),
        .fetch_rd_data         (fetch_rd_data),
        .fetch_rd_data_last    (fetch_rd_data_last),
        .fetch_rd_err          (fetch_rd_err),
        .load_rd_cmd_valid     (load_rd_cmd_valid),
        .load_rd_cmd_ready     (load_rd_cmd_ready),
        .load_rd_cmd_addr      (load_rd_cmd_addr),
        .load_rd_cmd_len       (load_rd_cmd_len),
        .load_rd_data_valid    (load_rd_data_valid),
        .load_rd_data_ready    (load_rd_data_ready),
        .load_rd_data          (load_rd_data),
        .load_rd_data_last     (load_rd_data_last),
        .load_rd_err           (load_rd_err),
        .store_wr_cmd_valid    (store_wr_cmd_valid),
        .store_wr_cmd_ready    (store_wr_cmd_ready),
        .store_wr_cmd_addr     (store_wr_cmd_addr),
        .store_wr_cmd_len      (store_wr_cmd_len),
        .store_wr_data_valid   (store_wr_data_valid),
        .store_wr_data_ready   (store_wr_data_ready),
        .store_wr_data         (store_wr_data),
        .store_wr_data_strb    (store_wr_data_strb),
        .store_wr_data_last    (store_wr_data_last),
        .store_wr_done         (store_wr_done),
        .store_wr_err          (store_wr_err)
    );

    q1_soc_dma #(
        .CORE_ADDR_WIDTH      (CORE_ADDR_WIDTH),
        .DMA_DATA_WIDTH       (DMA_DATA_WIDTH),
        .DMA_LEN_WIDTH        (DMA_LEN_WIDTH),
        .C_M_AXI_ID_WIDTH     (C_M_AXI_GMEM_ID_WIDTH),
        .C_M_AXI_ADDR_WIDTH   (C_M_AXI_GMEM_ADDR_WIDTH),
        .C_M_AXI_DATA_WIDTH   (C_M_AXI_GMEM_DATA_WIDTH),
        .C_M_AXI_AWUSER_WIDTH (C_M_AXI_GMEM_AWUSER_WIDTH),
        .C_M_AXI_ARUSER_WIDTH (C_M_AXI_GMEM_ARUSER_WIDTH),
        .C_M_AXI_WUSER_WIDTH  (C_M_AXI_GMEM_WUSER_WIDTH),
        .C_M_AXI_RUSER_WIDTH  (C_M_AXI_GMEM_RUSER_WIDTH),
        .C_M_AXI_BUSER_WIDTH  (C_M_AXI_GMEM_BUSER_WIDTH),
        .AXI_RD_MAX_BURST_LEN (AXI_RD_MAX_BURST_LEN),
        .AXI_WR_MAX_BURST_LEN (AXI_WR_MAX_BURST_LEN),
        .MAX_RD_OUTSTANDING   (MAX_RD_OUTSTANDING)
    ) u_soc_dma (
        .clock               (clock),
        .reset               (ext_reset),
        .abort               (abort),
        .data_base_addr      (data_base_addr),
        .dma_busy            (dma_busy),
        .axi_rd_err          (axi_rd_err),
        .axi_wr_err          (axi_wr_err),
        .fetch_rd_cmd_valid  (fetch_rd_cmd_valid),
        .fetch_rd_cmd_ready  (fetch_rd_cmd_ready),
        .fetch_rd_cmd_addr   (fetch_rd_cmd_addr),
        .fetch_rd_cmd_len    (fetch_rd_cmd_len),
        .fetch_rd_data_valid (fetch_rd_data_valid),
        .fetch_rd_data_ready (fetch_rd_data_ready),
        .fetch_rd_data       (fetch_rd_data),
        .fetch_rd_data_last  (fetch_rd_data_last),
        .fetch_rd_err        (fetch_rd_err),
        .load_rd_cmd_valid   (load_rd_cmd_valid),
        .load_rd_cmd_ready   (load_rd_cmd_ready),
        .load_rd_cmd_addr    (load_rd_cmd_addr),
        .load_rd_cmd_len     (load_rd_cmd_len),
        .load_rd_data_valid  (load_rd_data_valid),
        .load_rd_data_ready  (load_rd_data_ready),
        .load_rd_data        (load_rd_data),
        .load_rd_data_last   (load_rd_data_last),
        .load_rd_err         (load_rd_err),
        .store_wr_cmd_valid  (store_wr_cmd_valid),
        .store_wr_cmd_ready  (store_wr_cmd_ready),
        .store_wr_cmd_addr   (store_wr_cmd_addr),
        .store_wr_cmd_len    (store_wr_cmd_len),
        .store_wr_data_valid (store_wr_data_valid),
        .store_wr_data_ready (store_wr_data_ready),
        .store_wr_data       (store_wr_data),
        .store_wr_data_strb  (store_wr_data_strb),
        .store_wr_data_last  (store_wr_data_last),
        .store_wr_done       (store_wr_done),
        .store_wr_err        (store_wr_err),
        .m_axi_gmem_AWVALID  (m_axi_gmem_AWVALID),
        .m_axi_gmem_AWREADY  (m_axi_gmem_AWREADY),
        .m_axi_gmem_AWADDR   (m_axi_gmem_AWADDR),
        .m_axi_gmem_AWID     (m_axi_gmem_AWID),
        .m_axi_gmem_AWUSER   (m_axi_gmem_AWUSER),
        .m_axi_gmem_AWLEN    (m_axi_gmem_AWLEN),
        .m_axi_gmem_AWSIZE   (m_axi_gmem_AWSIZE),
        .m_axi_gmem_AWBURST  (m_axi_gmem_AWBURST),
        .m_axi_gmem_AWLOCK   (m_axi_gmem_AWLOCK),
        .m_axi_gmem_AWCACHE  (m_axi_gmem_AWCACHE),
        .m_axi_gmem_AWPROT   (m_axi_gmem_AWPROT),
        .m_axi_gmem_AWQOS    (m_axi_gmem_AWQOS),
        .m_axi_gmem_AWREGION (m_axi_gmem_AWREGION),
        .m_axi_gmem_WVALID   (m_axi_gmem_WVALID),
        .m_axi_gmem_WREADY   (m_axi_gmem_WREADY),
        .m_axi_gmem_WDATA    (m_axi_gmem_WDATA),
        .m_axi_gmem_WSTRB    (m_axi_gmem_WSTRB),
        .m_axi_gmem_WLAST    (m_axi_gmem_WLAST),
        .m_axi_gmem_WID      (m_axi_gmem_WID),
        .m_axi_gmem_WUSER    (m_axi_gmem_WUSER),
        .m_axi_gmem_BVALID   (m_axi_gmem_BVALID),
        .m_axi_gmem_BREADY   (m_axi_gmem_BREADY),
        .m_axi_gmem_BRESP    (m_axi_gmem_BRESP),
        .m_axi_gmem_BID      (m_axi_gmem_BID),
        .m_axi_gmem_BUSER    (m_axi_gmem_BUSER),
        .m_axi_gmem_ARVALID  (m_axi_gmem_ARVALID),
        .m_axi_gmem_ARREADY  (m_axi_gmem_ARREADY),
        .m_axi_gmem_ARADDR   (m_axi_gmem_ARADDR),
        .m_axi_gmem_ARID     (m_axi_gmem_ARID),
        .m_axi_gmem_ARUSER   (m_axi_gmem_ARUSER),
        .m_axi_gmem_ARLEN    (m_axi_gmem_ARLEN),
        .m_axi_gmem_ARSIZE   (m_axi_gmem_ARSIZE),
        .m_axi_gmem_ARBURST  (m_axi_gmem_ARBURST),
        .m_axi_gmem_ARLOCK   (m_axi_gmem_ARLOCK),
        .m_axi_gmem_ARCACHE  (m_axi_gmem_ARCACHE),
        .m_axi_gmem_ARPROT   (m_axi_gmem_ARPROT),
        .m_axi_gmem_ARQOS    (m_axi_gmem_ARQOS),
        .m_axi_gmem_ARREGION (m_axi_gmem_ARREGION),
        .m_axi_gmem_RVALID   (m_axi_gmem_RVALID),
        .m_axi_gmem_RREADY   (m_axi_gmem_RREADY),
        .m_axi_gmem_RDATA    (m_axi_gmem_RDATA),
        .m_axi_gmem_RRESP    (m_axi_gmem_RRESP),
        .m_axi_gmem_RLAST    (m_axi_gmem_RLAST),
        .m_axi_gmem_RID      (m_axi_gmem_RID),
        .m_axi_gmem_RUSER    (m_axi_gmem_RUSER)
    );

endmodule

`default_nettype wire
