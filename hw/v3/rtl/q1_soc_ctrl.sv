`default_nettype none

/*
============================================================================
q1_soc_ctrl (Q1-NPU v3 AXI4-Lite 控制寄存器与硬件性能计数器模块)
----------------------------------------------------------------------------
模块职责：
- 提供宿主机侧 32-bit AXI4-Lite 从口寄存器映射，负责接收指令流起始偏移、
  指令条数与全局内存重定位基址配置，并通过 LAUNCH 启动核心执行。
- 采用 IDLE -> RUN -> DRAIN -> IDLE 控制状态机处理致命错误与软复位：
  - 遇到致命错误 (DECODE_ERR / SEM_OVERFLOW_ERR / AXI_RD_ERR / AXI_WR_ERR) 或收到
    SOFT_RESET 时进入 DRAIN 并拉高 abort，保持 BUSY=1，禁止继续退休指令、发布信号量
    或报 DONE
  - 待 q1_soc_dma 排空全部在途 AXI 读写突发并拉低 dma_busy 后，发出 soft_reset 脉冲
    清空核心队列、流水线与信号量，再撤 BUSY 回到 IDLE；致命错误保留 ERROR/ERR_CODE
    供软件读取，软复位则清状态
  - BUSY 期间重复写 LAUNCH 仅单独拒绝并置位 BUSY_LAUNCH_ERR，不触发 DRAIN，正在运行
    的提交仍可正常完成并报 DONE
- 统计 BUSY 活跃周期、退休指令总数以及计算阵列有效发射、Load 访存活跃、
  Compute 信号量停顿等结构化性能计数器。

寄存器映射摘要（32-bit 字寻址，按 addr[5:2] 译码）：
- 0x00 CTRL_STATUS     (RW) ：[0] LAUNCH, [1] DONE (RW1C), [2] BUSY (RO),
                              [3] ERROR (RW1C), [4] SOFT_RESET (WO), [8] IRQ_EN
- 0x04 CYCLE_CNT       (RW) ：BUSY 期间总活跃周期数（写 0 清零）
- 0x08 INSN_ADDR       (RW) ：128-bit 指令流相对 DATA_BASE 的起始字节偏移（16B 对齐）
- 0x0C INSN_COUNT      (RW) ：本次提交的 128-bit 指令总条数（> 0）
- 0x10 DATA_BASE_LO    (RW) ：全局物理内存重定位基址低 32 位
- 0x14 DATA_BASE_HI    (RW) ：全局物理内存重定位基址高 32 位
- 0x18 INSN_RET_CNT    (RW) ：累计退休指令总数
- 0x1C ERR_CODE        (RO) ：错误码位图 [0] DECODE_ERR, [1] SEM_OVERFLOW_ERR,
                              [2] AXI_RD_ERR, [3] AXI_WR_ERR, [4] BUSY_LAUNCH_ERR
- 0x20 CORE_ID         (RO) ：固定魔数 32'h5131_5633 (ASCII "Q1V3")
- 0x24 PERF_COMP_ACTIVE(RW) ：Compute 阵列有效点积发射周期数
- 0x28 PERF_LOAD_BUSY  (RW) ：Load 引擎活跃等待/传输外部内存周期数
- 0x2C PERF_COMP_STALL (RW) ：Compute 队列非空但因等待信号量停顿周期数
============================================================================
*/
module q1_soc_ctrl #(
    parameter int unsigned C_S_AXI_ADDR_WIDTH = 16,
    parameter int unsigned C_S_AXI_DATA_WIDTH = 32,
    parameter int unsigned CORE_ADDR_WIDTH    = 32
) (
    input  wire                                  clock,
    input  wire                                  ext_reset,
    output wire                                  abort,
    output wire                                  soft_reset,
    output wire                                  irq,

    // AXI4-Lite Slave 接口 (s_axi_control_*)
    input  wire                                  s_axi_control_AWVALID,
    output wire                                  s_axi_control_AWREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]         s_axi_control_AWADDR,

    input  wire                                  s_axi_control_WVALID,
    output wire                                  s_axi_control_WREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0]         s_axi_control_WDATA,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1:0]     s_axi_control_WSTRB,

    output wire                                  s_axi_control_BVALID,
    input  wire                                  s_axi_control_BREADY,
    output wire [1:0]                            s_axi_control_BRESP,

    input  wire                                  s_axi_control_ARVALID,
    output wire                                  s_axi_control_ARREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]         s_axi_control_ARADDR,

    output wire                                  s_axi_control_RVALID,
    input  wire                                  s_axi_control_RREADY,
    output wire [C_S_AXI_DATA_WIDTH-1:0]         s_axi_control_RDATA,
    output wire [1:0]                            s_axi_control_RRESP,

    // 去往 q1_core_top 的提交控制、状态与性能计数接口
    output wire                                  launch_valid,
    input  wire                                  launch_ready,
    output wire [CORE_ADDR_WIDTH-1:0]            cfg_insn_addr,
    output wire [31:0]                           cfg_insn_count,

    input  wire                                  core_busy,
    input  wire                                  core_done,
    input  wire                                  core_decode_err,
    input  wire                                  core_sem_overflow_err,
    input  wire [1:0]                            insn_retire_inc,
    input  wire                                  perf_comp_active,
    input  wire                                  perf_load_busy,
    input  wire                                  perf_comp_stall,

    // 去往 q1_soc_dma 的基址配置与状态观测接口
    output wire [63:0]                           data_base_addr,
    input  wire                                  dma_busy,
    input  wire                                  axi_rd_err,
    input  wire                                  axi_wr_err
);
    import q1_pkg::*;

    typedef enum logic [1:0] {
        CTRL_IDLE  = 2'd0,
        CTRL_RUN   = 2'd1,
        CTRL_DRAIN = 2'd2
    } ctrl_state_e;

    ctrl_state_e ctrl_state;
    logic        drain_is_soft_reset;
    logic        launch_valid_q;
    logic        soft_reset_q;

    logic        done_q;
    logic        error_q;
    logic        irq_en_q;
    logic [4:0]  err_code_q;

    logic [31:0] cycle_cnt_q;
    logic [31:0] insn_addr_q;
    logic [31:0] insn_count_q;
    logic [31:0] data_base_lo_q;
    logic [31:0] data_base_hi_q;
    logic [31:0] insn_ret_cnt_q;
    logic [31:0] perf_comp_active_q;
    logic [31:0] perf_load_busy_q;
    logic [31:0] perf_comp_stall_q;

    // AXI4-Lite 写通道寄存
    logic                          aw_seen_q;
    logic [C_S_AXI_ADDR_WIDTH-1:0] aw_addr_q;
    logic                          w_seen_q;
    logic [31:0]                   w_data_q;
    logic [3:0]                    w_strb_q;
    logic                          b_valid_q;

    // AXI4-Lite 读通道寄存
    logic                          r_valid_q;
    logic [31:0]                   r_data_q;

    wire aw_ready = !ext_reset && !aw_seen_q && !b_valid_q;
    wire w_ready  = !ext_reset && !w_seen_q  && !b_valid_q;
    wire aw_fire  = s_axi_control_AWVALID && aw_ready;
    wire w_fire   = s_axi_control_WVALID  && w_ready;

    wire wr_commit = (aw_seen_q || aw_fire) && (w_seen_q || w_fire) && !b_valid_q;
    wire [C_S_AXI_ADDR_WIDTH-1:0] wr_addr = aw_seen_q ? aw_addr_q : s_axi_control_AWADDR;
    wire [31:0]                   wr_data = w_seen_q  ? w_data_q  : s_axi_control_WDATA;
    wire [3:0]                    wr_strb = w_seen_q  ? w_strb_q  : s_axi_control_WSTRB;

    wire ar_ready = !ext_reset && !r_valid_q;
    wire ar_fire  = s_axi_control_ARVALID && ar_ready;

    assign s_axi_control_AWREADY = aw_ready;
    assign s_axi_control_WREADY  = w_ready;
    assign s_axi_control_BVALID  = b_valid_q;
    assign s_axi_control_BRESP   = 2'b00;
    assign s_axi_control_ARREADY = ar_ready;
    assign s_axi_control_RVALID  = r_valid_q;
    assign s_axi_control_RDATA   = r_data_q;
    assign s_axi_control_RRESP   = 2'b00;

    wire status_busy = (ctrl_state != CTRL_IDLE) || core_busy || dma_busy;
    wire fatal_err   = core_decode_err || core_sem_overflow_err || axi_rd_err || axi_wr_err;

    assign abort          = (ctrl_state == CTRL_DRAIN);
    assign soft_reset     = soft_reset_q;
    assign irq            = done_q && irq_en_q;
    assign launch_valid   = launch_valid_q && (ctrl_state == CTRL_RUN);
    assign cfg_insn_addr  = insn_addr_q[CORE_ADDR_WIDTH-1:0];
    assign cfg_insn_count = insn_count_q;
    assign data_base_addr = {data_base_hi_q, data_base_lo_q};

    function automatic logic [31:0] apply_wstrb(
        input logic [31:0] old_val,
        input logic [31:0] new_val,
        input logic [3:0]  strb
    );
        logic [31:0] res;
        for (int i = 0; i < 4; i++) begin
            res[i*8 +: 8] = strb[i] ? new_val[i*8 +: 8] : old_val[i*8 +: 8];
        end
        return res;
    endfunction

    wire [31:0] ctrl_status_rd = {
        23'd0,
        irq_en_q,
        4'd0,
        error_q,
        status_busy,
        done_q,
        (ctrl_state == CTRL_RUN)
    };

    wire wr_ctrl_reg     = wr_commit && (wr_addr[5:2] == 4'h0);
    wire sw_launch_req   = wr_ctrl_reg && wr_strb[0] && wr_data[0];
    wire sw_done_clr     = wr_ctrl_reg && wr_strb[0] && wr_data[1];
    wire sw_err_clr      = wr_ctrl_reg && wr_strb[0] && wr_data[3];
    wire sw_soft_rst_req = wr_ctrl_reg && wr_strb[0] && wr_data[4];

    always_ff @(posedge clock) begin
        if (ext_reset) begin
            ctrl_state          <= CTRL_IDLE;
            drain_is_soft_reset <= 1'b0;
            launch_valid_q      <= 1'b0;
            soft_reset_q        <= 1'b0;
            done_q              <= 1'b0;
            error_q             <= 1'b0;
            irq_en_q            <= 1'b0;
            err_code_q          <= 5'd0;

            cycle_cnt_q         <= 32'd0;
            insn_addr_q         <= 32'd0;
            insn_count_q        <= 32'd0;
            data_base_lo_q      <= 32'd0;
            data_base_hi_q      <= 32'd0;
            insn_ret_cnt_q      <= 32'd0;
            perf_comp_active_q  <= 32'd0;
            perf_load_busy_q    <= 32'd0;
            perf_comp_stall_q   <= 32'd0;

            aw_seen_q           <= 1'b0;
            aw_addr_q           <= '0;
            w_seen_q            <= 1'b0;
            w_data_q            <= 32'd0;
            w_strb_q            <= 4'd0;
            b_valid_q           <= 1'b0;
            r_valid_q           <= 1'b0;
            r_data_q            <= 32'd0;
        end else begin
            soft_reset_q <= 1'b0;

            // AXI4-Lite 写通道握手
            if (b_valid_q && s_axi_control_BREADY) begin
                b_valid_q <= 1'b0;
            end
            if (wr_commit) begin
                aw_seen_q <= 1'b0;
                w_seen_q  <= 1'b0;
                b_valid_q <= 1'b1;
            end else begin
                if (aw_fire) begin
                    aw_seen_q <= 1'b1;
                    aw_addr_q <= s_axi_control_AWADDR;
                end
                if (w_fire) begin
                    w_seen_q <= 1'b1;
                    w_data_q <= s_axi_control_WDATA;
                    w_strb_q <= s_axi_control_WSTRB;
                end
            end

            // AXI4-Lite 读通道握手
            if (r_valid_q && s_axi_control_RREADY) begin
                r_valid_q <= 1'b0;
            end
            if (ar_fire) begin
                r_valid_q <= 1'b1;
                case (s_axi_control_ARADDR[5:2])
                    4'h0:    r_data_q <= ctrl_status_rd;
                    4'h1:    r_data_q <= cycle_cnt_q;
                    4'h2:    r_data_q <= insn_addr_q;
                    4'h3:    r_data_q <= insn_count_q;
                    4'h4:    r_data_q <= data_base_lo_q;
                    4'h5:    r_data_q <= data_base_hi_q;
                    4'h6:    r_data_q <= insn_ret_cnt_q;
                    4'h7:    r_data_q <= {27'd0, err_code_q};
                    4'h8:    r_data_q <= Q1_CORE_MAGIC_ID;
                    4'h9:    r_data_q <= perf_comp_active_q;
                    4'hA:    r_data_q <= perf_load_busy_q;
                    4'hB:    r_data_q <= perf_comp_stall_q;
                    default: r_data_q <= 32'd0;
                endcase
            end

            // 普通配置寄存器写入
            if (wr_commit) begin
                case (wr_addr[5:2])
                    4'h0: begin
                        if (wr_strb[1]) irq_en_q <= wr_data[8];
                    end
                    4'h1: cycle_cnt_q        <= apply_wstrb(cycle_cnt_q,        wr_data, wr_strb);
                    4'h2: insn_addr_q        <= apply_wstrb(insn_addr_q,        wr_data, wr_strb);
                    4'h3: insn_count_q       <= apply_wstrb(insn_count_q,       wr_data, wr_strb);
                    4'h4: data_base_lo_q     <= apply_wstrb(data_base_lo_q,     wr_data, wr_strb);
                    4'h5: data_base_hi_q     <= apply_wstrb(data_base_hi_q,     wr_data, wr_strb);
                    4'h6: insn_ret_cnt_q     <= apply_wstrb(insn_ret_cnt_q,     wr_data, wr_strb);
                    4'h9: perf_comp_active_q <= apply_wstrb(perf_comp_active_q, wr_data, wr_strb);
                    4'hA: perf_load_busy_q   <= apply_wstrb(perf_load_busy_q,   wr_data, wr_strb);
                    4'hB: perf_comp_stall_q  <= apply_wstrb(perf_comp_stall_q,  wr_data, wr_strb);
                    default: ;
                endcase
            end

            // RW1C 清除 DONE 与 ERROR
            if (sw_done_clr) begin
                done_q <= 1'b0;
            end
            if (sw_err_clr) begin
                error_q    <= 1'b0;
                err_code_q <= 5'd0;
            end

            // 性能与周期计数器累计（软件同拍写优先）
            if (status_busy && !(wr_commit && wr_addr[5:2] == 4'h1)) begin
                if (cycle_cnt_q != 32'hFFFF_FFFF) begin
                    cycle_cnt_q <= cycle_cnt_q + 32'd1;
                end
            end
            if ((ctrl_state == CTRL_RUN) && (insn_retire_inc != 2'd0) &&
                !(wr_commit && wr_addr[5:2] == 4'h6)) begin
                insn_ret_cnt_q <= insn_ret_cnt_q + {30'd0, insn_retire_inc};
            end
            if ((ctrl_state == CTRL_RUN) && perf_comp_active &&
                !(wr_commit && wr_addr[5:2] == 4'h9)) begin
                if (perf_comp_active_q != 32'hFFFF_FFFF) begin
                    perf_comp_active_q <= perf_comp_active_q + 32'd1;
                end
            end
            if ((ctrl_state == CTRL_RUN) && perf_load_busy &&
                !(wr_commit && wr_addr[5:2] == 4'hA)) begin
                if (perf_load_busy_q != 32'hFFFF_FFFF) begin
                    perf_load_busy_q <= perf_load_busy_q + 32'd1;
                end
            end
            if ((ctrl_state == CTRL_RUN) && perf_comp_stall &&
                !(wr_commit && wr_addr[5:2] == 4'hB)) begin
                if (perf_comp_stall_q != 32'hFFFF_FFFF) begin
                    perf_comp_stall_q <= perf_comp_stall_q + 32'd1;
                end
            end

            // IDLE -> RUN -> DRAIN -> IDLE 主控状态机
            case (ctrl_state)
                CTRL_IDLE: begin
                    launch_valid_q <= 1'b0;
                    if (sw_soft_rst_req) begin
                        if (dma_busy) begin
                            drain_is_soft_reset <= 1'b1;
                            ctrl_state          <= CTRL_DRAIN;
                        end else begin
                            soft_reset_q <= 1'b1;
                            done_q       <= 1'b0;
                            error_q      <= 1'b0;
                            err_code_q   <= 5'd0;
                        end
                    end else if (sw_launch_req) begin
                        if (status_busy) begin
                            error_q                          <= 1'b1;
                            err_code_q[Q1_ERR_BUSY_LAUNCH_BIT] <= 1'b1;
                        end else begin
                            done_q         <= 1'b0;
                            error_q        <= 1'b0;
                            err_code_q     <= 5'd0;
                            launch_valid_q <= 1'b1;
                            ctrl_state     <= CTRL_RUN;
                        end
                    end
                end

                CTRL_RUN: begin
                    if (launch_valid_q && launch_ready) begin
                        launch_valid_q <= 1'b0;
                    end

                    // 忙时重复 LAUNCH 仅拒绝并记录错误，不中断当前提交
                    if (sw_launch_req) begin
                        error_q                            <= 1'b1;
                        err_code_q[Q1_ERR_BUSY_LAUNCH_BIT] <= 1'b1;
                    end

                    if (sw_soft_rst_req) begin
                        launch_valid_q      <= 1'b0;
                        drain_is_soft_reset <= 1'b1;
                        ctrl_state          <= CTRL_DRAIN;
                    end else if (fatal_err) begin
                        launch_valid_q      <= 1'b0;
                        drain_is_soft_reset <= 1'b0;
                        error_q             <= 1'b1;
                        if (core_decode_err)       err_code_q[Q1_ERR_DECODE_BIT]       <= 1'b1;
                        if (core_sem_overflow_err) err_code_q[Q1_ERR_SEM_OVERFLOW_BIT] <= 1'b1;
                        if (axi_rd_err)            err_code_q[Q1_ERR_AXI_RD_BIT]       <= 1'b1;
                        if (axi_wr_err)            err_code_q[Q1_ERR_AXI_WR_BIT]       <= 1'b1;
                        ctrl_state          <= CTRL_DRAIN;
                    end else if (core_done) begin
                        launch_valid_q <= 1'b0;
                        done_q         <= 1'b1;
                        ctrl_state     <= CTRL_IDLE;
                    end
                end

                CTRL_DRAIN: begin
                    launch_valid_q <= 1'b0;
                    if (sw_launch_req) begin
                        error_q                            <= 1'b1;
                        err_code_q[Q1_ERR_BUSY_LAUNCH_BIT] <= 1'b1;
                    end
                    if (sw_soft_rst_req) begin
                        drain_is_soft_reset <= 1'b1;
                    end
                    if (!drain_is_soft_reset) begin
                        if (core_decode_err)       err_code_q[Q1_ERR_DECODE_BIT]       <= 1'b1;
                        if (core_sem_overflow_err) err_code_q[Q1_ERR_SEM_OVERFLOW_BIT] <= 1'b1;
                        if (axi_rd_err)            err_code_q[Q1_ERR_AXI_RD_BIT]       <= 1'b1;
                        if (axi_wr_err)            err_code_q[Q1_ERR_AXI_WR_BIT]       <= 1'b1;
                    end

                    if (!dma_busy) begin
                        soft_reset_q <= 1'b1;
                        if (drain_is_soft_reset) begin
                            done_q     <= 1'b0;
                            error_q    <= 1'b0;
                            err_code_q <= 5'd0;
                        end
                        drain_is_soft_reset <= 1'b0;
                        ctrl_state          <= CTRL_IDLE;
                    end
                end

                default: ctrl_state <= CTRL_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
