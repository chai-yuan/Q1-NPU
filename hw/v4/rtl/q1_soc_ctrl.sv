`default_nettype none

/*
============================================================================
q1_soc_ctrl (Q1-NPU v4 AXI4-Lite 控制寄存器、异常排空与性能计数器模块)
----------------------------------------------------------------------------
模块职责与设计边界：
- 提供宿主机侧 32-bit AXI4-Lite 从口寄存器映射，负责配置指令流起始偏移、
  指令条数、64-bit 全局基址 data_base_addr（要求 16 B 对齐）与中断使能，
  并通过 launch_valid/launch_ready 向 q1_core_top 提交任务；launch 握手后
  保持 data_base_addr 稳定直至本次任务结束。
- 非法 launch 参数（如 count == 0 或 addr 未按 16 B 对齐）交由前端 Fetch 统一
  校验并报 decode_err，本模块保持控制路径轻量。
- 统一编排异常与软复位排空状态机（IDLE -> RUN -> DRAIN -> IDLE）：
  - 汇总来自 Core（decode_err / sem_overflow / engine_fault[3:0]）与 DMA
    （rd_err / wr_err）的错误信号（均约定为持平至复位），任意错误在同拍均
    优先于 core_status.done 成功完成；
  - RUN 期间发生致命错误或收到软复位请求时置位 abort 停止接单，待
    dma_status.busy 撤销后输出 soft_reset 同步清空 Core 与 DMA，再回 IDLE；
  - IDLE 态且 dma_status.busy == 0 时收到软复位请求，直接输出单拍 soft_reset
    并清除软件可见状态寄存器，不滞留排空态；
  - ext_reset 为外部硬复位，独立于软件发起的排空流程。
- 依据 core_status 统计活跃周期、累计退休指令数（retire[3:0] 与 done）以及
  四引擎 active / wait_sem、Load/Store wait_dma 与 Fetch fetch_wait_dma 等
  性能事件，并按配置驱动 irq 中断。
============================================================================
*/
module q1_soc_ctrl import q1_pkg::*; #(
    parameter int unsigned C_S_AXI_CONTROL_ADDR_WIDTH = 16,
    parameter int unsigned C_S_AXI_CONTROL_DATA_WIDTH = 32
) (
    input  wire                                    clock,
    input  wire                                    ext_reset,
    output wire                                    irq,
    output wire                                    abort,
    output wire                                    soft_reset,
    output wire                                    launch_valid,
    input  wire                                    launch_ready,
    output wire launch_t                           launch,
    output wire [63:0]                             data_base_addr,
    input  wire core_status_t                      core_status,
    input  wire dma_status_t                       dma_status,

    input  wire                                    s_axi_control_AWVALID,
    output wire                                    s_axi_control_AWREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]   s_axi_control_AWADDR,
    input  wire                                    s_axi_control_WVALID,
    output wire                                    s_axi_control_WREADY,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]   s_axi_control_WDATA,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH/8-1:0] s_axi_control_WSTRB,
    output wire                                    s_axi_control_BVALID,
    input  wire                                    s_axi_control_BREADY,
    output wire [1:0]                              s_axi_control_BRESP,
    input  wire                                    s_axi_control_ARVALID,
    output wire                                    s_axi_control_ARREADY,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]   s_axi_control_ARADDR,
    output wire                                    s_axi_control_RVALID,
    input  wire                                    s_axi_control_RREADY,
    output wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]   s_axi_control_RDATA,
    output wire [1:0]                              s_axi_control_RRESP
);
    typedef enum logic [1:0] {IDLE, RUN, DRAIN} state_e;
    state_e state;
    logic aw_seen, w_seen, b_valid, r_valid;
    logic [C_S_AXI_CONTROL_ADDR_WIDTH-1:0] aw_addr;
    logic [31:0] w_data, r_data;
    logic [3:0] strb;
    assign s_axi_control_AWREADY = !ext_reset && !aw_seen && !b_valid;
    assign s_axi_control_WREADY = !ext_reset && !w_seen && !b_valid;
    assign s_axi_control_ARREADY = !ext_reset && !r_valid;
    assign s_axi_control_BVALID = b_valid;
    assign s_axi_control_RVALID = r_valid;
    assign s_axi_control_BRESP = 0;
    assign s_axi_control_RRESP = 0;
    assign s_axi_control_RDATA = r_data;
    wire write = aw_seen && w_seen;
    wire control = write && aw_addr == 0;
    wire request = control && strb[0] && w_data[0];
    wire clear = control && strb[0] && w_data[4];
    logic pending, irq_en, done;
    logic [9:0] errors;
    logic [63:0] base;
    launch_t config_q;
    logic [31:0] cycles, retired;
    logic [31:0] perf [0:10];
    wire [10:0] event_en = {core_status.fetch_wait_dma, core_status.wait_dma[Q_STORE],
        core_status.wait_dma[Q_LOAD], core_status.wait_sem, core_status.active};
    wire [9:0] fatal_bits = {1'b0,core_status.engine_fault,1'b0,dma_status.wr_err,
        dma_status.rd_err,core_status.sem_overflow,core_status.decode_err};
    wire [9:0] new_errors = fatal_bits | {request && state == IDLE && |base[3:0],
        4'b0,request && state != IDLE,4'b0};
    wire [31:0] mask = {{8{strb[3]}},{8{strb[2]}},{8{strb[1]}},{8{strb[0]}}};
    function automatic logic [31:0] update(input logic [31:0] old);
        return (old & ~mask) | (w_data & mask);
    endfunction

    assign irq = irq_en && (done || |errors);
    assign launch_valid = pending && !clear && !ext_reset;
    assign launch = config_q;
    assign data_base_addr = base;
    // RUN 同拍优先锁存故障，DRAIN 输出寄存的全局中止，避免组合反馈到状态总线。
    assign abort = state == DRAIN || clear;
    assign soft_reset = abort && !dma_status.busy;
    wire [31:0] csr = {23'b0,irq_en,4'b0,|errors,state != IDLE,done,1'b0};
    function automatic logic [31:0] read_reg(input logic [C_S_AXI_CONTROL_ADDR_WIDTH-1:0] addr);
        case (addr)
            'h00: return csr;
            'h04: return cycles;
            'h08: return config_q.addr;
            'h0c: return config_q.count;
            'h10: return base[31:0];
            'h14: return base[63:32];
            'h18: return retired;
            'h1c: return 32'(errors);
            'h20: return 32'h5131_5634;
            default: begin
                for (int i = 0; i < 11; i++)
                    if (32'(addr) == 'h24 + i*4) return perf[i];
                return 0;
            end
        endcase
    endfunction

    always_ff @(posedge clock) begin
        if (ext_reset) begin
            {aw_seen,w_seen,b_valid,r_valid} <= '0;
        end else begin
            if (s_axi_control_AWVALID && s_axi_control_AWREADY) begin
                aw_seen <= 1;
                aw_addr <= s_axi_control_AWADDR;
            end
            if (s_axi_control_WVALID && s_axi_control_WREADY) begin
                w_seen <= 1;
                w_data <= s_axi_control_WDATA;
                strb <= s_axi_control_WSTRB;
            end
            if (write) begin
                {aw_seen,w_seen} <= '0;
                b_valid <= 1;
            end else if (s_axi_control_BREADY) b_valid <= 0;
            if (s_axi_control_ARVALID && s_axi_control_ARREADY) begin
                r_valid <= 1;
                r_data <= read_reg(s_axi_control_ARADDR);
            end else if (s_axi_control_RREADY) r_valid <= 0;
        end
    end

    always_ff @(posedge clock) begin
        if (ext_reset || clear) begin
            state <= !ext_reset && dma_status.busy ? DRAIN : IDLE;
            {done,irq_en,pending,errors,cycles,retired} <= '0;
            for (int i = 0; i < 11; i++) perf[i] <= 0;
            if (ext_reset) begin
                config_q <= '0;
                base <= 0;
            end
        end else begin
            if (control && strb[1]) irq_en <= w_data[8];
            if (control && strb[0] && w_data[1]) done <= 0;
            if (control && strb[0] && w_data[3]) errors <= 0;
            if (write && state == IDLE) begin
                case (aw_addr)
                    'h04: cycles <= update(cycles);
                    'h08: config_q.addr <= update(config_q.addr);
                    'h0c: config_q.count <= update(config_q.count);
                    'h10: base[31:0] <= update(base[31:0]);
                    'h14: base[63:32] <= update(base[63:32]);
                    'h18: retired <= update(retired);
                    default: for (int i = 0; i < 11; i++)
                        if (32'(aw_addr) == 'h24+i*4) perf[i] <= update(perf[i]);
                endcase
            end
            if (state == RUN && !pending) begin
                cycles <= cycles+1;
                retired <= retired + $countones(core_status.retire) +
                           32'(core_status.done && !(|fatal_bits));
                for (int i = 0; i < 11; i++) if (event_en[i]) perf[i] <= perf[i]+1;
            end
            if (state != DRAIN && |new_errors) errors <= errors | new_errors;
            case (state)
                IDLE: if (request) begin
                    done <= 0;
                    if (!(|new_errors)) begin
                        pending <= 1;
                        state <= RUN;
                    end
                end
                RUN: begin
                    if (launch_valid && launch_ready) pending <= 0;
                    if (|fatal_bits) begin
                        pending <= 0;
                        state <= DRAIN;
                    end else if (core_status.done) begin
                        done <= 1;
                        state <= IDLE;
                    end
                end
                default: if (!dma_status.busy) state <= IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
