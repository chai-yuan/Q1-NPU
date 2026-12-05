`default_nettype none

/*
============================================================================
q1_semaphore_unit (Q1-NPU v3 六向环形硬件信号量管理单元)
----------------------------------------------------------------------------
模块职责：
- 维护 Load <-> Compute <-> Store <-> Load 三节点环上的 6 个 8-bit 无符号
  信号量计数器：
  - sem_l2c / sem_c2l：Load 与 Compute 之间（保护 Wgt / Act SRAM）
  - sem_c2s / sem_s2c：Compute 与 Store 之间（保护 Acc SRAM）
  - sem_l2s / sem_s2l：Load 与 Store 之间（保护 Aux SRAM 与 PWL LUT）
- 在复位以及每次成功接受 LAUNCH (clear_all) 时将全部 6 个计数器清零。
- 向各执行引擎实时提供基于拍前值的令牌非零就绪指示，供指令启动时原子检查
  所需的全部 pop 条件（任意一项未满足时不消费任何令牌）。
- 同一时钟周期内若对同一计数器同时存在合法 pop 与 push，按净增量更新；
  若净增量导致计数超过 255，则将对应计数钳位在 255 并置位 sem_overflow_err。
============================================================================
*/
module q1_semaphore_unit #(
    parameter int unsigned SEM_WIDTH = 8
) (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 clear_all,

    // Load 引擎信号量握手接口 (prev = Store, next = Compute)
    output wire                 load_prev_avail,
    output wire                 load_next_avail,
    input  wire                 load_pop_prev,
    input  wire                 load_pop_next,
    input  wire                 load_push_prev,
    input  wire                 load_push_next,

    // Compute 引擎信号量握手接口 (prev = Load, next = Store)
    output wire                 comp_prev_avail,
    output wire                 comp_next_avail,
    input  wire                 comp_pop_prev,
    input  wire                 comp_pop_next,
    input  wire                 comp_push_prev,
    input  wire                 comp_push_next,

    // Store 引擎信号量握手接口 (prev = Compute, next = Load)
    output wire                 store_prev_avail,
    output wire                 store_next_avail,
    input  wire                 store_pop_prev,
    input  wire                 store_pop_next,
    input  wire                 store_push_prev,
    input  wire                 store_push_next,

    // 溢出错误与调试观测端口
    output wire                 sem_overflow_err,
    output wire [SEM_WIDTH-1:0] dbg_sem_l2c,
    output wire [SEM_WIDTH-1:0] dbg_sem_c2l,
    output wire [SEM_WIDTH-1:0] dbg_sem_c2s,
    output wire [SEM_WIDTH-1:0] dbg_sem_s2c,
    output wire [SEM_WIDTH-1:0] dbg_sem_l2s,
    output wire [SEM_WIDTH-1:0] dbg_sem_s2l
);

    localparam logic [SEM_WIDTH-1:0] SEM_MAX = {SEM_WIDTH{1'b1}};

    logic [SEM_WIDTH-1:0] sem_l2c_q;
    logic [SEM_WIDTH-1:0] sem_c2l_q;
    logic [SEM_WIDTH-1:0] sem_c2s_q;
    logic [SEM_WIDTH-1:0] sem_s2c_q;
    logic [SEM_WIDTH-1:0] sem_l2s_q;
    logic [SEM_WIDTH-1:0] sem_s2l_q;
    logic                 ovf_q;

    // 拍前值非零就绪指示
    assign load_prev_avail  = (sem_s2l_q != '0);
    assign load_next_avail  = (sem_c2l_q != '0);
    assign comp_prev_avail  = (sem_l2c_q != '0);
    assign comp_next_avail  = (sem_s2c_q != '0);
    assign store_prev_avail = (sem_c2s_q != '0);
    assign store_next_avail = (sem_l2s_q != '0);

    assign sem_overflow_err = ovf_q;
    assign dbg_sem_l2c      = sem_l2c_q;
    assign dbg_sem_c2l      = sem_c2l_q;
    assign dbg_sem_c2s      = sem_c2s_q;
    assign dbg_sem_s2c      = sem_s2c_q;
    assign dbg_sem_l2s      = sem_l2s_q;
    assign dbg_sem_s2l      = sem_s2l_q;

    // 单个计数器的净增量更新与溢出判定
    wire ovf_l2c = (sem_l2c_q == SEM_MAX) && load_push_next  && !comp_pop_prev;
    wire ovf_c2l = (sem_c2l_q == SEM_MAX) && comp_push_prev  && !load_pop_next;
    wire ovf_c2s = (sem_c2s_q == SEM_MAX) && comp_push_next  && !store_pop_prev;
    wire ovf_s2c = (sem_s2c_q == SEM_MAX) && store_push_prev && !comp_pop_next;
    wire ovf_l2s = (sem_l2s_q == SEM_MAX) && load_push_prev  && !store_pop_next;
    wire ovf_s2l = (sem_s2l_q == SEM_MAX) && store_push_next && !load_pop_prev;

    always_ff @(posedge clock) begin
        if (reset || clear_all) begin
            sem_l2c_q <= '0;
            sem_c2l_q <= '0;
            sem_c2s_q <= '0;
            sem_s2c_q <= '0;
            sem_l2s_q <= '0;
            sem_s2l_q <= '0;
            ovf_q     <= 1'b0;
        end else begin
            // L -> C
            if (load_push_next && !comp_pop_prev) begin
                sem_l2c_q <= (sem_l2c_q == SEM_MAX) ? SEM_MAX : (sem_l2c_q + SEM_WIDTH'(1));
            end else if (!load_push_next && comp_pop_prev && (sem_l2c_q != '0)) begin
                sem_l2c_q <= sem_l2c_q - SEM_WIDTH'(1);
            end

            // C -> L
            if (comp_push_prev && !load_pop_next) begin
                sem_c2l_q <= (sem_c2l_q == SEM_MAX) ? SEM_MAX : (sem_c2l_q + SEM_WIDTH'(1));
            end else if (!comp_push_prev && load_pop_next && (sem_c2l_q != '0)) begin
                sem_c2l_q <= sem_c2l_q - SEM_WIDTH'(1);
            end

            // C -> S
            if (comp_push_next && !store_pop_prev) begin
                sem_c2s_q <= (sem_c2s_q == SEM_MAX) ? SEM_MAX : (sem_c2s_q + SEM_WIDTH'(1));
            end else if (!comp_push_next && store_pop_prev && (sem_c2s_q != '0)) begin
                sem_c2s_q <= sem_c2s_q - SEM_WIDTH'(1);
            end

            // S -> C
            if (store_push_prev && !comp_pop_next) begin
                sem_s2c_q <= (sem_s2c_q == SEM_MAX) ? SEM_MAX : (sem_s2c_q + SEM_WIDTH'(1));
            end else if (!store_push_prev && comp_pop_next && (sem_s2c_q != '0)) begin
                sem_s2c_q <= sem_s2c_q - SEM_WIDTH'(1);
            end

            // L -> S
            if (load_push_prev && !store_pop_next) begin
                sem_l2s_q <= (sem_l2s_q == SEM_MAX) ? SEM_MAX : (sem_l2s_q + SEM_WIDTH'(1));
            end else if (!load_push_prev && store_pop_next && (sem_l2s_q != '0)) begin
                sem_l2s_q <= sem_l2s_q - SEM_WIDTH'(1);
            end

            // S -> L
            if (store_push_next && !load_pop_prev) begin
                sem_s2l_q <= (sem_s2l_q == SEM_MAX) ? SEM_MAX : (sem_s2l_q + SEM_WIDTH'(1));
            end else if (!store_push_next && load_pop_prev && (sem_s2l_q != '0)) begin
                sem_s2l_q <= sem_s2l_q - SEM_WIDTH'(1);
            end

            if (ovf_l2c || ovf_c2l || ovf_c2s || ovf_s2c || ovf_l2s || ovf_s2l) begin
                ovf_q <= 1'b1;
            end
        end
    end

endmodule

`default_nettype wire
