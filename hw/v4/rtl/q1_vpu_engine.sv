`default_nettype none

/*
============================================================================
q1_vpu_engine (Q1-NPU v4 通用 8 路 uFP24 微码后处理向量引擎顶层)
----------------------------------------------------------------------------
模块职责与设计边界：
- 顺序执行 OP_VPU_PROG / OP_VPU_CFG / OP_VPU_EXEC / OP_SYNC 四类主指令：
  - 内置 128×16b 微码 IMEM、PC、两级硬件循环、三路 2D AGU（src0 / src1 / dst）
    以及持久化寄存器堆 v0..v3（8×uFP24）与 s0..s3（uFP24）；配置、微码程序与
    标量寄存器跨 EXEC 保留，首次使用前由软件初始化；
  - OP_VPU_PROG 顺序装填 1..6 条微指令；OP_VPU_CFG 持久化配置步长、常数与
    dual_row 等模式；OP_VPU_EXEC 指定入口 PC、循环次数与三路基址触发微核运行。
- AGU 与双行扫描规则：
  - AGU 按成功访存推进，支持行回绕（REWIND）、零外步长 1D 参数广播与半头偏移；
  - 当 dual_row == 1 且访问 VM_ACC 时，外循环按奇偶步进：偶数外步仅翻转
    pair_sel（0->1），奇数外步按 outer_stride 递增 acc_addr 并清 pair_sel，
    确保单条 OP_VPU_EXEC 线性扫完整个 Prefill 2D Acc 分块。
- 单发射控制与子模块协作：
  - 每拍至多发射 1 条微指令，控制端统一处理寄存器相关性与写回槽冲突；
  - 算术委托 q1_vpu_alu，访存与量化打包委托 q1_vpu_lsu；因单发射决定多路 VSP
    读恒互斥，对外仅使用单路 vsp_rd / vsp_data 共享服务 src0 与 src1；
  - PWL 查找表由 q1_load_engine 经 pwl_wr 直接装填至 ALU，装填与查表互斥由
    主指令信号量保证。
- 退休、异常与中止契约：
  - 微核遇 HALT 须等待 ALU 与 LSU 全部排空且无遗留半字后才退休；
  - status.wait_dma 恒为 0；status.active 统计有效微指令发射拍；非法主指令/
    微指令、非法 (target, op) 组合或 HALT 遗留未拼完缓存置位 status.fault
    （持平至复位）；
  - abort 当拍立即撤销片上读写使能、退休与新发射，清空 ALU/LSU 在途状态。

内部模块拓扑：
  pwl_wr (from Load) --------+
                             v
  cmd (PROG/CFG/EXEC) --> +---------------------+     in_uop / a,b,c      +------------+
                          |  q1_vpu_engine CTRL |------------------------>| q1_vpu_alu |
                          | (IMEM/AGU/v0..3/s0..3)|<----------------------| (8路uFP24) |
                          +----------+----------+     out_valid/result    +------------+
                                     | req / store_data / dual_row / row1_stride
                                     v
                          +---------------------+
                          |     q1_vpu_lsu      |<--> acc_rd / vsp_rd / vsp_wr / act_wr
                          +---------------------+
============================================================================
*/
module q1_vpu_engine import q1_pkg::*; (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    input  wire pwl_wr_t        pwl_wr,
    output wire acc_rd_t        acc_rd,
    input  wire vec_t           acc_data,
    output wire vsp_rd_t        vsp_rd,
    input  wire beat_t          vsp_data,
    output wire vsp_wr_t        vsp_wr,
    output wire act_wr_t        act_wr
);
    typedef enum logic [2:0] {IDLE, PROGRAM, EXECUTE, DRAIN, RETIRE} state_e;
    state_e state;
    logic fault;
    logic [2:0] push_mask, prog_left;
    logic [6:0] pc;
    logic [95:0] program_data;
    vcfg_t cfg;
    exec_t task_q;
    wire exec_t launch = exec_t'(cmd.payload);
    logic [7:0] outer;
    logic [8:0] inner;
    logic [2:0][10:0] row_base, addr;
    logic [2:0] parity;
    logic [1:0] partial;
    vmem_req_t saved;
    logic prepared;
    vec_t [3:0] vectors;
    ufp24_t [3:0] scalars;
    logic [3:0] pending;
    logic load_issued;
    wire run = !reset && !abort && !fault;
    wire executing = run && state == EXECUTE;
    wire uop_t uop;
    q1_prim_small_ram u_imem (.clock, .we(run && state == PROGRAM), .addr(pc),
        .wdata(program_data[15:0]), .rdata(uop));
    wire uopcode_e op = uopcode_e'(uop[15:11]);
    wire [1:0] rd = uop[9:8];
    wire [2:0] ra = uop[7:5];
    wire [2:0] rb = uop[4:2];
    wire [1:0] ag = uop[7:6];
    wire [1:0] idx = ag == 3 ? 0 : ag;
    wire agu_desc_t desc = task_q.agu[idx];
    wire [1:0] flags = uop[1:0];
    wire memory = op == VLD || op == VST || op == VQUANT_ST;
    wire scalar = op == SALU || op == SRECIP || op == SRSQRT;
    wire reduction = op == VRED_SUM || op == VRED_MAX;
    wire arithmetic = !memory && op <= SRECIP;
    wire [11:0] effective = 12'(addr[idx]) + (flags[1] ? 12'(cfg.half_offset[idx]) : 0);
    wire vmem_e target = desc.target < 4 ? VM_VSP : desc.target < 6 ? VM_ACC : VM_ACT;
    wire vmem_op_e action = op == VLD ? VLD_DATA : op == VST ? VST_BF16 :
                            uop[2] ? VST_SCALE : VST_Q8;
    wire [1:0] bank = target == VM_ACT ? {1'b0,cfg.act_bank} : desc.target[1:0];
    wire vmem_req_t req = '{op:action,target:target,bank:bank,addr:effective[9:0],reg_id:rd};
    wire pack = action == VST_Q8 || (action == VST_BF16 && cfg.dual_row);
    wire complete = !pack || partial == (action == VST_Q8 && cfg.dual_row ? 3 : 1);
    wire [11:0] last_addr = effective + (pack && cfg.dual_row ? 12'(cfg.row1_stride) : 0);
    wire bad_mem = ag == 3 || desc.target == 7 || uop[10] ||
        (target == VM_ACC && (action != VLD_DATA || last_addr >= 512)) ||
        (target == VM_ACT && (action < VST_Q8 || last_addr >= 1024)) ||
        (target == VM_VSP && 32'(last_addr) >= VSP_DEPTH) ||
        (pack && partial != 0 && (saved.target != target || saved.bank != bank ||
                                  saved.op != action || saved.addr != req.addr));

    wire bf16_t imm0 = task_q.override_imm ? task_q.imm : cfg.imm0;
    function automatic ufp24_t scalar_operand(input logic [2:0] id);
        case (id)
            4: return from_bf16(imm0);
            5: return from_bf16(cfg.imm1);
            6: return 0;
            7: return FP_ONE;
            default: return scalars[id[1:0]];
        endcase
    endfunction
    function automatic ufp24_t operand(input logic [2:0] id, input int lane);
        if (!id[2]) return vectors[id[1:0]][lane];
        return scalars[id[1:0] ^ (cfg.dual_row && lane >= 4 ? 2'd2 : 0)];
    endfunction
    wire vec_t a, b, c, result, wb_data;
    wire bf16_t [1:0] scales;
    for (genvar i = 0; i < 8; i++) begin : g_lane
        wire ufp24_t x = operand(ra,i);
        assign a[i] = scalar ? scalar_operand(ra) :
                      flags[1] ? {1'b0,x[22:0]} : flags[0] ? {~x[23],x[22:0]} : x;
        assign b[i] = scalar ? scalar_operand(rb) : operand(rb,i);
        assign c[i] = vectors[rd][i];
    end
    assign scales[0] = cfg.g64 ? scalars[{rd[1],1'b0}][23:8] : scalars[rd][23:8];
    assign scales[1] = cfg.g64 ? scalars[{rd[1],1'b1}][23:8] : 16'd0;

    wire alu_ready, alu_valid, alu_idle, mem_ready, wb_valid, mem_idle;
    wire [1:0] wb_reg;
    wire uop_t returned;
    wire uopcode_e wb_op = uopcode_e'(returned[15:11]);
    wire wb_reduce = wb_op == VRED_SUM || wb_op == VRED_MAX;
    wire wb_scalar = wb_reduce || wb_op == SALU || wb_op == SRECIP || wb_op == SRSQRT;
    wire [1:0] dst = returned[9:8];
    // LSU 在发射后第 2 拍写回，普通 ALU 在第 1 拍写回。保留一个向量写口。
    wire vector_alu = arithmetic && !scalar && !reduction;
    wire hazard = (!alu_idle && !alu_valid) ||
        (alu_valid && wb_scalar && (arithmetic || (memory && action == VST_SCALE))) ||
        (alu_valid && !wb_scalar && ((memory && rd == dst && action != VST_SCALE) ||
            (arithmetic && !scalar && (ra == {1'b0,dst} || rb == {1'b0,dst} ||
                                       (op == VFMA && rd == dst))))) ||
        (load_issued && vector_alu) ||
        (memory && action != VST_SCALE && pending[rd]) ||
        (arithmetic && !scalar && ((!ra[2] && pending[ra[1:0]]) ||
         (!rb[2] && pending[rb[1:0]]) || (!reduction && pending[rd])));
    wire bad_uop = op > HALT || (memory && bad_mem) ||
        (arithmetic && uop[10]) || (op == LOOP && uop[10]) ||
        (op == VEXP2_PREP && prepared) || (op == VLDEXP && !prepared) ||
        (op == HALT && (partial != 0 || prepared));
    wire valid = executing && !hazard && !bad_uop;
    wire fire = valid && (memory ? mem_ready : arithmetic ? alu_ready : 1'b1);
    q1_vpu_alu u_alu (.clock, .reset, .abort, .pwl_wr, .dual_row(cfg.dual_row),
        .in_valid(valid && arithmetic), .in_ready(alu_ready), .in_uop(uop), .a, .b, .c,
        .out_valid(alu_valid), .out_uop(returned), .result, .idle(alu_idle));
    q1_vpu_lsu u_lsu (.clock, .reset, .abort, .dual_row(cfg.dual_row), .row1_stride(cfg.row1_stride),
        .req_valid(valid && memory), .req_ready(mem_ready), .req, .store_data(vectors[rd]),
        .scales, .wb_valid, .wb_reg, .wb_data, .idle(mem_idle),
        .acc_rd, .acc_data, .vsp_rd, .vsp_data, .vsp_wr, .act_wr);

    wire repeat_loop = op == LOOP && (uop[9] ? outer != task_q.outer_m1 : inner != task_q.inner_m1);
    wire next_row = (op == AGU_CTRL && flags[0]) || (repeat_loop && uop[9] && !flags[0]);
    assign cmd_ready = run && state == IDLE;
    assign status = '{busy:state != IDLE, retire:run && state == RETIRE, push_mask:push_mask,
                      fault:fault, active:fire, wait_dma:1'b0};
    always_ff @(posedge clock) begin
        if (reset || abort) begin
            state <= IDLE;
            pending <= 0;
            load_issued <= 0;
            if (reset) fault <= 0;
        end else if (run) begin
            load_issued <= fire && op == VLD;
            if (alu_valid) begin
                if (wb_scalar) begin
                    scalars[dst] <= result[0];
                    if (wb_reduce && cfg.dual_row) scalars[dst^2] <= result[4];
                end else vectors[dst] <= result;
            end
            if (wb_valid) begin
                vectors[wb_reg] <= wb_data;
                pending[wb_reg] <= 0;
            end
            case (state)
                IDLE: if (cmd_valid) begin
                    push_mask <= cmd.push_mask;
                    case (cmd.opcode)
                        OP_SYNC: state <= RETIRE;
                        OP_VPU_PROG: begin
                            if (cmd.payload[9:7] == 0 || cmd.payload[9:7] > 6 ||
                                8'(cmd.payload[6:0])+8'(cmd.payload[9:7]) > 128) fault <= 1;
                            else begin
                                pc <= cmd.payload[6:0];
                                prog_left <= cmd.payload[9:7];
                                program_data <= cmd.payload[117:22];
                                state <= PROGRAM;
                            end
                        end
                        OP_VPU_CFG: begin
                            cfg <= vcfg_t'(cmd.payload);
                            state <= RETIRE;
                        end
                        OP_VPU_EXEC: begin
                            task_q <= launch;
                            pc <= launch.pc;
                            {inner,outer,parity,partial,prepared} <= '0;
                            for (int j = 0; j < 3; j++) begin
                                row_base[j] <= 11'(launch.agu[j].base);
                                addr[j] <= 11'(launch.agu[j].base);
                            end
                            state <= EXECUTE;
                        end
                        default: fault <= 1;
                    endcase
                end
                PROGRAM: begin
                    pc <= pc+1'b1;
                    program_data <= program_data >> 16;
                    prog_left <= prog_left-1'b1;
                    if (prog_left == 1) state <= RETIRE;
                end
                EXECUTE: begin
                    if (bad_uop) fault <= 1;
                    if (fire) begin
                        pc <= repeat_loop ? uop[8:2] : pc+1'b1;
                        if (op == HALT) state <= DRAIN;
                        else if (!repeat_loop && &pc) fault <= 1;
                        if (op == VEXP2_PREP) prepared <= 1;
                        if (op == VLDEXP) prepared <= 0;
                        if (memory) begin
                            if (action == VLD_DATA) pending[rd] <= 1;
                            if (pack) begin
                                saved <= req;
                                partial <= complete ? 0 : partial+1'b1;
                            end
                            if (flags[0] && complete) addr[idx] <= addr[idx] + 11'(cfg.inner_step[idx]);
                        end
                        if (op == LOOP) begin
                            if (uop[9]) outer <= repeat_loop ? outer+1'b1 : 0;
                            else inner <= repeat_loop ? inner+1'b1 : 0;
                        end
                        for (int j = 0; j < 3; j++) begin
                            if ((op == AGU_CTRL && (uop[10:9] == 3 || uop[10:9] == 2'(j))) ||
                                (op == LOOP && next_row)) begin
                                logic [11:0] base;
                                base = 12'(row_base[j]);
                                if (next_row) begin
                                    if (cfg.dual_row && (task_q.agu[j].target == 4 ||
                                                        task_q.agu[j].target == 5)) begin
                                        parity[j] <= !parity[j];
                                        if (!parity[j]) base[0] = 1;
                                        else begin
                                            base[0] = 0;
                                            base += 12'(cfg.outer_stride[j]) << 1;
                                        end
                                    end else base += 12'(cfg.outer_stride[j]);
                                    if (base[11]) fault <= 1;
                                    row_base[j] <= base[10:0];
                                end
                                addr[j] <= base[10:0];
                            end
                        end
                    end
                end
                DRAIN: if (alu_idle && mem_idle) state <= RETIRE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
