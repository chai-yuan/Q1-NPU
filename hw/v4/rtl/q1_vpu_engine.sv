`default_nettype none

/*
============================================================================
q1_vpu_engine (Q1-NPU v4 通用 8 路 uFP24 微码后处理向量引擎顶层)
----------------------------------------------------------------------------
模块职责与设计边界：
- 顺序执行 OP_VPU_PROG / OP_VPU_CFG / OP_VPU_EXEC / OP_SYNC 四类主指令：
  - 内置 128×33b 同步 IMEM（16b 微码 + 17b 预译码）、PC、两级硬件循环、三路 2D AGU（src0 / src1 / dst）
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
  - 每拍至多发射 1 条微指令。向量算术 4 拍、VLD 2 拍，共用一个向量写口；
    以写回预约表互锁 RAW/WAW 和同拍写回，标量运算及归约排空后独占发射；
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
    wire run = !reset && !abort && !fault;
    wire executing = run && state == EXECUTE;

    // PROG 每拍写一条，利用宏的高 17 位记录与运行期 CFG 无关的信息。
    typedef struct packed {
        logic [3:0] vread, vwrite;
        logic memory, load, scalar, reduction, arithmetic;
        logic [1:0] idx;
        vmem_op_e action;
        uop_t uop;
    } decoded_t;
    function automatic decoded_t decode(input uop_t inst);
        decoded_t d;
        uopcode_e code;
        logic [3:0] dest;
        code = uopcode_e'(inst[15:11]);
        dest = 4'b1 << inst[9:8];
        d = '0;
        d.uop = inst;
        d.load = code == VLD;
        d.memory = d.load || code == VST || code == VQUANT_ST;
        d.scalar = code == SALU || code == SRECIP || code == SRSQRT;
        d.reduction = code == VRED_SUM || code == VRED_MAX;
        d.arithmetic = !d.memory && code <= SRECIP;
        d.idx = inst[7:6] == 3 ? 0 : inst[7:6];
        d.action = d.load ? VLD_DATA : code == VST ? VST_BF16 :
                   inst[2] ? VST_SCALE : VST_Q8;
        if (d.load || code <= VLDEXP) d.vwrite = dest;
        if (d.arithmetic && !d.scalar) begin
            if (!inst[7]) d.vread[inst[6:5]] = 1;
            if (code <= VMIN && !inst[4]) d.vread[inst[3:2]] = 1;
            if (code == VFMA) d.vread |= dest; // 旧目的向量是加数
        end else if (code == VST || (code == VQUANT_ST && !inst[2])) begin
            d.vread = dest;
        end
        return d;
    endfunction

    wire decoded_t decoded;
    wire [6:0] imem_addr;
    q1_prim_sram_1rw #(.WIDTH($bits(decoded_t)), .DEPTH(128)) u_imem (
        .clock, .en(run && (state == PROGRAM || state == EXECUTE ||
                            (state == IDLE && cmd_valid && cmd.opcode == OP_VPU_EXEC))),
        .we(state == PROGRAM), .addr(imem_addr),
        .wdata(decode(program_data[15:0])), .rdata(decoded));
    wire uop_t uop = decoded.uop;
    wire uopcode_e op = uopcode_e'(uop[15:11]);
    wire [1:0] rd = uop[9:8];
    wire [2:0] ra = uop[7:5];
    wire [2:0] rb = uop[4:2];
    wire [1:0] ag = uop[7:6];
    wire [1:0] idx = decoded.idx;
    wire agu_desc_t desc = task_q.agu[idx];
    wire [1:0] flags = uop[1:0];
    wire memory = decoded.memory;
    wire scalar = decoded.scalar;
    wire arithmetic = decoded.arithmetic;
    wire [11:0] effective = 12'(addr[idx]) + (flags[1] ? 12'(cfg.half_offset[idx]) : 0);
    wire vmem_e target = desc.target < 4 ? VM_VSP : desc.target < 6 ? VM_ACC : VM_ACT;
    wire vmem_op_e action = decoded.action;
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

    wire alu_ready, alu_valid, alu_idle, mem_ready, wb_valid, mem_idle;
    wire vec_t a, b, c, result, wb_data;
    // slots[k] 表示 T+k 的写回目的。只前递已规格化并寄存的 ALU 写回结果；
    // VLD 数据不走旁路，避免从 Acc / VSP 选通网络直达 PWL 地址或量化器。
    logic [VPU_ALU_LATENCY-1:0][3:0] slots;
    wire [3:0] forward_mask = alu_valid ? slots[0] : '0;
    wire vec_t [3:0] readable;
    for (genvar r = 0; r < 4; r++) begin : g_read
        assign readable[r] = forward_mask[r] ? result : vectors[r];
    end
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
        if (!id[2]) return readable[id[1:0]][lane];
        return scalars[id[1:0] ^ (cfg.dual_row && lane >= 4 ? 2'd2 : 0)];
    endfunction
    wire bf16_t [1:0] scales;
    for (genvar i = 0; i < 8; i++) begin : g_lane
        wire ufp24_t x = operand(ra,i);
        assign a[i] = scalar ? scalar_operand(ra) :
                      flags[1] ? {1'b0,x[22:0]} : flags[0] ? {~x[23],x[22:0]} : x;
        assign b[i] = scalar ? scalar_operand(rb) : operand(rb,i);
        assign c[i] = readable[rd][i];
    end
    assign scales[0] = cfg.g64 ? scalars[{rd[1],1'b0}][23:8] : scalars[rd][23:8];
    assign scales[1] = cfg.g64 ? scalars[{rd[1],1'b1}][23:8] : 16'd0;

    wire [1:0] wb_reg;
    wire uop_t returned;
    wire uopcode_e wb_op = uopcode_e'(returned[15:11]);
    wire wb_reduce = wb_op == VRED_SUM || wb_op == VRED_MAX;
    wire wb_scalar = wb_reduce || wb_op == SALU || wb_op == SRECIP || wb_op == SRSQRT;
    wire [1:0] dst = returned[9:8];
    // VLD 必须避开两拍前 ALU 预约的槽，即使两者写不同的向量也不能冲突。
    logic [3:0] pending;
    always_comb begin
        pending = '0;
        for (int j = 0; j < VPU_ALU_LATENCY; j++) pending |= slots[j];
    end
    wire exclusive = scalar || decoded.reduction;
    logic scalar_pending;
    wire hazard = scalar_pending || (exclusive && |pending) ||
                  |(pending & ~forward_mask & (decoded.vread | decoded.vwrite)) ||
                  (decoded.load && |slots[VPU_LD_LATENCY]);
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
        .req_valid(valid && memory), .req_ready(mem_ready), .req, .store_data(c),
        .scales, .wb_valid, .wb_reg, .wb_data, .idle(mem_idle),
        .acc_rd, .acc_data, .vsp_rd, .vsp_data, .vsp_wr, .act_wr);

    wire repeat_loop = op == LOOP && (uop[9] ? outer != task_q.outer_m1 : inner != task_q.inner_m1);
    // EXEC 接收拍预读入口。仅在发射握手时切换到下一条；停顿时重读当前 PC。
    wire [6:0] next_pc = repeat_loop ? uop[8:2] : pc+1'b1;
    assign imem_addr = state == IDLE ? launch.pc : fire ? next_pc : pc;
    wire next_row = (op == AGU_CTRL && flags[0]) || (repeat_loop && uop[9] && !flags[0]);
    assign cmd_ready = run && state == IDLE;
    assign status = '{busy:state != IDLE, retire:run && state == RETIRE, push_mask:push_mask,
                      fault:fault, active:fire, wait_dma:1'b0};
    always_ff @(posedge clock) begin
        if (reset || abort) begin
            state <= IDLE;
            slots <= '0;
            scalar_pending <= 0;
            if (reset) fault <= 0;
        end else if (run) begin
            slots <= slots >> 4;
            if (fire && decoded.load) slots[VPU_LD_LATENCY-1] <= decoded.vwrite;
            if (fire && arithmetic) slots[VPU_ALU_LATENCY-1] <= decoded.vwrite;
            if (fire && exclusive) scalar_pending <= 1;
            if (alu_valid && wb_scalar) begin
                scalar_pending <= 0;
                scalars[dst] <= result[0];
                if (wb_reduce && cfg.dual_row) scalars[dst^2] <= result[4];
            end else if (alu_valid || wb_valid) begin
                vectors[wb_valid ? wb_reg : dst] <= wb_valid ? wb_data : result;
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
                        pc <= next_pc;
                        if (op == HALT) state <= DRAIN;
                        else if (!repeat_loop && &pc) fault <= 1;
                        if (op == VEXP2_PREP) prepared <= 1;
                        if (op == VLDEXP) prepared <= 0;
                        if (memory) begin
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
