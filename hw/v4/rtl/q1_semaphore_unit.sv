`default_nettype none

/*
============================================================================
q1_semaphore_unit (Q1-NPU v4 四引擎全连接 12 路环形信号量管理单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 维护 4 引擎两两之间的 12 条有向边（每条边 1 个 8-bit 无符号饱和计数器，
  共 96 DFFs），协调 Load / Compute / VPU / Store 之间的跨引擎数据与 Bank 依赖。
- 3-bit 掩码拓扑映射（按 queue_e 编号 0..3 从小到大跳过自身；pop_mask[q] 指向
  来源引擎，push_mask[q] 指向目的引擎）：
  - Q_LOAD  (0)：bit[0]=COMP(1), bit[1]=VPU(2),  bit[2]=STORE(3)
  - Q_COMP  (1)：bit[0]=LOAD(0), bit[1]=VPU(2),  bit[2]=STORE(3)
  - Q_VPU   (2)：bit[0]=LOAD(0), bit[1]=COMP(1), bit[2]=STORE(3)
  - Q_STORE (3)：bit[0]=LOAD(0), bit[1]=COMP(1), bit[2]=VPU(2)
- 判定与更新时序：
  - eligible[q] 按拍初余额组合检查 pop_mask[q] 对应来源边是否均 > 0（不设同拍
    retire -> eligible 旁路，新发布令牌下一拍可消费，切断跨引擎组合长路径）；
  - issue[q] 为实际发射握手（调用方保证仅在 eligible[q] 为高时置位），同拍消费
    pop_mask[q]；retire[q] 同拍按 push_mask[q] 发布令牌；
  - 同一条有向边同拍同时 +1 与 -1 直接相抵（不误报溢出）；仅当余额已达 8'hFF 且
    净增 +1 时饱和不回卷，并置位 overflow（持平至复位）。
- 控制优先级：reset 同步清零计数器与 overflow；start 清零 12 个计数器以开启新批次；
  abort 抑制本拍所有计数器变更与新溢出触发（已置位的 overflow 保持至复位）。
============================================================================
*/
module q1_semaphore_unit (
    input  wire            clock,
    input  wire            reset,
    input  wire            abort,
    input  wire            start,
    input  wire [3:0][2:0] pop_mask,
    output wire [3:0]      eligible,
    input  wire [3:0]      issue,
    input  wire [3:0]      retire,
    input  wire [3:0][2:0] push_mask,
    output wire            overflow
);
    logic [3:0][2:0][7:0] tokens; // 按消费者及其 pop 位索引
    wire [3:0][2:0] blocked, full_push;
    logic overflow_q;
    assign overflow = overflow_q;
    for (genvar dst = 0; dst < 4; dst++) begin : g_dst
        assign eligible[dst] = !(|blocked[dst]);
        for (genvar i = 0; i < 3; i++) begin : g_source
            localparam int SRC = i < dst ? i : i+1;
            localparam int BIT_IDX = dst < SRC ? dst : dst-1;
            wire inc = retire[SRC] && push_mask[SRC][BIT_IDX];
            wire dec = issue[dst] && pop_mask[dst][i];
            assign blocked[dst][i] = pop_mask[dst][i] && tokens[dst][i] == 0;
            assign full_push[dst][i] = inc && !dec && (&tokens[dst][i]);
            always_ff @(posedge clock) begin
                if (reset || (start && !abort)) tokens[dst][i] <= 0;
                else if (!abort && (inc != dec) && !full_push[dst][i])
                    tokens[dst][i] <= inc ? tokens[dst][i]+1'b1 : tokens[dst][i]-1'b1;
            end
        end
    end
    always_ff @(posedge clock) begin
        if (reset) overflow_q <= 0;
        else if (!abort && !start && |full_push) overflow_q <= 1;
    end
endmodule

`default_nettype wire
