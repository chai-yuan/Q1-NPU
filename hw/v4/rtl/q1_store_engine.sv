`default_nettype none

/*
============================================================================
q1_store_engine (Q1-NPU v4 纯流式 2D 外部写回引擎)
----------------------------------------------------------------------------
模块职责与设计边界：
- 执行 OP_STORE 与 OP_SYNC 指令，剥离全部后处理算术与参数缓存，仅从片上 VSP
  连续读取 128-bit（16 B）字流式写回外部内存（不直读 Acc）。
- 2D 突发合并与写命令/数据顺序契约：
  - 行尾非整 16 B 有效字节经 16-bit strb 标记；仅当行间物理地址连续且每行整拍
    对齐（bytes_per_row[3:0] == 0）时跨行合并为单笔写命令，其余按行发命令；
  - 与 q1_soc_dma 保持顺序约定：每笔合并或单行写命令的 store_req.cmd 必须先于
    或同拍于该命令首拍 store_req.data 完成握手；
  - 跨行可连续推送命令与数据，无需逐行干等写响应。
- 固定读延迟与反压适配：
  - q1_vsp_mem 读延迟固定 2 拍且无反压，发起 vsp_rd 前须为在途返回预留内部
    弹性缓冲槽位（约 4 × 128b），保证满速 II=1 流水同时在 store_rsp.data_ready
    拉低时严格保持 data / strb / last 稳定不丢数。
- 退休、异常与中止契约：
  - 一次只处理一条 OP_STORE，收齐本条指令全部写命令对应的 store_rsp.done 脉冲后
    统一退休并释放 VSP Bank；遇 OP_SYNC 时旧写已全部结束，直接安全退休；
  - 非法尺寸、未对齐 dram_addr/stride 或 VSP 地址越界置位 status.fault（持平至复位）；
  - abort 当拍立即撤销 vsp_rd.en、store_req.cmd.valid、store_req.data_valid、
    status.retire 与 cmd_ready。
============================================================================
*/
module q1_store_engine import q1_pkg::*; (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    output wire vsp_rd_t        vsp_rd,
    input  wire beat_t          vsp_data,
    output wire wr_req_t        store_req,
    input  wire wr_rsp_t        store_rsp
);
    wire transfer_t t = transfer_t'(cmd.payload);
    wire [31:0] words = (32'(t.count)+15) >> 4;
    wire [31:0] total = words * 32'(t.rows);
    wire [31:0] pitch = t.stride == 0 ? words << 4 : t.stride;
    wire merge = t.count[3:0] == 0 && pitch == 32'(t.count);
    wire [47:0] last_byte = 48'(t.addr) + (48'(t.rows)-1)*48'(pitch) + 48'(t.count)-1;
    wire invalid = t.count == 0 || t.rows == 0 || |{t.addr[3:0],t.stride[3:0],last_byte[47:32]} ||
                   total + 32'(t.offset) > VSP_DEPTH;

    logic busy, fault, sync_q;
    logic [2:0] push_mask;
    logic [9:0] commands, responses, length, remain, allowed;
    logic [31:0] addr, stride;
    logic [15:0] tail;
    logic [1:0] bank;
    vsp_addr_t ptr;
    wire run = !reset && !abort && !fault;
    assign cmd_ready = run && !busy;
    assign store_req.cmd = '{valid:run && busy && !sync_q && commands != 0,
                             addr:addr, beats:16'(length)};
    wire send = store_req.cmd.valid && store_rsp.cmd_ready;
    wire done = busy && (sync_q || (store_rsp.done && responses == 1));

    // allowed 计入已握手命令的未读字。读返回与尾掩码一起进入弹性缓冲。
    logic [1:0] rd_pipe, last_pipe;
    wire [2:0] space;
    wire buffered;
    wire read_en = run && busy && !sync_q && allowed != 0 &&
                   space > (3'(rd_pipe[0])+3'(rd_pipe[1]));
    assign vsp_rd = '{en:read_en, bank:bank, addr:ptr};
    q1_prim_fifo #(.WIDTH(145), .DEPTH(4)) u_elastic (
        .clock, .reset(reset || abort), .in_valid(rd_pipe[1]), .in_ready(),
        .in_data({last_pipe[1], last_pipe[1] ? tail : 16'hffff, vsp_data}),
        .out_valid(buffered), .out_ready(store_rsp.data_ready && run),
        .out_data({store_req.last,store_req.strb,store_req.data}), .free_count(space));
    assign store_req.data_valid = buffered && run;
    wire transfer = store_req.data_valid && store_rsp.data_ready;
    assign status = '{busy:busy, fault:fault, retire:done && run, push_mask:push_mask,
        active:transfer, wait_dma:busy && !sync_q && !done && !transfer &&
        (buffered || (store_req.cmd.valid && !send) || (allowed == 0 && rd_pipe == 0 && !send))};

    always_ff @(posedge clock) begin
        rd_pipe <= {rd_pipe[0],read_en};
        last_pipe <= {last_pipe[0],remain == 1};
        if (reset || abort) begin
            if (reset) fault <= 0;
            busy <= 0;
            rd_pipe <= 0;
        end else if (cmd_ready && cmd_valid) begin
            if (cmd.opcode != OP_SYNC && (cmd.opcode != OP_STORE || invalid)) fault <= 1;
            else begin
                busy <= 1;
                sync_q <= cmd.opcode == OP_SYNC;
                push_mask <= cmd.push_mask;
                commands <= merge ? 1 : t.rows[9:0];
                responses <= merge ? 1 : t.rows[9:0];
                length <= merge ? total[9:0] : words[9:0];
                remain <= merge ? total[9:0] : words[9:0];
                addr <= t.addr;
                stride <= pitch;
                ptr <= vsp_addr_t'(t.offset);
                bank <= t.bank;
                allowed <= 0;
                tail <= t.count[3:0] == 0 ? '1 : (16'd1 << t.count[3:0])-1'b1;
            end
        end else if (busy) begin
            if (done) busy <= 0;
            if (store_rsp.done) responses <= responses - 1'b1;
            if (send) begin
                commands <= commands - 1'b1;
                addr <= addr + stride;
            end
            allowed <= allowed + (send ? length : 10'd0) - 10'(read_en);
            if (read_en) begin
                ptr <= ptr + 1'b1;
                remain <= remain == 1 ? length : remain-1'b1;
            end
        end
    end
endmodule

`default_nettype wire
