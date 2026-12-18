`default_nettype none

/*
============================================================================
q1_load_engine (Q1-NPU v4 外部数据加载引擎：Cmd-Gen / Data-Recv 解耦搬运)
----------------------------------------------------------------------------
模块职责与设计边界：
- 执行 OP_LOAD 与 OP_SYNC 指令，专注将外部内存中的权重码字/权重缩放、激活、
  VSP 数据及 PWL 查找表按 16 B 线速搬运至片上 1RW SRAM（无齿轮箱移位）。
- 采用 Cmd-Gen / Data-Recv 解耦流水（内部元数据 FIFO 深度 META_DEPTH，默认 8）：
  - 前端按 2D 行生成 128-bit 读命令，连续行自动合并；当元数据 FIFO 有余量时，
    允许在当前指令尚未返回完毕前跨指令预发后续 OP_LOAD 的读命令；
  - 后端按序消费返回数据与元数据（目标体/Bank、子格式、指令末标记与 push_mask）；
  - 遇 OP_SYNC 时须等全部旧读命令返回且本地写入完全落定后再退休，杜绝乱序冒险。
- 四类目标写通路（片上写口无反压，单拍匹配 128-bit DMA 线速）：
  - Wgt (wgt_wr)：fmt=0 直通写 16 B 码字（按列 0..3 条带化入 Data SRAM，
    0..511）；fmt=1 直通写 16 B 缩放字（每拍 2 组 4 列 scale 入 Scale SRAM，
    0..63）；fmt=2 流式解包紧凑 TQ1（每 K64 占 13 B = 12×5 + 1×4 自然小端
    Base-3，每 13 拍输入无反压吐出 16 拍 2b/trit，偶发双列同写）；
  - Act (act_wr)：Q8_G128/G64 统一按 144 B 超块直通（第 0 拍写 33-bit scale
    并置 dequant_en，后 8 拍写 128-bit 数据）；裸 INT8 按 8 拍写数据并清
    dequant_en；
  - VSP (vsp_wr) / PWL_LUT (pwl_wr)：16 B 原样直通写入。
- 退休、异常与中止契约：
  - status.retire 必须与该指令最后一笔本地 SRAM 写使能同拍拉高；
  - 非法目标/格式、零尺寸、未对齐 dram_addr/stride 或片上地址越界置位
    status.fault（持平至复位）；
  - abort 当拍立即撤销全部片上写使能（wgt/act/vsp/pwl）、load_req.cmd.valid、
    status.retire 与 cmd_ready。
============================================================================
*/
module q1_load_engine import q1_pkg::*; #(
    parameter int unsigned META_DEPTH = 8
) (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    output wire rd_req_t        load_req,
    input  wire rd_rsp_t        load_rsp,
    output wire wgt_wr_t        wgt_wr,
    output wire act_wr_t        act_wr,
    output wire vsp_wr_t        vsp_wr,
    output wire pwl_wr_t        pwl_wr
);
    typedef struct packed {
        load_target_e target;
        logic [1:0]   bank;
        logic [1:0]   fmt;      // LD_WGT: 0=data, 1=scale, 2=tq1_packed; LD_ACT: 0=raw, 1/2=quant
        logic [9:0]   base;
        logic [9:0]   words;    // 本条 DMA 命令期望写出的输出字数（LD_WGT fmt=2 尾字节裁剪）
        logic         final_cmd;
        logic [2:0]   push_mask;
    } meta_t;

    // 自然小端 Base-3 译码：byte = d0 + 3*d1 + 9*d2 + 27*d3 [+ 81*d4]，
    // 编码与 q1_weight_decode 一致（00=0, 01=+1, 10=-1），越界值安全归零。
    function automatic logic [7:0] decode_trits4(input logic [7:0] b);
        logic [6:0] x;
        logic [4:0] q1;
        logic [3:0] q2;
        logic [1:0] d0, d1, d2, d3;
        if (b >= 8'd81) return 8'd0;
        x  = b[6:0];
        q1 = 5'((13'(x) * 13'd43) >> 7);
        d0 = 2'(x - 7'(q1) * 7'd3);
        q2 = 4'((9'(q1) * 9'd11) >> 5);
        d1 = 2'(q1 - 5'(q2) * 5'd3);
        d3 = (q2 >= 4'd6) ? 2'd2 : (q2 >= 4'd3) ? 2'd1 : 2'd0;
        d2 = 2'(q2 - 4'(d3) * 4'd3);
        return {d3, d2, d1, d0};
    endfunction

    function automatic logic [9:0] decode_trits5(input logic [7:0] b);
        logic [6:0] q0;
        logic [1:0] d0;
        if (b >= 8'd243) return 10'd0;
        q0 = 7'((16'(b) * 16'd171) >> 9);
        d0 = 2'(b - 8'(q0) * 8'd3);
        return {decode_trits4({1'b0, q0}), d0};
    endfunction

    function automatic beat_t decode_k64_13b(input logic [12:0][7:0] raw);
        beat_t out;
        for (int i = 0; i < 12; i++)
            out[10*i +: 10] = decode_trits5(raw[i]);
        out[127:120] = decode_trits4(raw[12]);
        return out;
    endfunction

    wire transfer_t t = transfer_t'(cmd.payload);
    wire [31:0] elements = 32'(t.rows) * 32'(t.count);
    logic [31:0] row_beats;
    logic invalid;
    always_comb begin
        row_beats = 32'(t.count);
        invalid = 0;
        case (t.target)
            LD_WGT: begin
                if (t.fmt == 2'd2)
                    row_beats = (32'(t.count) * 32'd13 + 32'd15) >> 4;
                invalid = t.bank[1] || t.fmt == 2'd3 ||
                          (t.fmt == 2'd1 ? (elements > 64  || 32'(t.offset)+elements > 64)
                                         : (elements > 512 || 32'(t.offset)+elements > 512));
            end
            LD_ACT: begin
                row_beats = 32'(t.count) * (t.fmt == 0 ? 8 : 9);
                invalid = t.bank[1] || t.fmt == 3 || elements > 128 ||
                          32'(t.offset)+elements > 128;
            end
            LD_VSP: invalid = t.fmt != 0 || elements > VSP_DEPTH ||
                              32'(t.offset)+elements > VSP_DEPTH;
            LD_PWL: invalid = t.bank != 0 || t.fmt != 0 || elements > 256 ||
                              32'(t.offset)+elements > 256;
        endcase
    end
    wire [31:0] row_bytes = row_beats << 4;
    wire [31:0] eff_stride = (t.stride == 0) ? row_bytes : t.stride;
    wire contiguous = t.stride == 0 || t.stride == row_bytes;
    wire tq1_unaligned_row = (t.target == LD_WGT) && (t.fmt == 2'd2) && (t.count[3:0] != 4'd0);
    wire merge_rows = contiguous && !tq1_unaligned_row;
    wire [47:0] last_byte = 48'(t.addr) + (48'(t.rows)-1) *
        48'(eff_stride) + 48'(row_bytes) - 1;
    wire bad_load = invalid || t.rows == 0 || t.count == 0 ||
                    |{t.addr[3:0],t.stride[3:0],last_byte[47:32]};

    logic fault, generating, barrier;
    logic [9:0] rows_left, row_step;
    logic [31:0] addr, stride;
    logic [15:0] beats;
    meta_t desc;
    wire meta_t head;
    wire space, queued;
    wire run = !abort && !reset && !fault;
    assign cmd_ready = run && !barrier && !generating;
    wire accept = cmd_ready && cmd_valid;
    assign load_req.cmd = '{valid:run && generating && space, addr:addr, beats:beats};
    wire send = load_req.cmd.valid && load_rsp.cmd_ready;
    assign load_req.data_ready = run && queued;
    wire take = load_req.data_ready && load_rsp.data_valid;
    wire pop = take && load_rsp.last;
    q1_prim_fifo #(.WIDTH($bits(meta_t)), .DEPTH(META_DEPTH)) u_meta (
        .clock, .reset(reset || abort), .in_valid(send), .in_ready(space), .in_data(desc),
        .out_valid(queued), .out_ready(pop), .out_data(head), .free_count());

    always_ff @(posedge clock) begin
        if (reset || abort) begin
            if (reset) fault <= 0;
            generating <= 0;
            barrier <= 0;
        end else if (accept) begin
            desc.push_mask <= cmd.push_mask;
            if (cmd.opcode == OP_SYNC) barrier <= 1;
            else if (cmd.opcode != OP_LOAD || bad_load) fault <= 1;
            else begin
                generating <= 1;
                desc.target <= t.target;
                desc.bank <= t.bank;
                desc.fmt <= t.fmt;
                desc.base <= t.offset;
                desc.words <= merge_rows ? elements[9:0] : t.count[9:0];
                desc.final_cmd <= merge_rows || t.rows == 1;
                row_step <= t.count[9:0];
                rows_left <= t.rows[9:0];
                addr <= t.addr;
                stride <= eff_stride;
                beats <= merge_rows ? row_beats[15:0] * t.rows : row_beats[15:0];
            end
        end else if (send) begin
            generating <= !desc.final_cmd;
            desc.final_cmd <= rows_left == 2;
            desc.base <= desc.base + row_step;
            rows_left <= rows_left - 1'b1;
            addr <= addr + stride;
        end else if (!queued) barrier <= 0;
    end

    logic [3:0] phase, rem_cnt;
    logic [11:0][7:0] rem_bytes;
    logic [9:0] index_q, words_left_q;
    logic first;
    wire [9:0] index = first ? head.base : index_q;
    wire [9:0] words_left = first ? head.words : words_left_q;
    wire act_quant = head.fmt != 2'd0;
    wire [3:0] slice = phase - 4'(act_quant);
    wire block_end = phase == (act_quant ? 4'd8 : 4'd7);
    wire w_en = take && head.target == LD_WGT;
    wire a_en = take && head.target == LD_ACT;
    wire w_tq1 = head.fmt == 2'd2;

    logic [27:0][7:0] tq1_buf;
    always_comb begin
        for (int k = 0; k < 12; k++)
            tq1_buf[k] = (5'(k) < {1'b0, rem_cnt}) ? rem_bytes[k]
                                                   : load_rsp.data[8*(4'(5'(k) - {1'b0, rem_cnt})) +: 8];
        for (int k = 12; k < 28; k++)
            tq1_buf[k] = (5'(k) < {1'b0, rem_cnt} + 5'd16) ? load_rsp.data[8*(4'(5'(k) - {1'b0, rem_cnt})) +: 8]
                                                           : 8'd0;
    end
    wire [4:0]  tq1_total = {1'b0, rem_cnt} + 5'd16;
    wire        tq1_have2 = tq1_total >= 5'd26;
    wire        tq1_emit1 = words_left != 10'd0;
    wire        tq1_emit2 = tq1_have2 && (words_left >= 10'd2);
    wire [9:0]  index1 = index + 10'd1;
    wire beat_t tq1_word0 = decode_k64_13b(tq1_buf[12:0]);
    wire beat_t tq1_word1 = decode_k64_13b(tq1_buf[25:13]);
    wire [4:0]  tq1_consume = tq1_have2 ? 5'd26 : 5'd13;
    wire [3:0]  tq1_next_rem = 4'(tq1_total - tq1_consume);

    assign wgt_wr = '{
        bank:       head.bank[0],
        data_en:    w_en && ((head.fmt == 2'd0) || (w_tq1 && tq1_emit1)),
        col:        index[1:0],
        data_addr:  index[8:2],
        data:       w_tq1 ? tq1_word0 : load_rsp.data,
        data_en1:   w_en && w_tq1 && tq1_emit2,
        col1:       index1[1:0],
        data_addr1: index1[8:2],
        data1:      tq1_word1,
        scale_en:   w_en && (head.fmt == 2'd1),
        scale_addr: index[5:0],
        scale_data: load_rsp.data
    };
    assign act_wr = '{bank:head.bank[0], data_en:a_en && (!act_quant || phase != 0),
        data_addr:{index[6:0],slice[2:0]}, data:load_rsp.data, scale_en:a_en && phase == 0,
        scale_addr:index[6:0], meta:{act_quant, act_quant ? load_rsp.data[31:0] : 32'd0}};
    assign vsp_wr = '{en:take && head.target == LD_VSP, bank:head.bank,
                      addr:vsp_addr_t'(index), data:load_rsp.data};
    assign pwl_wr = '{en:take && head.target == LD_PWL, addr:index[7:0], data:load_rsp.data};
    always_ff @(posedge clock) begin
        if (reset || abort || pop) begin
            phase <= 0;
            rem_cnt <= 0;
            first <= 1;
        end else if (take) begin
            first <= 0;
            if (head.target == LD_ACT) begin
                phase <= block_end ? 0 : phase+1'b1;
                index_q <= index + 10'(block_end);
            end else if (head.target == LD_WGT && w_tq1) begin
                index_q <= index + (tq1_emit2 ? 10'd2 : 10'd1);
                words_left_q <= words_left - (tq1_emit2 ? 10'd2 : 10'd1);
                rem_cnt <= tq1_next_rem;
                if (tq1_have2) begin
                    rem_bytes[0] <= tq1_buf[26];
                    rem_bytes[1] <= tq1_buf[27];
                end else begin
                    for (int i = 0; i < 12; i++) rem_bytes[i] <= tq1_buf[13 + i];
                end
            end else index_q <= index + 1'b1;
        end
    end
    assign status = '{busy:generating || queued || barrier,
        retire:run && ((pop && head.final_cmd) || (barrier && !queued)),
        push_mask:queued ? head.push_mask : desc.push_mask, fault:fault,
        active:take, wait_dma:run && (queued || generating) && !take};
endmodule

`default_nettype wire
