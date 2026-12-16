`default_nettype none

/*
============================================================================
q1_load_engine (Q1-NPU v4 外部数据加载引擎：Cmd-Gen / Data-Recv 解耦搬运)
----------------------------------------------------------------------------
模块职责与设计边界：
- 执行 OP_LOAD 与 OP_SYNC 指令，彻底剥离 BF16 动态量化逻辑，专注将外部内存
  中的权重、激活、VSP 数据及 PWL 查找表搬运至片上 1RW SRAM。
- 采用 Cmd-Gen / Data-Recv 解耦流水（内部元数据 FIFO 深度 META_DEPTH，默认 8）：
  - 前端按 2D 行生成 128-bit 读命令，连续行自动合并；当元数据 FIFO 有余量时，
    允许在当前指令尚未返回完毕前跨指令预发后续 OP_LOAD 的读命令；
  - 后端按序消费返回数据与元数据（目标体/Bank、行边界、指令末标记与 push_mask）；
  - 遇 OP_SYNC 时须等全部旧读命令返回且本地写入完全落定后再退休，杜绝乱序冒险。
- 四类目标写通路（片上写口无反压，单拍匹配 128-bit DMA 线速）：
  - Wgt (wgt_wr)：9 拍 16 B -> 8 个 18 B 权重原子齿轮箱，按列条带化写入，逐行
    丢弃 16 B 对齐填充；
  - Act (act_wr)：Q8_G128/G32 统一按 144 B 超块直通（第 0 拍写 65-bit scale 并
    置 dequant_en，后 8 拍写 128-bit 数据）；裸 INT8 按 8 拍写数据并清 dequant_en；
  - VSP (vsp_wr) / PWL_LUT (pwl_wr)：16 B 原样直通写入（首层 BF16 输入送 VSP
    交由 VPU 量化；PWL_LUT 经本引擎直接装填至 VPU）。
- 退休、异常与中止契约：
  - status.retire 必须与该指令最后一笔本地 SRAM 写使能同拍（或晚 1 拍，若写口
    存在流水寄存则随之对齐）拉高，绝不能以读命令被接收或早于写使能的拍为准；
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
        logic [1:0] bank;
        logic quant;
        logic [9:0] base;
        logic [10:0] row_beats;
        logic final_cmd;
        logic [2:0] push_mask;
    } meta_t;

    wire transfer_t t = transfer_t'(cmd.payload);
    wire [31:0] elements = 32'(t.rows) * 32'(t.count);
    logic [31:0] row_beats;
    logic invalid;
    always_comb begin
        row_beats = 32'(t.count);
        invalid = 0;
        case (t.target)
            LD_WGT: begin
                row_beats = (32'(t.count)*9 + 7) >> 3;
                invalid = t.bank[1] || t.fmt != 0 || elements > 512 ||
                          32'(t.offset)+elements > 512;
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
    wire contiguous = t.stride == 0 || t.stride == row_bytes;
    wire [47:0] last_byte = 48'(t.addr) + (48'(t.rows)-1) *
        48'(contiguous ? row_bytes : t.stride) + 48'(row_bytes) - 1;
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
                desc.quant <= t.fmt != 0;
                desc.base <= t.offset;
                desc.row_beats <= row_beats[10:0];
                desc.final_cmd <= contiguous || t.rows == 1;
                row_step <= t.count[9:0];
                rows_left <= t.rows[9:0];
                addr <= t.addr;
                stride <= t.stride;
                beats <= contiguous ? row_beats[15:0] * t.rows : row_beats[15:0];
            end
        end else if (send) begin
            generating <= !desc.final_cmd;
            desc.final_cmd <= rows_left == 2;
            desc.base <= desc.base + row_step;
            rows_left <= rows_left - 1'b1;
            addr <= addr + stride;
        end else if (!queued) barrier <= 0;
    end

    // phase=0 收满 128b，随后每拍消耗 16b 余量。填充只在行尾丢弃。
    logic [3:0] phase;
    logic [10:0] row_pos;
    logic [9:0] index_q;
    logic first;
    logic [127:0] carry;
    wire [9:0] index = first ? head.base : index_q;
    wire [255:0] joined = {load_rsp.data,carry};
    wire [7:0] shift = (8'(phase)-1) << 4;
    wire [3:0] slice = phase - 4'(head.quant);
    wire block_end = phase == (head.quant ? 8 : 7);
    wire row_end = row_pos+1'b1 == head.row_beats;
    wire w_en = take && head.target == LD_WGT && phase != 0;
    wire a_en = take && head.target == LD_ACT;
    assign wgt_wr = '{en:w_en, bank:head.bank[0], col:index[1:0], addr:index[8:2],
                      data:144'(joined >> shift)};
    assign act_wr = '{bank:head.bank[0], data_en:a_en && (!head.quant || phase != 0),
        data_addr:{index[6:0],slice[2:0]}, data:load_rsp.data, scale_en:a_en && phase == 0,
        scale_addr:index[6:0], meta:{head.quant,head.quant ? load_rsp.data[63:0] : 64'd0}};
    assign vsp_wr = '{en:take && head.target == LD_VSP, bank:head.bank,
                      addr:vsp_addr_t'(index), data:load_rsp.data};
    assign pwl_wr = '{en:take && head.target == LD_PWL, addr:index[7:0], data:load_rsp.data};
    always_ff @(posedge clock) begin
        if (reset || abort || pop) begin
            phase <= 0;
            row_pos <= 0;
            first <= 1;
        end else if (take) begin
            first <= 0;
            row_pos <= row_end ? 0 : row_pos+1'b1;
            case (head.target)
                LD_WGT: begin
                    carry <= load_rsp.data;
                    phase <= row_end || phase == 8 ? 0 : phase+1'b1;
                    index_q <= index + 10'(w_en);
                end
                LD_ACT: begin
                    phase <= block_end ? 0 : phase+1'b1;
                    index_q <= index + 10'(block_end);
                end
                default: index_q <= index+1'b1;
            endcase
        end
    end
    assign status = '{busy:generating || queued || barrier,
        retire:run && ((pop && head.final_cmd) || (barrier && !queued)),
        push_mask:queued ? head.push_mask : desc.push_mask, fault:fault,
        active:take, wait_dma:run && (queued || generating) && !take};
endmodule

`default_nettype wire
