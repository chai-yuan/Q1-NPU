`default_nettype none

/*
============================================================================
q1_vpu_lsu (Q1-NPU v4 向量访存、双行解交错与 BF16/Q8 量化打包单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 承担 VPU 对片上 Acc / VSP / Act 三类存储的读写、格式转换与量化打包，经由
  单路 req_valid/req_ready 接收微访存请求（单发射 VPU 仅需单路 vsp_rd/vsp_data）。
- 合法 (target, op) 访问矩阵（越界或非法组合由上游引擎拦截报 fault）：
  - VM_ACC：仅支持 VLD_DATA（按 req.addr[8:0] = {acc_addr[7:0], pair_sel}
    读取对齐宏对，固定 2 拍返回 wb_valid/wb_reg/wb_data）；
  - VM_ACT：仅支持 VST_Q8 与 VST_SCALE（scale_addr = req.addr[9:3]）；
  - VM_VSP：支持 VLD_DATA（8×BF16 转 uFP24，固定 2 拍返回）、VST_BF16、
    VST_Q8 与 VST_SCALE。
- 写回转换、打包与双行解交错（dual_row）：
  - 常规模式（dual_row == 0）：VST_BF16 将 8 路 uFP24 转为 8×BF16 整字写 VSP；
    VST_Q8 将已乘量化倍率的 8 路输入舍入饱和至 [-127,+127]，先低后高 2 次握手
    凑齐 16 B 写入同一目的字（仅保留一个未拼完半字）；
  - 双行模式（dual_row == 1，用于 Prefill 从 Acc 读出 [行0四列, 行1四列] 恢复
    标准行主序）：利用内部双行拼包缓存，VST_BF16 每 2 拍凑齐两行各 8×BF16、
    VST_Q8 每 4 拍凑齐两行各 16×INT8，随后连续两拍分别写入 req.addr（行 0）
    与 req.addr + row1_stride（行 1），零额外微指令保持满速 8 路吞吐；
  - VST_SCALE 独立提交单行头部（Act Scale 字或 VSP 16 B 预留头字）：G128 用
    scales[0]，G64 同时提交 scales[1:0]；数据与 scale 可分时提交。
- 排空与中止：不得跨 HALT 遗留未拼完半字或双行打包残态；idle 表示无在途读返回、
  待写回或未拼完缓存；abort 当拍立即撤销全部读写使能并丢弃残留缓存。
============================================================================
*/
module q1_vpu_lsu import q1_pkg::*; (
    input  wire                clock,
    input  wire                reset,
    input  wire                abort,
    input  wire                dual_row,
    input  wire [9:0]          row1_stride,
    input  wire                req_valid,
    output wire                req_ready,
    input  wire vmem_req_t     req,
    input  wire vec_t          store_data,
    input  wire bf16_t   [1:0] scales,
    output wire                wb_valid,
    output wire [1:0]          wb_reg,
    output wire vec_t          wb_data,
    output wire                idle,

    output wire acc_rd_t       acc_rd,
    input  wire vec_t          acc_data,
    output wire vsp_rd_t       vsp_rd,
    input  wire beat_t         vsp_data,
    output wire vsp_wr_t       vsp_wr,
    output wire act_wr_t       act_wr
);
    logic rd0, rd1;
    logic [1:0] reg0, reg1;
    logic acc0, acc1;
    logic [1:0] count;
    logic pending;
    beat_t low_row, high_row;
    vmem_req_t second;
    wire run = !abort && !reset;
    wire accept = req_valid && req_ready;
    wire load = req.op == VLD_DATA;
    wire packing = req.op == VST_Q8 || (dual_row && req.op == VST_BF16);
    wire complete = !packing || (dual_row && req.op == VST_Q8 ? count == 3 : count == 1);
    // 第二行写口占用时，仍可接收下组的首片，或访问其他 Bank。
    assign req_ready = run && (!pending || !complete ||
                       (load && (req.target != second.target || req.bank != second.bank)));
    assign acc_rd = '{en:accept && req.target == VM_ACC && req.op == VLD_DATA,
                      bank:req.bank[0], pair_sel:req.addr[0], addr:req.addr[8:1]};
    assign vsp_rd = '{en:accept && req.target == VM_VSP && req.op == VLD_DATA,
                      bank:req.bank, addr:req.addr[$bits(vsp_addr_t)-1:0]};
    assign wb_valid = rd1 && run;
    assign wb_reg = reg1;
    assign wb_data = acc1 ? acc_data : unpack_bf16(vsp_data);
    assign idle = !rd0 && !rd1 && count == 0 && !pending;

    function automatic vec_t unpack_bf16(input beat_t x);
        vec_t r;
        for (int i = 0; i < 8; i++) r[i] = from_bf16(x[i*16 +: 16]);
        return r;
    endfunction
    function automatic beat_t pack_bf16(input vec_t x);
        beat_t r;
        for (int i = 0; i < 8; i++) r[i*16 +: 16] =
            {x[i][23],x[i][22:15],x[i][14:8]};
        return r;
    endfunction
    function automatic logic [63:0] pack_q8(input vec_t x);
        logic [63:0] r;
        for (int i = 0; i < 8; i++) r[i*8 +: 8] = fp_quant(x[i]);
        return r;
    endfunction
    wire [63:0] bytes_q8 = pack_q8(store_data);
    wire beat_t words_bf = pack_bf16(store_data);
    beat_t row0, row1;
    always_comb begin
        row0 = low_row;
        row1 = high_row;
        if (dual_row && req.op == VST_Q8) begin
            row0[32*count +: 32] = bytes_q8[31:0];
            row1[32*count +: 32] = bytes_q8[63:32];
        end else if (dual_row) begin
            row0[64*count[0] +: 64] = words_bf[63:0];
            row1[64*count[0] +: 64] = words_bf[127:64];
        end else row0[64*count[0] +: 64] = bytes_q8;
    end
    wire write = run && (pending || (accept && !load && complete));
    wire vmem_req_t dst = pending ? second : req;
    wire beat_t data = pending ? high_row : req.op == VST_SCALE ? {96'd0,scales} :
                       packing ? row0 : words_bf;
    assign vsp_wr = '{en:write && dst.target == VM_VSP, bank:dst.bank,
                      addr:vsp_addr_t'(dst.addr), data:data};
    assign act_wr = '{bank:dst.bank[0], data_en:write && dst.target == VM_ACT && dst.op == VST_Q8,
                      data_addr:dst.addr, data:data,
                      scale_en:write && dst.target == VM_ACT && dst.op == VST_SCALE,
                      scale_addr:dst.addr[9:3], meta:{1'b1,scales}};
    always_ff @(posedge clock) begin
        if (reset || abort) begin
            rd0 <= 0;
            rd1 <= 0;
            count <= 0;
            pending <= 0;
        end else begin
            rd1 <= rd0;
            rd0 <= accept && load;
            acc0 <= req.target == VM_ACC;
            acc1 <= acc0;
            reg0 <= req.reg_id;
            reg1 <= reg0;
            pending <= 0;
            if (accept && packing) begin
                low_row <= row0;
                high_row <= row1;
                count <= complete ? 0 : count+1'b1;
                if (dual_row && complete) begin
                    pending <= 1;
                    second <= req;
                    second.addr <= req.addr + row1_stride;
                end
            end
        end
    end
endmodule

`default_nettype wire
