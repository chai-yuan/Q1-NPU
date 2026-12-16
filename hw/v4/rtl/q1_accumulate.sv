`default_nettype none

/*
============================================================================
q1_accumulate (Q1-NPU v4 发射前资源预约、16 路 uFP24 累加与 Acc 读改写单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 负责阵列发射前的确定性资源预约与后端 Acc 读改写，替代出口宽结果 FIFO：
  - reserve_valid/reserve_ready 握手与归约首拍同拍，接收目标 tag 与总拍数
    steps (1..6)；要求 reserve_ready 不组合依赖 reserve_valid；
  - 依据阵列固定延迟与加法器流水级数，预先检查在途 {bank, addr, mask} RAW
    冒险、产品返回时隙（split32 占 2 拍，天然为 steps=1 && split32=1 的
    Q1/TQ1+G32 留出 1 拍防撞车间隔）、16 路加法器与 1RW Acc 端口时隙，任一
    冲突均在首拍前拉低 reserve_ready 推迟发射。
- 后端累加与写回（product 按预约顺序到达，无出口反压）：
  - 共享 16 路 uFP24 加法器：split32==1 时先合并相邻两拍部分和 (p_lo + p_hi)，
    再按 tag.accum 决定覆盖写或与 2 拍读回的 comp_data 相加写回（保障 W2+G32
    与 Q4/FP4/W8 全速无气泡）；
  - Prefill 2D 按 tag.mask 写回对应行宏；Decode 1D（tag.decode_1d==1）将阵列
    第 0 行送往 tag.mask 指定的单一物理宏并仅更新该宏。
- 状态与中止：idle 覆盖从首笔预约生效直至最后一笔 Acc 实际写回完成的整个区间；
  abort 当拍禁止发起新预约与 Acc 写使能，并丢弃在途未写回数据。
============================================================================
*/
module q1_accumulate import q1_pkg::*; (
    input  wire            clock,
    input  wire            reset,
    input  wire            abort,
    input  wire            reserve_valid,
    output wire            reserve_ready,
    input  wire acc_tag_t  tag,
    input  wire [2:0]      steps,
    input  wire            product_valid,
    input  wire            product_last,
    input  wire tile_t     product,

    output wire acc_port_t comp_port,
    input  wire tile_t     comp_data,
    output wire            idle
);
    // T 为最后一个 product 拍。T 合并 G32，T+3 读，T+5 加旧值，T+8 写。
    // 日历下标为距写回的拍数。两次加法、读写均间隔 5，兼容 II=2、3、6。
    localparam int SLOTS = DOT_LATENCY + 6 + 8;
    logic [SLOTS-1:0] valid;
    acc_tag_t [SLOTS-1:0] tags;
    wire [4:0] finish = 5'(DOT_LATENCY+7) + 5'(steps) + 5'(tag.split32);
    logic conflict;
    always_comb begin
        conflict = 0;
        for (int i = 0; i < SLOTS; i++) begin
            if (valid[i]) begin
                // 同写回槽、连续产品、共享加法器或读写端口重叠。
                if (i == int'(finish) ||
                    (tag.split32 && i+1 == int'(finish)) ||
                    (tags[i].split32 && i == int'(finish)+1) ||
                    ((tag.split32 || tag.accum) && i+5 == int'(finish)) ||
                    ((tags[i].split32 || tags[i].accum) && i == int'(finish)+5)) conflict = 1;
                if (tags[i].addr == tag.addr && tags[i].bank == tag.bank &&
                    |(tags[i].mask & tag.mask) &&
                    (i >= int'(finish) || (tag.accum && i+5 >= int'(finish)))) conflict = 1;
            end
        end
    end
    assign reserve_ready = !abort && !reset && !conflict && steps >= 1 && steps <= 6;
    assign idle = !(|valid);
    always_ff @(posedge clock) begin
        valid <= valid >> 1;
        for (int i = 0; i < SLOTS-1; i++) tags[i] <= tags[i+1];
        if (reserve_valid && reserve_ready) begin
            valid[finish-1'b1] <= 1;
            tags[finish-1'b1] <= tag;
        end
        if (reset || abort) valid <= 0;
    end

    tile_t low, added;
    tile_t [2:0] bypass;
    wire merge = valid[8] && tags[8].split32;
    wire rd = valid[5] && tags[5].accum;
    wire wr = valid[0];
    tile_t subtotal, delayed;
    always_ff @(posedge clock) begin
        if (product_valid && !product_last) low <= product;
        bypass <= {bypass[1:0],product};
        delayed <= tags[5].split32 ? added : bypass[2];
        subtotal <= delayed;
    end
    for (genvar r = 0; r < 4; r++) begin : g_row
        for (genvar c = 0; c < 4; c++) begin : g_col
            aligned_t align_q;
            sum_t sum_q;
            wire ufp24_t new_value = tags[3].decode_1d ? subtotal[0][c] : subtotal[r][c];
            always_ff @(posedge clock) begin
                align_q <= fp_align(merge ? low[r][c] : new_value,
                                    merge ? product[r][c] : tags[3].accum ? comp_data[r][c] : 0);
                sum_q <= fp_sum(align_q);
                added[r][c] <= fp_normal(sum_q);
            end
        end
    end
    wire acc_tag_t port_tag = wr ? tags[0] : tags[5];
    assign comp_port = '{bank:port_tag.bank, addr:port_tag.addr, data:added,
        en:!reset && !abort && (wr || rd) ? port_tag.mask : 4'b0,
        we:wr && !abort && !reset};
endmodule

`default_nettype wire
