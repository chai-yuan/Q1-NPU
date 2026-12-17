`default_nettype none

/*
============================================================================
q1_accumulate (Q1-NPU v4 发射前资源预约、16 路 uFP24 累加与 Acc 读改写单元)
----------------------------------------------------------------------------
模块职责与设计边界：
- 负责阵列发射前的确定性资源预约与后端 Acc 读改写，彻底移除 split32 合并级与
  多拍旁路缓存：
  - reserve_valid/reserve_ready 握手与归约首拍同拍，接收目标 tag 与总拍数
    steps (1..6)；要求 reserve_ready 不组合依赖 reserve_valid；
  - 提前 2 拍（T-2）发起 Acc 读使能，使 2 拍延迟返回的 comp_data 与阵列产品
    product 在 T 拍精确对齐，随后经 3 级 uFP24 加法器于 T+3 写回 Acc；
  - 读（槽 5）与写（槽 0）固定间隔 5 拍，天然无冲突兼容 II=2 / 3 / 6 全速流水，
    并自动为 RAW 冒险及 steps=1 情形节流保序。
- 后端累加与写回（无出口反压）：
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
    input  wire tile_t     product,

    output wire acc_port_t comp_port,
    input  wire tile_t     comp_data,
    output wire            idle
);
    // T 为 product 到达拍（steps + DOT_LATENCY - 1）。
    // T-2 读 Acc（槽 5），T 对齐相加（槽 3），T+3 写 Acc（槽 0）。读写间隔 5，兼容 II=2、3、6。
    localparam int SLOTS = DOT_LATENCY + 6 + 3;
    logic [SLOTS-1:0] valid;
    acc_tag_t [SLOTS-1:0] tags;
    wire [3:0] finish = 4'(DOT_LATENCY + 2) + 4'(steps);
    logic conflict;
    always_comb begin
        conflict = 0;
        for (int i = 0; i < SLOTS; i++) begin
            if (valid[i]) begin
                // 同写回/加法槽，或 1RW Acc 读写端口冲突。
                if (i == int'(finish) ||
                    (tag.accum && i + 5 == int'(finish)) ||
                    (tags[i].accum && i == int'(finish) + 5)) conflict = 1;
                if (tags[i].addr == tag.addr && tags[i].bank == tag.bank &&
                    |(tags[i].mask & tag.mask) &&
                    (i >= int'(finish) || (tag.accum && i + 5 >= int'(finish)))) conflict = 1;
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

    tile_t added;
    wire rd = valid[5] && tags[5].accum;
    wire wr = valid[0];
    for (genvar r = 0; r < 4; r++) begin : g_row
        for (genvar c = 0; c < 4; c++) begin : g_col
            aligned_t align_q;
            sum_t sum_q;
            wire ufp24_t new_value = tags[3].decode_1d ? product[0][c] : product[r][c];
            always_ff @(posedge clock) begin
                align_q <= fp_align(new_value, tags[3].accum ? comp_data[r][c] : 0);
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
