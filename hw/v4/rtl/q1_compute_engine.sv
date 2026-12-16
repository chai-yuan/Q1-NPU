`default_nettype none

/*
============================================================================
q1_compute_engine (Q1-NPU v4 多量化分块矩阵乘累加计算引擎顶层)
----------------------------------------------------------------------------
模块职责与设计边界：
- 顺序执行 OP_SET_CODEBOOK、OP_GEMM 与 OP_SYNC 指令；OP_SET_CODEBOOK 与
  OP_SYNC 须等待 q1_accumulate 排空全部在途写回后才更新码本或退休。
- 负责外层 K/M/N 循环调度、Act 4 行复用缓冲与 Wgt 4 列预取，按格式将 144b
  权重原子组装为每列 K64 窗口（weight_slice_t），并随 OP_GEMM 下发 scale_bf16
  以覆盖 W_Q1 / W_TQ1 / W_W2 / W_Q4 / W_FP4 / W_I8（含 KV-Cache A8）与
  Q8_G128 / Q8_G32 组合（Q1/TQ1 配 Q8_G32 按 steps=1, split32=1 降速兼容）。
- 输出排布与边界处理：
  - Prefill 2D 模式按 4 行 × 4 列推进，M 尾行经宏掩码屏蔽；
  - Decode 1D 模式仅用阵列第 0 行，按 acc_base_offset 与宏轮转放置四元组；
  - K 与 N 尾部由软件填充；跨 K 仅首块允许覆盖（accum=0），其余读加写。
- 发射前预约机制：每次归约首拍先与 q1_accumulate 完成资源预约（检测在途
  {bank,addr,mask} RAW、16 路加法器、产品返回时隙及 1RW Acc 端口冲突），
  握手通过后再向 q1_core_array 连续发出全部 step，全部写回落定后才退休。
- 状态与中止契约：
  - status.wait_dma 恒为 0；status.active 统计有效点积发射拍（step_valid）；
  - 非法格式/维度/码本轮数或 Acc 越界置位 status.fault（持平至复位）；
  - abort 当拍禁止新预约与 Acc 写回、清阵列流水有效位并抑制退休。

内部模块拓扑：
  wgt_rd/data + act_rd/data/meta
        |
        v
  +-----------------------------+     reserve / tag / steps
  |    q1_compute_engine FSM    +-----------------------------+
  |  (循环/预取/码本/窗口组装)   |                             |
  +--------------+--------------+                             v
                 | step / act / weight                 +---------------+
                 v                                     | q1_accumulate |
  +-----------------------------+   product (tile_t)   | (预约+16路加)  |<--> comp_port
  |        q1_core_array        +--------------------->|               |     comp_data
  | (4×weight_decode + 16×dot)  |                      +---------------+
  +-----------------------------+
============================================================================
*/
module q1_compute_engine import q1_pkg::*; (
    input  wire                 clock,
    input  wire                 reset,
    input  wire                 abort,
    input  wire                 cmd_valid,
    output wire                 cmd_ready,
    input  wire insn_t          cmd,
    output wire engine_status_t status,

    output wire wgt_rd_t        wgt_rd,
    input  wire wgt_row_t       wgt_data,
    output wire act_rd_t        act_rd,
    input  wire beat_t          act_data,
    input  wire act_scale_t     act_meta,
    output wire acc_port_t      comp_port,
    input  wire tile_t          comp_data
);
    typedef enum logic [1:0] {IDLE, RUN, DRAIN, CONFIGURE} state_e;
    state_e state;
    gemm_t cfg;
    codebook_t book, new_book;
    logic book_valid, fault;
    logic [2:0] push_mask;
    wire gemm_t incoming = gemm_t'(cmd.payload);
    wire [1:0] passes = cmd.payload[1:0];
    wire [95:0] lut = cmd.payload[117:22];
    wire bad_book = passes == 0 || |(lut[15:0] & lut[31:16]) ||
        (passes >= 2 && |(lut[47:32] & lut[63:48])) ||
        (passes == 3 && |(lut[79:64] & lut[95:80]));
    function automatic logic [3:0] atoms128(input weight_e fmt);
        case (fmt)
            W_Q1: return 1;
            W_TQ1, W_W2: return 2;
            W_Q4, W_FP4: return 4;
            default: return 8;
        endcase
    endfunction
    function automatic logic invalid_gemm(input gemm_t g);
        logic [31:0] nc, mc, a_end, w_end, c_end;
        nc = 32'(g.n) >> 2;
        mc = (32'(g.m)+3) >> 2;
        a_end = 32'(g.act_base) + (32'(g.m)-1)*32'(g.row_stride) + (32'(g.k)-1)*32'(g.k_stride);
        w_end = 32'(g.wgt_base) + nc*32'(g.k)*32'(atoms128(g.fmt));
        c_end = 32'(g.acc_base) + nc*mc;
        return g.fmt > W_I8 || g.m == 0 || g.k == 0 || g.n == 0 || |g.n[1:0] ||
            (g.decode_1d && g.m != 1) || a_end >= 128 || w_end > 128 ||
            c_end > (g.decode_1d ? 1024 : 256) ||
            ((g.fmt == W_W2 || g.fmt == W_Q4 || g.fmt == W_FP4) && !book_valid);
    endfunction
    wire run = state == RUN && !abort && !reset;
    wire binary_fmt = cfg.fmt == W_Q1 || cfg.fmt == W_TQ1;
    wire full_k = binary_fmt && !cfg.g32;
    wire split = cfg.g32 || cfg.fmt >= W_Q4;
    wire [2:0] steps = binary_fmt ? (full_k ? 3'd2 : 3'd1) :
                       cfg.fmt == W_I8 ? 3'd6 : {1'b0,book.passes};
    wire [2:0] atoms = cfg.fmt == W_Q1 ? 1 : full_k ? 2 : 3'(atoms128(cfg.fmt) >> 1);
    wire [7:0] cols = cfg.n[9:2];
    logic [7:0] k, m, n;
    logic half;
    logic [2:0] round_q;
    wire final_n = n+1'b1 == cols;
    wire final_m = 9'(m)+4 >= 9'(cfg.m);
    wire last_half = half || full_k;
    wire [3:0] row_mask = 4'hf >> (cfg.m-m < 4 ? 4-(cfg.m-m) : 0);
    wire [9:0] dest = cfg.acc_base + (10'(m[7:2])*10'(cols)) + 10'(n);
    wire acc_tag_t tag = '{bank:cfg.acc_bank, addr:cfg.decode_1d ? dest[9:2] : dest[7:0],
        mask:cfg.decode_1d ? 4'b1 << dest[1:0] : row_mask, decode_1d:cfg.decode_1d,
        accum:cfg.accum || k != 0 || half, split32:split};

    // 双缓存装入 4 行 Block128。外层 m/k 的下一组可与当前组的 n 扫描重叠。
    logic [1:0] act_full;
    logic act_slot, fill_slot, act_pending;
    logic [7:0] fill_m, fill_k;
    logic [4:0] word_q, word_d;
    logic fill_d, fill_end_d, fill_done;
    logic [1:0][3:0][7:0][127:0] rows;
    act_scale_t [1:0][3:0] meta;
    wire [7:0] fill_row = fill_m + 8'(word_q[4:3]);
    wire [7:0] block_id = 8'(cfg.act_base) + fill_row*cfg.row_stride + fill_k*cfg.k_stride;
    wire read_act = run && !act_full[fill_slot] && !fill_done &&
                    !(act_pending && fill_end_d && fill_slot == fill_d);
    wire fill_end = &word_q[2:0] && (&word_q[4:3] || fill_row+1'b1 == cfg.m);
    assign act_rd = '{bank:cfg.act_bank, data_en:read_act, data_addr:{block_id[6:0],word_q[2:0]},
                      scale_en:read_act && word_q[2:0] == 0, scale_addr:block_id[6:0]};

    // Wgt 按 [K 原子][N 四元组] 排列。两个 K 窗口交替预取和发射。
    wgt_row_t [1:0][3:0] window;
    logic [1:0] full;
    logic rd_slot, wr_slot, wr_d, w_pending, w_end_d, pre_half, pre_done;
    logic [7:0] pre_n, pre_m, pre_k;
    logic [1:0] atom, atom_d;
    wire [7:0] atom_row = pre_k * 8'(atoms128(cfg.fmt)) + 8'(atom) +
                              (pre_half && cfg.fmt != W_Q1 ? 8'(atoms) : 0);
    wire releasing;
    wire read_weight = run && !pre_done && (!full[wr_slot] || releasing) &&
                       !(w_pending && w_end_d && wr_slot == wr_d);
    assign wgt_rd = '{en:read_weight, bank:cfg.wgt_bank,
                      addr:cfg.wgt_base + 7'(atom_row * cols + pre_n)};
    wire w_end = 3'(atom)+1'b1 == atoms;

    wire ready, idle, product_valid, product_last;
    wire tile_t product;
    wire reserve = run && round_q == 0 && act_full[act_slot] && full[rd_slot];
    wire issue = (reserve && ready) || (run && round_q != 0);
    wire last = round_q+1'b1 == steps;
    assign releasing = issue && last && rd_slot == wr_slot;
    wire dot_step_t step = '{fmt:cfg.fmt, step:round_q, last:last, split32:split,
                             scale_bf16:cfg.scale_bf16};
    wire act_slice_t [3:0] act;
    wire bf16_t [3:0][1:0] a_scale;
    weight_slice_t [3:0] weight;
    wire upper = full_k ? round_q[0] : half;
    for (genvar i = 0; i < 4; i++) begin : g_lane
        wire act_scale_t scale = meta[act_slot][i];
        assign act[i] = rows[act_slot][i][{upper,2'b00} +: 4];
        for (genvar j = 0; j < 2; j++) begin : g_scale
            assign a_scale[i][j] = !scale.dequant_en ? 16'h3f80 :
                cfg.g32 ? scale.scale[{half,1'(j)}] : scale.scale[0];
        end
        always_comb begin
            weight[i].scale[0] = window[rd_slot][0][i][15:0];
            weight[i].scale[1] = cfg.fmt == W_I8 ? window[rd_slot][2][i][15:0] :
                cfg.fmt >= W_Q4 ? window[rd_slot][1][i][15:0] : window[rd_slot][0][i][15:0];
            for (int j = 0; j < 4; j++)
                weight[i].codes[128*j +: 128] = window[rd_slot][j][i][143:16];
            if (cfg.fmt == W_Q1)
                weight[i].codes[63:0] = upper ? window[rd_slot][0][i][143:80] : window[rd_slot][0][i][79:16];
            if (cfg.fmt == W_TQ1 && full_k && upper)
                weight[i].codes[127:0] = window[rd_slot][1][i][143:16];
        end
    end
    q1_core_array u_array (.clock, .reset, .abort, .step_valid(issue), .step,
        .codebook(book), .act, .a_scale, .weight, .product_valid, .product_last, .product);
    q1_accumulate u_acc (.clock, .reset, .abort, .reserve_valid(reserve),
        .reserve_ready(ready), .tag, .steps, .product_valid, .product_last, .product,
        .comp_port, .comp_data, .idle);

    assign cmd_ready = !reset && !abort && !fault && state == IDLE;
    assign status = '{busy:state != IDLE, retire:!abort && !reset && idle &&
        (state == DRAIN || state == CONFIGURE), push_mask:push_mask, fault:fault,
        active:issue, wait_dma:1'b0};
    always_ff @(posedge clock) begin
        if (reset || abort) begin
            state <= IDLE;
            if (reset) begin
                fault <= 0;
                book_valid <= 0;
            end
        end else if (cmd_ready && cmd_valid) begin
            push_mask <= cmd.push_mask;
            case (cmd.opcode)
                OP_SYNC: state <= DRAIN;
                OP_SET_CODEBOOK: begin
                    if (bad_book) fault <= 1;
                    else begin
                        new_book <= '{lut:lut, passes:passes, radix3:cmd.payload[2], exp_bias:cmd.payload[6:3]};
                        state <= CONFIGURE;
                    end
                end
                OP_GEMM: begin
                    if (invalid_gemm(incoming)) fault <= 1;
                    else begin
                        cfg <= incoming;
                        state <= RUN;
                    end
                end
                default: fault <= 1;
            endcase
        end else if (status.retire) begin
            if (state == CONFIGURE) begin
                book <= new_book;
                book_valid <= 1;
            end
            state <= IDLE;
        end else if (issue && last && final_n && last_half && final_m && k+1'b1 == cfg.k)
            state <= DRAIN;
    end

    always_ff @(posedge clock) begin
        if (!run) begin
            {k,m,n,half,round_q} <= '0;
            act_full <= 0;
            full <= 0;
            {act_slot,fill_slot,act_pending,fill_m,fill_k,word_q,fill_done} <= '0;
            {rd_slot,wr_slot,w_pending,pre_half,pre_done,pre_n,pre_m,pre_k,atom} <= '0;
        end else begin
            act_pending <= read_act;
            if (read_act) begin
                word_d <= word_q;
                fill_d <= fill_slot;
                fill_end_d <= fill_end;
                word_q <= fill_end ? 0 : word_q+1'b1;
                if (fill_end) begin
                    fill_slot <= !fill_slot;
                    if (9'(fill_m)+4 >= 9'(cfg.m)) begin
                        fill_m <= 0;
                        fill_k <= fill_k+1'b1;
                        fill_done <= fill_k+1'b1 == cfg.k;
                    end else fill_m <= fill_m+4;
                end
            end
            if (act_pending) begin
                rows[fill_d][word_d[4:3]][word_d[2:0]] <= act_data;
                if (word_d[2:0] == 0) meta[fill_d][word_d[4:3]] <= act_meta;
                if (fill_end_d) act_full[fill_d] <= 1;
            end
            w_pending <= read_weight;
            if (read_weight) begin
                wr_d <= wr_slot;
                atom_d <= atom;
                w_end_d <= w_end;
                atom <= w_end ? 0 : atom+1'b1;
                if (w_end) begin
                    wr_slot <= !wr_slot;
                    pre_n <= pre_n+1'b1;
                    if (pre_n+1'b1 == cols) begin
                        pre_n <= 0;
                        pre_half <= !full_k && !pre_half;
                        if (pre_half || full_k) begin
                            if (9'(pre_m)+4 >= 9'(cfg.m)) begin
                                pre_m <= 0;
                                pre_k <= pre_k+1'b1;
                                pre_done <= pre_k+1'b1 == cfg.k;
                            end else pre_m <= pre_m+4;
                        end
                    end
                end
            end
            if (w_pending) begin
                window[wr_d][atom_d] <= wgt_data;
                if (w_end_d) full[wr_d] <= 1;
            end
            if (issue) begin
                round_q <= last ? 0 : round_q+1'b1;
                if (last) begin
                    full[rd_slot] <= 0;
                    rd_slot <= !rd_slot;
                    n <= final_n ? 0 : n+1'b1;
                    if (final_n) begin
                        half <= !last_half;
                        if (last_half) begin
                            act_full[act_slot] <= 0;
                            act_slot <= !act_slot;
                            m <= final_m ? 0 : m+4;
                            if (final_m) k <= k+1'b1;
                        end
                    end
                end
            end
        end
    end
endmodule

`default_nettype wire
