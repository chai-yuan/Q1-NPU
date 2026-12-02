`default_nettype none

/*
============================================================================
bnn_input_quant_buffer (64-bit DMA: BF16 4 路并行动态量化 / Q8_G128 / INT8 直通)
----------------------------------------------------------------------------
支持三种输入模式（由 cfg_input_mode[1:0] 选择，地址与非零步长须 8-Byte 对齐）：
1. 2'b00 —— 紧凑 BF16 动态量化模式：
   - 每行读取 128 个 BF16（256 Bytes = 32 拍 × 64-bit DMA）。
   - RECEIVE 拍流水求取行最大绝对值 {max_exp, max_mant} 并移入 2048-bit bf16_buf；
   - SCALE 拍通过精确恒等式求出 FP32 idma_scale = FTZ(row_max / 127.0)，同时由
     128 项 16-bit 精确倒数常量表查出 ceil((127 << 16) / (128 + max_mant))；
   - QUANTIZE 拍以 4 元素/拍（仅 32 拍）两级流水完成 0 误差有符号 INT8 量化，
     输出 idma_dequant_en = 1'b1。
2. 2'b01 —— 裸 INT8 直通模式：
   - 每行读取 128 个有符号 INT8（128 Bytes = 16 拍 × 64-bit DMA），
     输出 idma_scale = 32'd0，idma_dequant_en = 1'b0。
3. 2'b10 —— 136B 定长 Q8_G128 预量化直通模式：
   - 每行读取 136 Bytes（17 拍 × 64-bit DMA）：
     第 0 拍低 16 位为 BF16 scale（次正规数 FTZ 转 FP32 idma_scale），高 48 位忽略；
     第 1..16 拍为 128 个有符号 INT8，输出 idma_dequant_en = 1'b1。
============================================================================
*/
module bnn_input_quant_buffer #(
    parameter int unsigned ADDR_WIDTH      = 32,
    parameter int unsigned STRIDE_WIDTH    = 32,
    parameter int unsigned DMA_DATA_WIDTH  = 64,
    parameter int unsigned IDMA_INT8_NUM   = 128,
    parameter int unsigned MAX_ROWS        = 32,
    parameter int unsigned ROW_COUNT_WIDTH = $clog2(MAX_ROWS + 1),
    parameter int unsigned DMA_LEN_WIDTH   = 16
) (
    input  wire                             clock,
    input  wire                             reset,

    input  wire                             start,
    output wire                             busy,
    output wire                             done,
    input  wire [1:0]                       cfg_input_mode,
    input  wire [ADDR_WIDTH-1:0]            cfg_src_base_addr,
    input  wire [STRIDE_WIDTH-1:0]          cfg_src_row_stride,
    input  wire [ROW_COUNT_WIDTH-1:0]       cfg_row_num_m,

    output wire                             mem_rd_cmd_valid,
    input  wire                             mem_rd_cmd_ready,
    output wire [ADDR_WIDTH-1:0]            mem_rd_cmd_addr,
    output wire [DMA_LEN_WIDTH-1:0]         mem_rd_cmd_len,

    input  wire                             mem_rd_data_valid,
    output wire                             mem_rd_data_ready,
    input  wire [DMA_DATA_WIDTH-1:0]        mem_rd_data,
    input  wire                             mem_rd_data_last,

    output wire [(IDMA_INT8_NUM*8)-1:0]     idma_data,
    output wire [31:0]                      idma_scale,
    output wire                             idma_dequant_en,
    output wire                             idma_valid,
    input  wire                             idma_ready
);
    localparam int unsigned BEAT_BYTES     = DMA_DATA_WIDTH / 8;        // 8
    localparam int unsigned BF16_PER_BEAT  = DMA_DATA_WIDTH / 16;       // 4
    localparam int unsigned BF16_BEATS     = (IDMA_INT8_NUM * 2) / BEAT_BYTES; // 32
    localparam int unsigned INT8_BEATS     = IDMA_INT8_NUM / BEAT_BYTES;       // 16
    localparam int unsigned Q8G128_BEATS   = INT8_BEATS + 1;                   // 17
    localparam int unsigned BF16_BUF_BITS  = IDMA_INT8_NUM * 16;               // 2048
    localparam int unsigned QUANT_ROW_BITS = IDMA_INT8_NUM * 8;                // 1024

    typedef enum logic [2:0] {
        IDLE,
        COMMAND,
        RECEIVE,
        MAX_DRAIN,
        SCALE,
        QUANTIZE,
        OUTPUT_ROW
    } state_t;

    // 精确 /127 后半拍归一化（复用 v2 恒等式 2^35 - 1 = 127 * 35'h10204081）
    function automatic logic [31:0] finish_fp32_div127(
        input logic [30:0] max_mag,
        input logic [38:0] y_129
    );
        logic [30:0] x1;
        logic [59:0] scaled;
        logic [24:0] quotient;
        logic [22:0] fraction;
        int          exponent;
        x1       = {1'b1, max_mag[22:0], 7'd1};
        scaled   = (60'(y_129) << 21) + (60'(y_129) << 7) + 60'(x1);
        quotient = 25'(scaled >> 35);
        exponent = int'(max_mag[30:23]) - 7;
        if (quotient[24]) begin
            exponent = exponent + 1;
            fraction = quotient[23:1];
        end else begin
            fraction = quotient[22:0];
        end
        if (exponent <= 0)
            return 32'd0;
        return {1'b0, 8'(exponent), fraction};
    endfunction

    // 128 项 16-bit 倒数常量表：ceil((127 << 16) / (128 + mant_7b))，对全部 BF16 尾数逐比特精确
    function automatic logic [15:0] recip127_lut(input logic [6:0] mant);
        case (mant)
            7'd0:   return 16'd65024; 7'd1:   return 16'd64520; 7'd2:   return 16'd64024; 7'd3:   return 16'd63535;
            7'd4:   return 16'd63054; 7'd5:   return 16'd62580; 7'd6:   return 16'd62113; 7'd7:   return 16'd61653;
            7'd8:   return 16'd61200; 7'd9:   return 16'd60753; 7'd10:  return 16'd60313; 7'd11:  return 16'd59879;
            7'd12:  return 16'd59451; 7'd13:  return 16'd59029; 7'd14:  return 16'd58614; 7'd15:  return 16'd58204;
            7'd16:  return 16'd57800; 7'd17:  return 16'd57401; 7'd18:  return 16'd57008; 7'd19:  return 16'd56620;
            7'd20:  return 16'd56237; 7'd21:  return 16'd55860; 7'd22:  return 16'd55488; 7'd23:  return 16'd55120;
            7'd24:  return 16'd54758; 7'd25:  return 16'd54400; 7'd26:  return 16'd54046; 7'd27:  return 16'd53698;
            7'd28:  return 16'd53354; 7'd29:  return 16'd53014; 7'd30:  return 16'd52678; 7'd31:  return 16'd52347;
            7'd32:  return 16'd52020; 7'd33:  return 16'd51697; 7'd34:  return 16'd51378; 7'd35:  return 16'd51062;
            7'd36:  return 16'd50751; 7'd37:  return 16'd50443; 7'd38:  return 16'd50140; 7'd39:  return 16'd49839;
            7'd40:  return 16'd49543; 7'd41:  return 16'd49250; 7'd42:  return 16'd48960; 7'd43:  return 16'd48674;
            7'd44:  return 16'd48391; 7'd45:  return 16'd48111; 7'd46:  return 16'd47834; 7'd47:  return 16'd47561;
            7'd48:  return 16'd47291; 7'd49:  return 16'd47024; 7'd50:  return 16'd46760; 7'd51:  return 16'd46498;
            7'd52:  return 16'd46240; 7'd53:  return 16'd45985; 7'd54:  return 16'd45732; 7'd55:  return 16'd45482;
            7'd56:  return 16'd45235; 7'd57:  return 16'd44990; 7'd58:  return 16'd44748; 7'd59:  return 16'd44509;
            7'd60:  return 16'd44272; 7'd61:  return 16'd44038; 7'd62:  return 16'd43806; 7'd63:  return 16'd43577;
            7'd64:  return 16'd43350; 7'd65:  return 16'd43125; 7'd66:  return 16'd42903; 7'd67:  return 16'd42683;
            7'd68:  return 16'd42465; 7'd69:  return 16'd42250; 7'd70:  return 16'd42036; 7'd71:  return 16'd41825;
            7'd72:  return 16'd41616; 7'd73:  return 16'd41409; 7'd74:  return 16'd41204; 7'd75:  return 16'd41001;
            7'd76:  return 16'd40800; 7'd77:  return 16'd40601; 7'd78:  return 16'd40404; 7'd79:  return 16'd40209;
            7'd80:  return 16'd40015; 7'd81:  return 16'd39824; 7'd82:  return 16'd39634; 7'd83:  return 16'd39446;
            7'd84:  return 16'd39260; 7'd85:  return 16'd39076; 7'd86:  return 16'd38893; 7'd87:  return 16'd38713;
            7'd88:  return 16'd38533; 7'd89:  return 16'd38356; 7'd90:  return 16'd38180; 7'd91:  return 16'd38005;
            7'd92:  return 16'd37833; 7'd93:  return 16'd37662; 7'd94:  return 16'd37492; 7'd95:  return 16'd37324;
            7'd96:  return 16'd37157; 7'd97:  return 16'd36992; 7'd98:  return 16'd36828; 7'd99:  return 16'd36666;
            7'd100: return 16'd36505; 7'd101: return 16'd36346; 7'd102: return 16'd36188; 7'd103: return 16'd36031;
            7'd104: return 16'd35876; 7'd105: return 16'd35722; 7'd106: return 16'd35569; 7'd107: return 16'd35418;
            7'd108: return 16'd35268; 7'd109: return 16'd35119; 7'd110: return 16'd34971; 7'd111: return 16'd34825;
            7'd112: return 16'd34680; 7'd113: return 16'd34536; 7'd114: return 16'd34393; 7'd115: return 16'd34252;
            7'd116: return 16'd34111; 7'd117: return 16'd33972; 7'd118: return 16'd33834; 7'd119: return 16'd33697;
            7'd120: return 16'd33561; 7'd121: return 16'd33426; 7'd122: return 16'd33293; 7'd123: return 16'd33160;
            7'd124: return 16'd33028; 7'd125: return 16'd32898; 7'd126: return 16'd32768; 7'd127: return 16'd32640;
        endcase
    endfunction

    state_t                        state;
    logic [1:0]                    input_mode;
    logic [ADDR_WIDTH-1:0]         row_address;
    logic [ADDR_WIDTH-1:0]         row_stride;
    logic [ROW_COUNT_WIDTH-1:0]    rows_left;
    logic [5:0]                    beat_index;
    logic [5:0]                    quant_step;
    logic                          done_reg;

    logic [BF16_BUF_BITS-1:0]      bf16_buf;
    logic [QUANT_ROW_BITS-1:0]     int8_buf;

    // RECEIVE 拍流水求 BF16 最大绝对值
    logic                          max_pipe_valid;
    logic [5:0]                    max_pipe_beat;
    logic [BF16_PER_BEAT*15-1:0]   max_pipe_mag;
    logic [14:0]                   max_bf16;

    // SCALE -> QUANTIZE 寄存器
    logic [38:0]                   scale_y_reg;
    logic                          scale_done_reg;
    logic [31:0]                   row_scale;
    logic                          row_dequant;
    logic [7:0]                    max_exp_reg;
    logic [6:0]                    max_mant_reg;
    logic [15:0]                   recip_reg;

    // QUANTIZE 2 级 4 路并行流水寄存器
    logic                          q_issue_done;
    logic                          q_s1_valid;
    logic [3:0]                    q_s1_zero;
    logic [3:0]                    q_s1_sat;
    logic [3:0]                    q_s1_sign;
    logic [3:0][2:0]               q_s1_ediff;
    logic [3:0][7:0]               q_s1_prod_hi;

    wire is_bf16   = (input_mode == 2'b00);
    wire is_q8g128 = (input_mode == 2'b10);
    wire [5:0] target_beats = is_bf16   ? 6'(BF16_BEATS)
                            : is_q8g128 ? 6'(Q8G128_BEATS)
                            :             6'(INT8_BEATS);
    wire last_beat = (beat_index == (target_beats - 6'd1));

    logic [BF16_PER_BEAT*15-1:0]   beat_finite_mag;
    logic [14:0]                   beat_max_mag;

    always_comb begin
        for (int lane = 0; lane < BF16_PER_BEAT; lane++) begin
            logic [14:0] elem_mag;
            logic        valid_finite;
            elem_mag     = mem_rd_data[lane*16 +: 15];
            valid_finite = (elem_mag[14:7] != 8'h00) && (elem_mag[14:7] != 8'hff);
            beat_finite_mag[lane*15 +: 15] = valid_finite ? elem_mag : 15'd0;
        end
    end

    always_comb begin
        logic [14:0] m01, m23;
        m01 = (max_pipe_mag[0 +: 15] >= max_pipe_mag[15 +: 15]) ? max_pipe_mag[0 +: 15] : max_pipe_mag[15 +: 15];
        m23 = (max_pipe_mag[30 +: 15] >= max_pipe_mag[45 +: 15]) ? max_pipe_mag[30 +: 15] : max_pipe_mag[45 +: 15];
        beat_max_mag = (m01 >= m23) ? m01 : m23;
    end

    wire [30:0] max_fp32_mag   = {max_bf16, 16'd0};
    wire [30:0] scale_x1       = {1'b1, max_fp32_mag[22:0], 7'd1};
    wire [38:0] scale_y_comb   = ({8'd0, scale_x1} << 7) + {8'd0, scale_x1};
    wire [31:0] scale_out_comb = (max_bf16[14:7] == 8'd0)
                               ? 32'd0
                               : finish_fp32_div127(max_fp32_mag, scale_y_reg);

    // QUANTIZE S1 组合：一次取出低 4 个 BF16 计算 8b x 16b 乘法与指数差
    logic [3:0]       s1_zero_c, s1_sat_c, s1_sign_c;
    logic [3:0][2:0]  s1_ediff_c;
    logic [3:0][7:0]  s1_prod_hi_c;
    logic [31:0]      s2_packed_bytes;

    always_comb begin
        for (int l = 0; l < 4; l++) begin
            logic [15:0] e;
            logic [8:0]  ediff_full;
            logic [23:0] prod;
            e               = bf16_buf[l*16 +: 16];
            s1_sign_c[l]    = e[15];
            ediff_full      = {1'b0, max_exp_reg} - {1'b0, e[14:7]};
            s1_zero_c[l]    = (max_exp_reg == 8'd0) || (e[14:7] == 8'd0) || (e[14:7] == 8'hff)
                            || ediff_full[8] || (ediff_full >= 9'd8);
            s1_sat_c[l]     = !s1_zero_c[l] && (e[14:0] >= {max_exp_reg, max_mant_reg});
            s1_ediff_c[l]   = ediff_full[2:0];
            prod            = {16'd0, 1'b1, e[6:0]} * {8'd0, recip_reg};
            s1_prod_hi_c[l] = prod[23:16];
            if (&prod[15:0]) begin end
        end
    end

    always_comb begin
        for (int l = 0; l < 4; l++) begin
            logic [7:0] mag;
            if (q_s1_zero[l])
                mag = 8'd0;
            else if (q_s1_sat[l])
                mag = 8'd127;
            else begin
                mag = q_s1_prod_hi[l] >> q_s1_ediff[l];
                if (mag > 8'd127) mag = 8'd127;
            end
            s2_packed_bytes[l*8 +: 8] = (q_s1_sign[l] && (mag != 8'd0)) ? (~mag + 8'd1) : mag;
        end
    end

    assign busy             = !reset && (state != IDLE);
    assign done             = !reset && done_reg;
    assign mem_rd_cmd_valid = !reset && (state == COMMAND);
    assign mem_rd_cmd_addr  = row_address;
    assign mem_rd_cmd_len   = DMA_LEN_WIDTH'(target_beats);
    assign mem_rd_data_ready = !reset && (state == RECEIVE);
    assign idma_data        = reset ? '0 : int8_buf;
    assign idma_scale       = reset ? 32'd0 : row_scale;
    assign idma_dequant_en  = !reset && row_dequant;
    assign idma_valid       = !reset && (state == OUTPUT_ROW);

    always_ff @(posedge clock) begin
        if (reset) begin
            state          <= IDLE;
            input_mode     <= 2'b00;
            row_address    <= '0;
            row_stride     <= '0;
            rows_left      <= '0;
            beat_index     <= '0;
            quant_step     <= '0;
            done_reg       <= 1'b0;
            bf16_buf       <= '0;
            int8_buf       <= '0;
            max_pipe_valid <= 1'b0;
            max_pipe_beat  <= '0;
            max_pipe_mag   <= '0;
            max_bf16       <= '0;
            scale_y_reg    <= '0;
            scale_done_reg <= 1'b0;
            row_scale      <= 32'd0;
            row_dequant    <= 1'b0;
            max_exp_reg    <= '0;
            max_mant_reg   <= '0;
            recip_reg      <= '0;
            q_issue_done   <= 1'b0;
            q_s1_valid     <= 1'b0;
            q_s1_zero      <= '0;
            q_s1_sat       <= '0;
            q_s1_sign      <= '0;
            q_s1_ediff     <= '0;
            q_s1_prod_hi   <= '0;
        end else begin
            done_reg <= 1'b0;

            if (max_pipe_valid) begin
                if (max_pipe_beat == 6'd0)
                    max_bf16 <= beat_max_mag;
                else if (beat_max_mag > max_bf16)
                    max_bf16 <= beat_max_mag;
            end
            max_pipe_valid <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        logic [ADDR_WIDTH-1:0] default_stride;
                        default_stride = (cfg_input_mode == 2'b00) ? ADDR_WIDTH'(IDMA_INT8_NUM * 2)
                                       : (cfg_input_mode == 2'b10) ? ADDR_WIDTH'(IDMA_INT8_NUM + 8)
                                       :                             ADDR_WIDTH'(IDMA_INT8_NUM);
                        input_mode  <= cfg_input_mode;
                        row_address <= cfg_src_base_addr;
                        row_stride  <= (cfg_src_row_stride != '0)
                                     ? ADDR_WIDTH'(cfg_src_row_stride)
                                     : default_stride;
                        rows_left   <= cfg_row_num_m;
                        beat_index  <= '0;
                        state       <= COMMAND;
                    end
                end

                COMMAND: begin
                    if (mem_rd_cmd_ready) begin
                        beat_index <= '0;
                        state      <= RECEIVE;
                    end
                end

                RECEIVE: begin
                    if (mem_rd_data_valid && mem_rd_data_ready) begin
                        if (is_bf16) begin
                            bf16_buf       <= {mem_rd_data, bf16_buf[BF16_BUF_BITS-1:64]};
                            max_pipe_valid <= 1'b1;
                            max_pipe_beat  <= beat_index;
                            max_pipe_mag   <= beat_finite_mag;
                        end else if (is_q8g128 && (beat_index == 6'd0)) begin
                            // 首拍低 16-bit 为 BF16 scale，次正规数按 FTZ 清零
                            if (mem_rd_data[14:7] == 8'h00)
                                row_scale <= {mem_rd_data[15], 31'd0};
                            else if (mem_rd_data[14:7] == 8'hff && mem_rd_data[6:0] != 7'd0)
                                row_scale <= 32'h7fc0_0000;
                            else
                                row_scale <= {mem_rd_data[15:0], 16'h0000};
                            row_dequant <= 1'b1;
                        end else begin
                            int8_buf <= {mem_rd_data, int8_buf[QUANT_ROW_BITS-1:64]};
                            if (!is_q8g128) begin
                                row_scale   <= 32'd0;
                                row_dequant <= 1'b0;
                            end
                        end

                        if (last_beat) begin
                            beat_index <= '0;
                            state      <= is_bf16 ? MAX_DRAIN : OUTPUT_ROW;
                        end else begin
                            beat_index <= beat_index + 6'd1;
                        end
                    end
                end

                MAX_DRAIN: begin
                    scale_done_reg <= 1'b0;
                    state          <= SCALE;
                end

                SCALE: begin
                    if (!scale_done_reg) begin
                        scale_y_reg    <= scale_y_comb;
                        max_exp_reg    <= max_bf16[14:7];
                        max_mant_reg   <= max_bf16[6:0];
                        recip_reg      <= recip127_lut(max_bf16[6:0]);
                        scale_done_reg <= 1'b1;
                    end else begin
                        row_scale      <= scale_out_comb;
                        row_dequant    <= 1'b1;
                        scale_done_reg <= 1'b0;
                        quant_step     <= 6'd0;
                        q_issue_done   <= 1'b0;
                        q_s1_valid     <= 1'b0;
                        state          <= QUANTIZE;
                    end
                end

                QUANTIZE: begin
                    if (q_s1_valid) begin
                        int8_buf <= {s2_packed_bytes, int8_buf[QUANT_ROW_BITS-1:32]};
                    end

                    if (!q_issue_done) begin
                        q_s1_valid   <= 1'b1;
                        q_s1_zero    <= s1_zero_c;
                        q_s1_sat     <= s1_sat_c;
                        q_s1_sign    <= s1_sign_c;
                        q_s1_ediff   <= s1_ediff_c;
                        q_s1_prod_hi <= s1_prod_hi_c;
                        bf16_buf     <= {64'd0, bf16_buf[BF16_BUF_BITS-1:64]};

                        if (quant_step == 6'd31) begin
                            q_issue_done <= 1'b1;
                        end else begin
                            quant_step <= quant_step + 6'd1;
                        end
                    end else begin
                        q_s1_valid <= 1'b0;
                    end

                    if (q_issue_done && !q_s1_valid) begin
                        state <= OUTPUT_ROW;
                    end
                end

                OUTPUT_ROW: begin
                    if (idma_ready) begin
                        if (rows_left == ROW_COUNT_WIDTH'(1)) begin
                            rows_left <= '0;
                            done_reg  <= 1'b1;
                            state     <= IDLE;
                        end else begin
                            rows_left   <= rows_left - ROW_COUNT_WIDTH'(1);
                            row_address <= row_address + row_stride;
                            state       <= COMMAND;
                        end
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    initial begin
        assert (DMA_DATA_WIDTH == 64 && IDMA_INT8_NUM == 128)
            else $fatal(1, "bnn_input_quant_buffer expects DMA_DATA_WIDTH=64, IDMA_INT8_NUM=128");
    end
    always @(posedge clock) begin
        if (!reset) begin
            if (start && !busy) begin
                assert (cfg_row_num_m != '0 && 64'(cfg_row_num_m) <= 64'(MAX_ROWS))
                    else $fatal(1, "bnn_input_quant_buffer: invalid row count");
                assert ((64'(cfg_src_base_addr) % 64'(BEAT_BYTES)) == 64'd0 &&
                        (64'(cfg_src_row_stride) % 64'(BEAT_BYTES)) == 64'd0)
                    else $fatal(1, "bnn_input_quant_buffer: base/stride must be 8B aligned");
            end
            if (state == RECEIVE && mem_rd_data_valid && mem_rd_data_ready) begin
                assert (mem_rd_data_last == last_beat)
                    else $fatal(1, "bnn_input_quant_buffer: mem_rd_data_last mismatch");
            end
        end
    end
`else
    wire _unused_ok = &{1'b0, mem_rd_data_last, cfg_src_row_stride};
`endif
endmodule

`default_nettype wire
