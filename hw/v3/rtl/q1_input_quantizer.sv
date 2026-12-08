`default_nettype none

/*
============================================================================
q1_input_quantizer (Q1-NPU v3 流式输入动态量化与激活打包子模块)
----------------------------------------------------------------------------
模块职责：
- 作为 q1_load_engine 的激活处理子模块，将外部 64-bit 顺序输入流按每 128 个
  元素为一个 Block128 转换为可直接写入 Act SRAM 的 128-bit 数据切片与行缩放系数。
- 支持三种源数据格式 (src_fmt)：
  - BF16 动态量化模式：流式接收 32 拍 (256B) BF16，扫描最大正规幅值 max_mag，
    通过 128 项 16-bit 倒数查找表与 /127 恒等式计算有符号 INT8 ([-127, +127])
    以及 uFP32 反量化缩放因子 s_act = max_mag / 127.0，置 dequant_en = 1
  - INT8 直通模式：接收 16 拍 (128B) 有符号 INT8，直接拼装 8 个 128-bit 切片，
    置 dequant_en = 0
  - Q8_G128 预量化模式：接收 17 拍 (136B，首拍低 16b 为 BF16 scale，后 16 拍
    为 128x INT8)，将 BF16 scale 解包为 uFP32，置 dequant_en = 1
============================================================================
*/
module q1_input_quantizer #(
    parameter int unsigned DMA_DATA_WIDTH = 64
) (
    input  wire                      clock,
    input  wire                      reset,

    // 块级控制与格式配置接口
    input  wire                      blk_start,
    input  wire [1:0]                cfg_src_fmt,
    output wire                      blk_busy,
    output wire                      blk_done,

    // 64-bit 源数据流输入接口
    input  wire                      in_valid,
    output wire                      in_ready,
    input  wire [DMA_DATA_WIDTH-1:0] in_data,

    // 量化后的 128-bit 数据切片输出接口（每 Block128 产出 8 拍，slice_idx = 0..7）
    output wire                      out_slice_valid,
    input  wire                      out_slice_ready,
    output wire [2:0]                out_slice_idx,
    output wire [127:0]              out_slice_data,

    // Block128 对应的行反量化缩放系数输出接口（每块产出 1 拍）
    output wire                      out_scale_valid,
    input  wire                      out_scale_ready,
    output wire [31:0]               out_scale_ufp32,
    output wire                      out_dequant_en
);
    import q1_pkg::*;
    import q1_fp_math::*;

    // 128 项 16-bit 倒数常量表：ceil((127 << 16) / (128 + mant_7b))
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

    // 精确 /127 归一化（恒等式 2^35 - 1 = 127 * 35'h10204081）
    function automatic logic [31:0] calc_bf16_div127(input logic [14:0] max_bf16_mag);
        logic [30:0] max_mag;
        logic [30:0] x1;
        logic [38:0] y_129;
        logic [59:0] scaled;
        logic [24:0] quotient;
        logic [22:0] fraction;
        int          exponent;
        if (max_bf16_mag[14:7] == 8'd0) begin
            return 32'd0;
        end
        max_mag  = {max_bf16_mag, 16'd0};
        x1       = {1'b1, max_mag[22:0], 7'd1};
        y_129    = ({8'd0, x1} << 7) + {8'd0, x1};
        scaled   = (60'(y_129) << 21) + (60'(y_129) << 7) + 60'(x1);
        quotient = 25'(scaled >> 35);
        exponent = int'(max_mag[30:23]) - 7;
        if (quotient[24]) begin
            exponent = exponent + 1;
            fraction = quotient[23:1];
        end else begin
            fraction = quotient[22:0];
        end
        if (exponent <= 0) begin
            return 32'd0;
        end
        return {1'b0, 8'(exponent), fraction};
    endfunction

    // 单元素 BF16 动态量化至有符号 INT8 ([-127, +127])
    function automatic logic [7:0] quant_bf16_elem(
        input logic [15:0] e,
        input logic [7:0]  max_exp,
        input logic [6:0]  max_mant,
        input logic [15:0] recip
    );
        logic [8:0]  ediff;
        logic [23:0] prod;
        logic [7:0]  mag;
        if (max_exp == 8'd0 || e[14:7] == 8'd0 || e[14:7] == 8'hFF) begin
            return 8'd0;
        end
        ediff = {1'b0, max_exp} - {1'b0, e[14:7]};
        if (ediff[8] || ediff >= 9'd8) begin
            return 8'd0;
        end
        if (e[14:0] >= {max_exp, max_mant}) begin
            mag = 8'd127;
        end else begin
            prod = {16'd0, 1'b1, e[6:0]} * {8'd0, recip};
            mag  = prod[23:16] >> ediff[2:0];
            if (mag > 8'd127) mag = 8'd127;
        end
        return (e[15] && (mag != 8'd0)) ? (~mag + 8'd1) : mag;
    endfunction

    typedef enum logic [2:0] {
        Q_IDLE  = 3'd0,
        Q_RECV  = 3'd1,
        Q_SCALE = 3'd2,
        Q_QUANT = 3'd3,
        Q_EMIT  = 3'd4
    } quant_state_e;

    quant_state_e        state;
    logic [1:0]          fmt_q;
    logic [5:0]          beat_cnt_q;
    logic [2:0]          slice_cnt_q;
    logic                scale_sent_q;
    logic                blk_done_q;

    logic [15:0]         bf16_buf [0:127];
    logic [127:0]        slice_buf [0:7];
    logic [255:0]        quant_input_q;
    logic [2:0]          quant_slice_q;
    logic                quant_valid_q, quant_feed_done_q;

    logic [14:0]         max_bf16_q;
    logic [15:0]         recip_q;
    logic [31:0]         scale_q;
    logic                dequant_q;

    wire [5:0] target_beats = (fmt_q == Q1_ACT_FMT_BF16)    ? 6'd32
                            : (fmt_q == Q1_ACT_FMT_Q8_G128) ? 6'd17
                            :                                 6'd16;

    // 组合求当前拍 4 个 BF16 的最大有限正规幅值
    logic [14:0] beat_max_mag;
    always_comb begin
        logic [14:0] m [0:3];
        logic [14:0] m01, m23;
        for (int i = 0; i < 4; i++) begin
            logic [14:0] em;
            em = in_data[i*16 +: 15];
            m[i] = ((em[14:7] != 8'h00) && (em[14:7] != 8'hFF)) ? em : 15'd0;
        end
        m01          = (m[0] >= m[1]) ? m[0] : m[1];
        m23          = (m[2] >= m[3]) ? m[2] : m[3];
        beat_max_mag = (m01 >= m23)   ? m01  : m23;
    end

    assign blk_busy        = (state != Q_IDLE);
    assign blk_done        = blk_done_q;
    assign in_ready        = (state == Q_RECV);

    assign out_slice_valid = (state == Q_EMIT);
    assign out_slice_idx   = slice_cnt_q;
    assign out_slice_data  = slice_buf[slice_cnt_q];

    assign out_scale_valid = (state == Q_EMIT) && !scale_sent_q;
    assign out_scale_ufp32 = scale_q;
    assign out_dequant_en  = dequant_q;

    always_ff @(posedge clock) begin
        if (reset) begin
            state        <= Q_IDLE;
            fmt_q        <= 2'd0;
            beat_cnt_q   <= 6'd0;
            slice_cnt_q  <= 3'd0;
            scale_sent_q <= 1'b0;
            blk_done_q   <= 1'b0;
            max_bf16_q   <= 15'd0;
            recip_q      <= 16'd0;
            scale_q      <= 32'd0;
            dequant_q    <= 1'b0;
            quant_valid_q <= 1'b0;
            quant_feed_done_q <= 1'b0;
        end else begin
            blk_done_q <= 1'b0;

            case (state)
                Q_IDLE: begin
                    if (blk_start) begin
                        fmt_q        <= cfg_src_fmt;
                        beat_cnt_q   <= 6'd0;
                        slice_cnt_q  <= 3'd0;
                        scale_sent_q <= 1'b0;
                        max_bf16_q   <= 15'd0;
                        scale_q      <= 32'd0;
                        dequant_q    <= (cfg_src_fmt != Q1_ACT_FMT_INT8);
                        state        <= Q_RECV;
                    end
                end

                Q_RECV: begin
                    if (in_valid && in_ready) begin
                        if (fmt_q == Q1_ACT_FMT_BF16) begin
                            for (int i = 0; i < 4; i++) begin
                                bf16_buf[{beat_cnt_q[4:0], i[1:0]}] <= in_data[i*16 +: 16];
                            end
                            if (beat_max_mag > max_bf16_q) begin
                                max_bf16_q <= beat_max_mag;
                            end
                        end else if (fmt_q == Q1_ACT_FMT_Q8_G128) begin
                            if (beat_cnt_q == 6'd0) begin
                                scale_q <= bf16_to_ufp32(in_data[15:0]);
                            end else begin
                                logic [3:0] data_beat;
                                data_beat = beat_cnt_q[3:0] - 4'd1;
                                if (data_beat[0]) begin
                                    slice_buf[data_beat[3:1]][127:64] <= in_data;
                                end else begin
                                    slice_buf[data_beat[3:1]][63:0]   <= in_data;
                                end
                            end
                        end else begin
                            // INT8 直通
                            if (beat_cnt_q[0]) begin
                                slice_buf[beat_cnt_q[3:1]][127:64] <= in_data;
                            end else begin
                                slice_buf[beat_cnt_q[3:1]][63:0]   <= in_data;
                            end
                        end

                        if (beat_cnt_q + 6'd1 == target_beats) begin
                            beat_cnt_q <= 6'd0;
                            if (fmt_q == Q1_ACT_FMT_BF16) begin
                                state <= Q_SCALE;
                            end else begin
                                slice_cnt_q <= 3'd0;
                                state       <= Q_EMIT;
                            end
                        end else begin
                            beat_cnt_q <= beat_cnt_q + 6'd1;
                        end
                    end
                end

                Q_SCALE: begin
                    scale_q     <= calc_bf16_div127(max_bf16_q);
                    recip_q     <= recip127_lut(max_bf16_q[6:0]);
                    slice_cnt_q <= 3'd0;
                    quant_valid_q <= 1'b0;
                    quant_feed_done_q <= 1'b0;
                    state       <= Q_QUANT;
                end

                Q_QUANT: begin
                    // Register the BF16 read mux, then quantize one 16-element slice per cycle.
                    quant_valid_q <= !quant_feed_done_q;
                    if (!quant_feed_done_q) begin
                        for (int i = 0; i < 16; i++) begin
                            quant_input_q[i*16 +: 16] <= bf16_buf[{slice_cnt_q, i[3:0]}];
                        end
                        quant_slice_q <= slice_cnt_q;
                        if (slice_cnt_q == 3'd7) quant_feed_done_q <= 1'b1;
                        else slice_cnt_q <= slice_cnt_q + 3'd1;
                    end
                    if (quant_valid_q) begin
                        for (int i = 0; i < 16; i++) begin
                            slice_buf[quant_slice_q][i*8 +: 8] <= quant_bf16_elem(
                                quant_input_q[i*16 +: 16], max_bf16_q[14:7], max_bf16_q[6:0], recip_q
                            );
                        end
                        if (quant_slice_q == 3'd7) begin
                            slice_cnt_q <= 3'd0;
                            state       <= Q_EMIT;
                        end
                    end
                end

                Q_EMIT: begin
                    logic scale_done_next;
                    scale_done_next = scale_sent_q || (out_scale_valid && out_scale_ready);
                    scale_sent_q    <= scale_done_next;

                    if (out_slice_valid && out_slice_ready) begin
                        if (slice_cnt_q == 3'd7) begin
                            if (scale_done_next) begin
                                blk_done_q <= 1'b1;
                                state      <= Q_IDLE;
                            end
                        end else begin
                            slice_cnt_q <= slice_cnt_q + 3'd1;
                        end
                    end
                end

                default: state <= Q_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
