`default_nettype none

// Synthesizable reference arithmetic: FP32 denormals are flushed to signed
// zero; finite conversions match hardware FTZ/RNE contracts.
package bnn_fp_math;
    localparam logic [31:0] CANONICAL_NAN = 32'h7fc00000;

    function automatic logic [31:0] fp16_to_fp32(input logic [15:0] value);
        logic [7:0] exponent;
        logic [22:0] fraction;
        int leading;
        if (value[14:10] == 5'h1f) begin
            if (value[9:0] != 0)
                return CANONICAL_NAN;
            return {value[15], 8'hff, 23'b0};
        end
        if (value[14:10] != 0) begin
            exponent = 8'(int'(value[14:10]) + 112);
            return {value[15], exponent, value[9:0], 13'b0};
        end
        if (value[9:0] == 0)
            return {value[15], 31'b0};
        leading = 0;
        for (int i = 0; i < 10; i++)
            if (value[i]) leading = i;
        exponent = 8'(leading + 103);
        fraction = 23'(value[9:0]) << (23 - leading);
        return {value[15], exponent, fraction};
    endfunction

    function automatic logic [31:0] int16_to_fp32(input logic signed [15:0] value);
        logic [15:0] magnitude;
        logic [22:0] fraction;
        logic [7:0]  exponent;
        logic [3:0]  leading;
        if (value == 16'sd0)
            return 32'b0;
        magnitude = value[15] ? (~$unsigned(value) + 16'd1) : $unsigned(value);
        leading = 4'd0;
        for (int i = 0; i < 16; i++)
            if (magnitude[i]) leading = 4'(i);
        exponent = 8'(leading) + 8'd127;
        fraction = 23'(magnitude) << (5'd23 - 5'(leading));
        return {value[15], exponent, fraction};
    endfunction

    function automatic logic [15:0] fp32_to_bf16_rne(input logic [31:0] val);
        logic [31:0] rounded;
        if (val[30:23] == 8'hff) begin
            return (val[22:0] != 23'd0) ? 16'h7fc0 : {val[31], 8'hff, 7'd0};
        end
        if (val[30:23] == 8'h00) begin
            return {val[31], 15'd0};
        end
        rounded = val + 32'h0000_7fff + {31'd0, val[16]};
        if (&rounded[15:0]) begin end
        return rounded[31:16];
    endfunction
endpackage

`default_nettype wire
