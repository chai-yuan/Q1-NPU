`default_nettype none

module q1_ufp32_mul_pipe #(
    parameter int unsigned LANES = 1,
    parameter int unsigned COEFF_FRACTION_BITS = 23
) (
    input  wire                   clock,
    input  wire                   advance,
    input  wire                   bypass,
    input  wire [(LANES*32)-1:0]   a,
    input  wire [(LANES*32)-1:0]   b,
    output wire [(LANES*32)-1:0]   result
);
    import q1_fp_math::*;

    logic [1:0] bypass_q;
    always_ff @(posedge clock) begin
        if (advance) bypass_q <= {bypass_q[0], bypass};
    end

    for (genvar l = 0; l < LANES; l++) begin : g_lane
        ufp32_mul_product_t product_q;
        wire [31:0] lhs = a[l*32 +: 32];
        wire [31:0] rhs = b[l*32 +: 32];
        logic [31:0]        saved_a_q [0:1];
        logic [31:0]        result_q;

        if (COEFF_FRACTION_BITS == 23) begin : g_full
            ufp32_mul_parts_t parts_q;
            always_ff @(posedge clock) begin
                if (advance) begin
                    parts_q   <= ufp32_mul_parts(lhs, rhs);
                    product_q <= ufp32_mul_combine(parts_q);
                end
            end
        end else begin : g_coeff
            // Expanded BF16/FP16 coefficients have trailing zero bits except
            // when an all-ones exponent was decoded as maximum finite uFP32.
            logic [24+COEFF_FRACTION_BITS:0] narrow_product_q;
            logic [23:0] significand_q;
            logic clamp_q;
            logic signed [9:0] exponent_q;
            logic sign_q, zero_q;
            wire [24:0] clamped_product = {significand_q, 1'b0}
                                        - ((|significand_q[22:0]) ? 25'd2 : 25'd1);

            always_ff @(posedge clock) begin
                if (advance) begin
                    narrow_product_q <= {1'b1, lhs[22:0]} * {1'b1, rhs[22 -: COEFF_FRACTION_BITS]};
                    significand_q    <= {1'b1, lhs[22:0]};
                    clamp_q          <= rhs[0];
                    exponent_q       <= $signed({2'b00, lhs[30:23]}) + $signed({2'b00, rhs[30:23]}) - 10'sd127;
                    sign_q           <= lhs[31] ^ rhs[31];
                    zero_q           <= (lhs[30:23] == 8'd0) || (rhs[30:23] == 8'd0);
                    product_q.significand <= clamp_q ? clamped_product
                                                     : narrow_product_q[24+COEFF_FRACTION_BITS -: 25];
                    product_q.exponent <= exponent_q;
                    product_q.sign     <= sign_q;
                    product_q.is_zero  <= zero_q;
                end
            end
        end

        always_ff @(posedge clock) begin
            if (advance) begin
                saved_a_q[0] <= lhs;
                saved_a_q[1] <= saved_a_q[0];
                result_q     <= bypass_q[1] ? saved_a_q[1] : ufp32_mul_finish(product_q);
            end
        end

        assign result[l*32 +: 32] = result_q;
    end
endmodule

`default_nettype wire
