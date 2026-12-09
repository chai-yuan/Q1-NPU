`default_nettype none

module q1_ufp24_mul_pipe #(
    parameter int unsigned LANES = 1
) (
    input  wire                  clock,
    input  wire                  advance,
    input  wire                  bypass,
    input  wire [(LANES*24)-1:0] a,
    input  wire [(LANES*24)-1:0] b,
    output wire [(LANES*24)-1:0] result
);
    import q1_fp_math::*;

    logic [1:0] bypass_q;
    always_ff @(posedge clock) begin
        if (advance)
            bypass_q <= {bypass_q[0], bypass};
    end

    for (genvar lane = 0; lane < LANES; lane++) begin : g_lane
        ufp24_mul_product_t product_stage1_q;
        ufp24_mul_product_t product_stage2_q;
        logic [23:0] saved_a_q [0:1];
        logic [23:0] result_q;
        wire [23:0] lhs = a[lane*24 +: 24];
        wire [23:0] rhs = b[lane*24 +: 24];

        always_ff @(posedge clock) begin
            if (advance) begin
                product_stage1_q <= ufp24_mul_product(lhs, rhs);
                product_stage2_q <= product_stage1_q;
                saved_a_q[0] <= lhs;
                saved_a_q[1] <= saved_a_q[0];
                result_q <= bypass_q[1] ? saved_a_q[1]
                                        : ufp24_mul_finish(product_stage2_q);
            end
        end

        assign result[lane*24 +: 24] = result_q;
    end
endmodule

`default_nettype wire
