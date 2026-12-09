`default_nettype none

module q1_ufp24_add_pipe #(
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

    for (genvar lane = 0; lane < LANES; lane++) begin : g_lane
        ufp24_add_prepare_t prepared_q;
        ufp24_add_align_t aligned_q;
        ufp24_add_sum_t sum_q;
        ufp24_add_normal_t normal_q;
        logic [23:0] result_q;

        always_ff @(posedge clock) begin
            if (advance) begin
                prepared_q <= ufp24_add_prepare(a[lane*24 +: 24],
                                                b[lane*24 +: 24], bypass);
                aligned_q <= ufp24_add_align(prepared_q);
                sum_q <= ufp24_add_sum(aligned_q);
                normal_q <= ufp24_add_normal(sum_q);
                result_q <= ufp24_add_finish(normal_q);
            end
        end

        assign result[lane*24 +: 24] = result_q;
    end
endmodule

`default_nettype wire
