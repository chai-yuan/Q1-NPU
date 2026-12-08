`default_nettype none

module q1_ufp32_add_pipe #(
    parameter int unsigned LANES = 1
) (
    input  wire                   clock,
    input  wire                   advance,
    input  wire                   bypass,
    input  wire [(LANES*32)-1:0]   a,
    input  wire [(LANES*32)-1:0]   b,
    output wire [(LANES*32)-1:0]   result
);
    import q1_fp_math::*;

    for (genvar l = 0; l < LANES; l++) begin : g_lane
        ufp32_add_prepare_t prepared_q;
        ufp32_add_align_t   aligned_q;
        ufp32_add_sum_t     sum_q;
        ufp32_add_normal_t  normal_q;
        logic [31:0]        result_q;

        always_ff @(posedge clock) begin
            if (advance) begin
                prepared_q <= ufp32_add_prepare(a[l*32 +: 32], b[l*32 +: 32], bypass);
                aligned_q  <= ufp32_add_align(prepared_q);
                sum_q      <= ufp32_add_sum(aligned_q);
                normal_q   <= ufp32_add_normal(sum_q);
                result_q   <= ufp32_add_finish(normal_q);
            end
        end

        assign result[l*32 +: 32] = result_q;
    end
endmodule

`default_nettype wire
