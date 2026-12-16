`default_nettype none

/*
============================================================================
q1_plat_check (Q1-NPU v4 平台编译目标检查)
----------------------------------------------------------------------------
- 各目标独立计数，避免 `elsif 的分支顺序掩盖多选错误。
- 各平台原语例化本模块，单独编译原语时也检查目标。
============================================================================
*/
module q1_plat_check;

    localparam int unsigned TARGET_COUNT = 0
`ifdef TARGET_ASIC
        + 1
`endif
`ifdef TARGET_ASIC_STUB
        + 1
`endif
`ifdef TARGET_FPGA
        + 1
`endif
`ifdef TARGET_SIM
        + 1
`endif
        ;

    generate
        if (TARGET_COUNT != 1) begin : g_target_count_err
            ERROR_q1_plat_must_define_exactly_one_TARGET_macro u_target_count_err();
        end
    endgenerate

endmodule

`default_nettype wire
