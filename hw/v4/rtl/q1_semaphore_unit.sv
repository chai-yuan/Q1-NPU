`default_nettype none

// 12 条有向边各一个 8 位计数器。pop_mask[q] 的位指向来源，push_mask[q] 指向目的。
// eligible 按拍初余额同时检查全部请求，issue 为实际握手。新令牌下一拍可消费。
// 同边同时加减相抵，净增溢出报错，禁止回卷。start 清零，abort 抑制变更。
module q1_semaphore_unit (
    input  wire            clock,
    input  wire            reset,
    input  wire            abort,
    input  wire            start,
    input  wire [3:0][2:0] pop_mask,
    output wire [3:0]      eligible,
    input  wire [3:0]      issue,
    input  wire [3:0]      retire,
    input  wire [3:0][2:0] push_mask,
    output wire            overflow
);
endmodule

`default_nettype wire
