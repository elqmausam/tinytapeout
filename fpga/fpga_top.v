// FPGA wrapper: only the pins the design really uses (26 instead of 43)
`default_nettype none

module fpga_top (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [7:0] data_in,   // ui_in
    output wire [7:0] data_out,  // uo_out
    input  wire       stb,       // uio[0]
    input  wire [2:0] op,        // uio[3:1]
    output wire       busy,      // uio[4]
    output wire       out_valid, // uio[5]
    output wire       err,       // uio[6]
    output wire       need_v     // uio[7]
);
    wire [7:0] uio_out, uio_oe;

    tt_um_kureshi_attention core (
        .ui_in  (data_in),
        .uo_out (data_out),
        .uio_in ({4'b0000, op, stb}),
        .uio_out(uio_out),
        .uio_oe (uio_oe),
        .ena    (1'b1),
        .clk    (clk),
        .rst_n  (rst_n)
    );

    assign {need_v, err, out_valid, busy} = uio_out[7:4];

    wire _unused = &{uio_out[3:0], uio_oe, 1'b0};
endmodule
