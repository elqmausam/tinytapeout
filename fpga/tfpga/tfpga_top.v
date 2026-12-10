// LILYGO T-FPGA top level: the attention core plus an SPI bridge to the ESP32-S3.
// Only 6 wires connect the FPGA and the ESP32, so the ESP32 sends commands over SPI
// and this bridge drives the core's pins exactly like the Tiny Tapeout chip would be driven.
//
// SPI mode 0, one 2-byte transaction per command (CS low for both bytes):
//   MOSI: [cmd, data]     cmd 0x80|op = strobe op with data, 0x40 = reset core, 0x00 = just read
//   MISO: [status, uo]    sampled when CS goes low
//   status bits: 0 busy, 1 out_valid, 2 err, 3 need_v (the chip pins), 4 bridge busy
// A strobe is only accepted if busy (bit 0 or 4) was low when the transaction started.
// Otherwise it is ignored and the ESP32 just sends it again.
`default_nettype none

module tfpga_top (
`ifdef SIM
    input  wire clk_sim,
`else
    input  wire sys_clk,    // pin 45, 27 MHz crystal oscillator on the board
`endif
    input  wire spi_cs,     // pin 39, ESP32 GPIO1
    input  wire spi_sck,    // pin 44, ESP32 GPIO2
    output wire spi_miso,   // pin 40, ESP32 GPIO3
    input  wire spi_mosi,   // pin 41, ESP32 GPIO5
    output wire led         // pin 15, on-board LED: blinks about once a second while the design runs
);
    wire clk;
`ifdef SIM
    assign clk = clk_sim;
`else
    assign clk = sys_clk;
`endif

    // power-on reset
    reg [7:0] por = 8'd0;
    always @(posedge clk) if (!por[7]) por <= por + 8'd1;

    // core pins
    reg  [7:0] ui = 0;
    reg  [2:0] op = 0;
    reg        stb = 0;
    reg  [4:0] rst_cnt = 0;            // SPI reset command holds rst_n low for 16 clocks
    wire       rst_n = por[7] & ~rst_cnt[4];
    wire [7:0] uo, uio_out, uio_oe;

    tt_um_kureshi_attention core (
        .ui_in(ui), .uo_out(uo),
        .uio_in({4'b0000, op, stb}), .uio_out(uio_out), .uio_oe(uio_oe),
        .ena(1'b1), .clk(clk), .rst_n(rst_n));

    // strobe sequence: 4 clocks setup, 8 clocks STB high, 4 clocks hold
    reg [4:0] seq = 0;                 // 0 = idle
    wire bridge_busy = (seq != 0) | (rst_cnt != 0) | ~por[7];
    wire [7:0] status = {3'b000, bridge_busy, uio_out[7:4]};
    wire any_busy = bridge_busy | uio_out[4];

    // SPI slave, everything sampled into clk
    reg [2:0] sck_s = 0, cs_s = 3'b111;
    reg [1:0] mosi_s = 0;
    always @(posedge clk) begin
        sck_s  <= {sck_s[1:0], spi_sck};
        cs_s   <= {cs_s[1:0], spi_cs};
        mosi_s <= {mosi_s[0], spi_mosi};
    end
    wire sck_rise = (sck_s[2:1] == 2'b01);
    wire sck_fall = (sck_s[2:1] == 2'b10);
    wire cs_fall  = (cs_s[2:1] == 2'b10);
    wire cs_rise  = (cs_s[2:1] == 2'b01);
    wire cs_on    = ~cs_s[1];

    reg [15:0] rx = 0, tx = 0;
    reg [4:0]  nbits = 0;
    reg        busy_at_start = 0;
    assign spi_miso = tx[15];

    always @(posedge clk) begin
        if (seq != 0) begin
            seq <= seq + 5'd1;
            if (seq == 5'd4)  stb <= 1'b1;
            if (seq == 5'd12) stb <= 1'b0;
            if (seq == 5'd16) seq <= 0;
        end
        if (rst_cnt != 0) rst_cnt <= rst_cnt + 5'd1;

        if (cs_fall) begin
            tx <= {status, uo};
            nbits <= 0;
            busy_at_start <= any_busy;
        end else if (cs_on && sck_rise) begin
            rx <= {rx[14:0], mosi_s[1]};
            nbits <= nbits + 5'd1;
        end else if (cs_on && sck_fall) begin
            tx <= {tx[14:0], 1'b0};
        end else if (cs_rise && nbits == 5'd16 && !busy_at_start) begin
            if (rx[15]) begin                      // strobe
                op <= rx[10:8];
                ui <= rx[7:0];
                seq <= 5'd1;
            end else if (rx[14]) begin             // reset the core
                rst_cnt <= 5'd1;
            end
        end
    end

    // heartbeat: if the LED blinks, the bitstream is loaded and the internal clock runs
    reg [24:0] hb = 0;
    always @(posedge clk) hb <= hb + 25'd1;
    assign led = hb[24];             // 27 MHz / 2^25: about 0.8 blinks per second

    wire _unused = &{uio_out[3:0], uio_oe, 1'b0};
endmodule
