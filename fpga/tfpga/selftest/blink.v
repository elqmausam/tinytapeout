// T-FPGA self test 2: red LED blinks from the 27 MHz oscillator on pin 45.
module blink (input wire sys_clk, output wire led);
    reg [24:0] cnt = 0;
    always @(posedge sys_clk) cnt <= cnt + 25'd1;
    assign led = cnt[24];
endmodule
