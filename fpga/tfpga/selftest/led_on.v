// T-FPGA self test 1: red LED (IOB5A, pin 15) steadily on. No clock needed.
module led_on (output wire led);
    assign led = 1'b1;
endmodule
