// ESP32-S3 firmware for the LILYGO T-FPGA.
// 1. Turns on the FPGA's power rails (AXP2101 PMU), like LILYGO's examples.
// 2. Talks to the attention core in the FPGA over SPI (see fpga/tfpga/tfpga_top.v).
// 3. Takes commands from the laptop over USB serial, one per line:
//
//    i                    -> "attention-bridge v1"
//    p                    -> "UO FLAGS 0"    read the pins
//    s OP DATA            -> "UO FLAGS 0"    one strobe, then wait until idle
//    r                    -> "ok"            reset the core
//    R SH KTHR H N        then H lines of hex, one per head: q01 q23, then for each token k01 k23 v0 v1 v2 v3
//                         each line is answered with "k" (or "E ..." if its length is wrong), then
//                         -> "O <4*H output bytes in hex> <bytes sent> <V bytes skipped>"
//                         runs a whole multi-head pass in run mode, deciding NEED_V on the ESP32
//
// Arduino settings (Tools menu): Board "ESP32S3 Dev Module", USB CDC On Boot "Enabled".
// Library needed: XPowersLib (Library Manager).
#include "bridge.h"

void setup() {
    Serial.setRxBufferSize(4096);      // the default 256 bytes overflowed with long commands
    Serial.begin(115200);
    Serial.setTimeout(5000);
    pinMode(PIN_LED, OUTPUT);
    digitalWrite(PIN_LED, HIGH);

    // FPGA power, same settings as LILYGO's spi_blink example
    if (!PMU.begin(Wire, AXP2101_SLAVE_ADDRESS, PIN_IIC_SDA, PIN_IIC_SCL)) {
        while (1) { Serial.println("E PMU not found"); delay(1000); }
    }
    PMU.setDC4Voltage(1200);   // FPGA core
    PMU.setALDO1Voltage(3300); // BANK0
    PMU.setALDO2Voltage(3300); // BANK1
    PMU.setALDO3Voltage(2500); // BANK2
    PMU.setALDO4Voltage(1800); // BANK3
    PMU.enableALDO1();
    PMU.enableALDO2();
    PMU.enableALDO3();
    PMU.enableALDO4();
    PMU.disableTSPinMeasure();
    delay(100);
    // Restart the FPGA core supply now that its I/O banks are powered, so it always
    // loads the design from its flash with every rail up (VCC = DC4, see the schematic).
    PMU.disableDC4();
    delay(200);
    PMU.enableDC4();
    delay(500);

    pinMode(PIN_FPGA_CS, OUTPUT);
    digitalWrite(PIN_FPGA_CS, HIGH);
    SPI.begin(PIN_FPGA_SCK, PIN_FPGA_MISO, PIN_FPGA_MOSI);
    SPI.beginTransaction(SPISettings(SPI_HZ, MSBFIRST, SPI_MODE0));
    digitalWrite(PIN_LED, LOW);
}

void loop() {
    if (!Serial.available()) return;
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() == 0) return;
    char c = line[0];

    if (c == 'i') {
        Serial.println("attention-bridge v1");
    } else if (c == 'p') {
        print_pins(xfer(0, 0));
    } else if (c == 's') {
        int op = 0, data = 0;
        sscanf(line.c_str() + 1, "%d %d", &op, &data);
        strobe(op, data);
        print_pins(wait_idle());
    } else if (c == 'r') {
        xfer(0x40, 0);
        wait_idle();
        Serial.println("ok");
    } else if (c == 'R') {
        int sh = 0, kthr = 0, H = 1, N = 1;
        sscanf(line.c_str() + 1, "%d %d %d %d", &sh, &kthr, &H, &N);
        if (H < 1 || H > 8 || N < 1 || N > 255) { Serial.println("E bad R"); return; }
        run_heads(sh, kthr, H, N);
    } else {
        Serial.println("E ?");
    }
}
