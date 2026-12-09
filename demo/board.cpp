// Virtual board: runs tt_um_kureshi_attention in Verilator and acts like the
// microcontroller pins. Reads one command per line on stdin, answers on stdout.
//
//   s OP DATA   strobe: put DATA on ui_in and OP on uio[3:1], pulse STB,
//               wait for BUSY low, reply "UO FLAGS CYCLES"
//               (FLAGS = uio_out >> 4: bit0 busy, bit1 out_valid, bit2 err, bit3 need_v)
//   p           peek: reply "UO FLAGS CYCLES" without a strobe
//   r           reset the chip, reply "ok"
//   q           quit
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "Vtt_um_kureshi_attention.h"
#include "verilated.h"

static Vtt_um_kureshi_attention *dut;
static uint64_t cycles = 0;

static void tick(int n = 1) {
    for (int i = 0; i < n; i++) {
        dut->clk = 0; dut->eval();
        dut->clk = 1; dut->eval();
        cycles++;
    }
}

static void reply() {
    printf("%u %u %llu\n", (unsigned)dut->uo_out, (unsigned)(dut->uio_out >> 4),
           (unsigned long long)cycles);
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    dut = new Vtt_um_kureshi_attention;
    dut->ena = 1; dut->ui_in = 0; dut->uio_in = 0;
    dut->rst_n = 0; tick(10); dut->rst_n = 1; tick(5);

    char line[64];
    setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == 's') {
            unsigned op = 0, data = 0;
            sscanf(line + 1, "%u %u", &op, &data);
            dut->ui_in = data;
            dut->uio_in = op << 1;          tick(4);    // setup
            dut->uio_in = (op << 1) | 1;    tick(8);    // STB high
            dut->uio_in = op << 1;          tick(4);    // STB low, hold
            int guard = 0;
            while ((dut->uio_out >> 4) & 1) {           // wait for BUSY low
                tick();
                if (++guard > 1000000) { printf("timeout\n"); return 1; }
            }
            reply();
        } else if (line[0] == 'p') {
            reply();
        } else if (line[0] == 'r') {
            dut->rst_n = 0; tick(10); dut->rst_n = 1; tick(5);
            printf("ok\n");
        } else if (line[0] == 'q') {
            break;
        }
        fflush(stdout);
    }
    dut->final();
    delete dut;
    return 0;
}
