# Virtual board demo

A tiny character-level transformer (2 layers, 8 heads, head size 4, about 30k parameters,
trained on Shakespeare) where every attention step runs on the chip's Verilog. The host side is
plain Python with no packages. The chip side is `../src/project.v` compiled with Verilator.

    make                        # build ./board (once, or after changing project.v)
    python3 run.py --check      # generate text, compare every chip output with the Python model
    python3 run.py --prompt "JULIET:" --n 100 --kthr 3

Options: `--backend golden` uses the Python model of the chip instead of the Verilog,
`--kthr` sets pruning (0 = off, 9 = lossless), `--temp` sets randomness, `--seed` changes the text.

## Files

- `board.cpp` - Verilator harness. Acts as the microcontroller pins and takes commands on stdin
- `chip.py` - drives the chip in run mode (RTL through `board`, or the bit-exact Python model)
- `run.py` - the transformer. Everything except attention runs in Python
- `weights.json` - trained weights
- `train.py` - how the weights were made (optional, needs `pip install jax numpy` and
  tinyshakespeare `input.txt`)

## Results

Quality with the chip's exact arithmetic (loss on held-out text, lower is better) against how
many bytes the host avoids sending:

| kthr | loss  | bytes saved |
|------|-------|-------------|
| off  | 1.663 | 0%    |
| 9    | 1.663 | 1.2%  |
| 6    | 1.664 | 4.3%  |
| 4    | 1.665 | 10.0% |
| 3    | 1.666 | 15.0% |
| 2    | 1.671 | 22.4% |
| 1    | 1.741 | 33.6% |

100 generated characters: 1,696 head computations on the chip, about 11.8M clock cycles
(about 1.2 s at 10 MHz).

## On the real FPGA (LILYGO T-FPGA)

With `firmware/attention_host` on the ESP32-S3 and `fpga/tfpga` loaded into the FPGA:

    python3 hwtest.py --port /dev/ttyACM0              # random tests against the Python model
    python3 run.py --backend serial --port /dev/ttyACM0 --check
