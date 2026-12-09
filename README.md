![](../../workflows/gds/badge.svg) ![](../../workflows/docs/badge.svg) ![](../../workflows/test/badge.svg) ![](../../workflows/fpga/badge.svg)

# Tiny Streaming Attention Core

Attention for one query (d=4, int4 q/k, int8 v) over up to 255 tokens streamed in from a
microcontroller. Softmax is done online so no tokens are stored on chip, and tokens with a tiny
weight can skip sending V.

Full description, pinout and protocol: [docs/info.md](docs/info.md)

## Files

- `src/project.v` - the design (`tt_um_kureshi_attention`)
- `test/test.py` - cocotb tests, with a Python model that matches the RTL bit for bit
- `info.yaml` - Tiny Tapeout project info (GF180, 2x2 tiles)

## Running the tests

    cd test
    pip install -r requirements.txt
    make

Needs Icarus Verilog. The GDS, docs and gate level test run on GitHub Actions on every push.

Made for Tiny Tapeout (https://tinytapeout.com).
