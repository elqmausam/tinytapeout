# Simulates tfpga_top: an SPI master doing exactly what the ESP32 firmware does,
# running random multi-head attention and comparing with the golden model.
import random, sys, os
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import Timer, RisingEdge

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "demo"))
from chip import model, hw_div, pack4, s8

HALF_SCK = 500  # ns -> 1 MHz SPI


async def xfer(dut, a, b):
    dut.spi_cs.value = 0
    await Timer(1000, "ns")
    out = 0
    for byte in (a, b):
        for i in range(7, -1, -1):
            dut.spi_mosi.value = (byte >> i) & 1
            await Timer(HALF_SCK, "ns")
            v = dut.spi_miso.value          # uo is X until the first output; real FPGA starts at 0
            out = (out << 1) | (int(v) if v.is_resolvable else 0)
            dut.spi_sck.value = 1
            await Timer(HALF_SCK, "ns")
            dut.spi_sck.value = 0
    await Timer(1000, "ns")
    dut.spi_cs.value = 1
    await Timer(1000, "ns")
    return out >> 8, out & 0xFF


async def strobe(dut, op, data):
    while True:
        st, _ = await xfer(dut, 0x80 | op, data)
        if not st & 0x11:
            return


async def wait_idle(dut):
    while True:
        st, uo = await xfer(dut, 0, 0)
        if not st & 0x11:
            return st, uo


async def run_heads(dut, heads, sh, kthr):
    n = len(heads[0][1])
    await strobe(dut, 2, sh | ((len(heads) - 1) << 3))
    await strobe(dut, 0, kthr)
    await strobe(dut, 7, n)
    res = []
    for q, keys, vals in heads:
        await strobe(dut, 0, pack4(q[0], q[1]))
        await strobe(dut, 0, pack4(q[2], q[3]))
        for k, v in zip(keys, vals):
            await strobe(dut, 0, pack4(k[0], k[1]))
            await strobe(dut, 0, pack4(k[2], k[3]))
            st, _ = await wait_idle(dut)
            if st & 8:
                for b in v:
                    await strobe(dut, 0, b & 0xFF)
        st, uo = await wait_idle(dut)
        assert st & 2, "OUT_VALID not set"
        outs = [s8(uo)]
        for j in range(4):
            await strobe(dut, 0, 0)
            st, uo = await wait_idle(dut)
            if j < 3:
                outs.append(s8(uo))
        res.append(outs)
    return res


@cocotb.test()
async def test_bridge(dut):
    cocotb.start_soon(Clock(dut.clk_sim, 40, unit="ns").start())   # 25 MHz
    dut.spi_cs.value = 1
    dut.spi_sck.value = 0
    dut.spi_mosi.value = 0
    await Timer(20, "us")
    await xfer(dut, 0x40, 0)            # reset the core like the firmware does
    await wait_idle(dut)
    random.seed(3)
    for trial in range(6):
        H = random.randint(1, 4); N = random.randint(1, 12)
        sh = random.randint(0, 7); kthr = random.choice([0, 3, 9])
        heads = [([random.randint(-8, 7) for _ in range(4)],
                  [[random.randint(-8, 7) for _ in range(4)] for _ in range(N)],
                  [[random.randint(-128, 127) for _ in range(4)] for _ in range(N)]) for _ in range(H)]
        got = await run_heads(dut, heads, sh, kthr)
        exp = []
        for q, keys, vals in heads:
            acc, l, _ = model(q, keys, vals, sh, kthr)
            exp.append([hw_div(a, l) for a in acc])
        dut._log.info(f"trial {trial}: H={H} N={N} sh={sh} kthr={kthr} ok={got == exp}")
        assert got == exp, (got, exp)
