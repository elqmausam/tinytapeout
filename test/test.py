# SPDX-License-Identifier: Apache-2.0
# tests for tt_um_kureshi_attention. model() below matches the rtl bit for bit
import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge

LUT = [256, 215, 181, 152]
OP_CFG2, OP_LOADQ, OP_CFG, OP_RESET, OP_PUSHK, OP_PUSHV, OP_GET, OP_RUN = range(8)


def pack4(a, b):
    return ((b & 0xF) << 4) | (a & 0xF)


def model(q, keys, vals, sh, kthr):
    """Returns (acc, l, need_v flags per token)."""
    m = None; l = 0; acc = [0] * 4; need = []
    for k, v in zip(keys, vals):
        s = sum(a * b for a, b in zip(q, k))
        x = (s * 4) >> sh
        if m is None:
            m = x; w = 256
        elif x > m:
            d = x - m; f = LUT[d & 3]; n = d >> 2
            l = (l * f) >> (8 + n); acc = [(a * f) >> (8 + n) for a in acc]
            m = x; w = 256
        else:
            d = m - x
            if kthr and (d >> 2) >= kthr:
                need.append(False)
                continue
            w = LUT[d & 3] >> (d >> 2)
        need.append(True)
        acc = [a + w * vi for a, vi in zip(acc, v)]; l += w
    return acc, l, need


def hw_div(a, l):
    if l == 0:
        return 0
    sign = a < 0
    q = (abs(a) + (l >> 1)) // l
    q = -min(q, 128) if sign else min(q, 127)
    return q & 0xFF


def expected(q, keys, vals, sh, kthr):
    acc, l, need = model(q, keys, vals, sh, kthr)
    return [hw_div(a, l) for a in acc], need


def flag(dut, bit):
    return (int(dut.uio_out.value) >> bit) & 1


async def wait_flag(dut, bit, value, timeout=20000):
    for _ in range(timeout):
        if flag(dut, bit) == value:
            return
        await RisingEdge(dut.clk)
    raise TimeoutError(f"uio_out[{bit}] never became {value}")


async def strobe(dut, op, data):
    dut.ui_in.value = data
    dut.uio_in.value = op << 1
    await ClockCycles(dut.clk, 4)
    dut.uio_in.value = (op << 1) | 1
    await ClockCycles(dut.clk, 8)
    dut.uio_in.value = op << 1
    await ClockCycles(dut.clk, 4)


async def cmd(dut, op, data=0):
    await strobe(dut, op, data)
    await wait_flag(dut, 4, 0)          # wait for BUSY low


async def setup(dut):
    clock = Clock(dut.clk, 100, unit="ns")   # 10 MHz
    cocotb.start_soon(clock.start())
    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 10)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 5)


def rand_head(n):
    q = [random.randint(-8, 7) for _ in range(4)]
    keys = [[random.randint(-8, 7) for _ in range(4)] for _ in range(n)]
    vals = [[random.randint(-128, 127) for _ in range(4)] for _ in range(n)]
    return q, keys, vals


@cocotb.test()
async def test_command_mode_with_pruning(dut):
    """Per-op interface incl. NEED_V pin; GET is repeatable."""
    random.seed(1)
    await setup(dut)
    pruned_total = 0
    for n, sh, kthr in [(1, 4, 0), (4, 3, 0), (12, 5, 0), (40, 3, 8), (40, 3, 6), (40, 4, 4)]:
        q, keys, vals = rand_head(n)
        exp, need = expected(q, keys, vals, sh, kthr)
        await cmd(dut, OP_RESET)
        await cmd(dut, OP_CFG, sh)
        await cmd(dut, OP_CFG2, kthr)
        await cmd(dut, OP_LOADQ, pack4(q[0], q[1]))
        await cmd(dut, OP_LOADQ, pack4(q[2], q[3]))
        for k, v, nd in zip(keys, vals, need):
            await cmd(dut, OP_PUSHK, pack4(k[0], k[1]))
            await cmd(dut, OP_PUSHK, pack4(k[2], k[3]))
            assert flag(dut, 7) == int(nd), "NEED_V pin mismatch"
            if nd:
                for x in v:
                    await cmd(dut, OP_PUSHV, x & 0xFF)
            else:
                pruned_total += 1
            assert flag(dut, 7) == 0, "NEED_V must clear after token"
        for rep in range(2):                           # GET twice: result must be repeatable
            for i in range(4):
                await cmd(dut, OP_GET, i)
                assert flag(dut, 5) == 1, "OUT_VALID not set"
                assert int(dut.uo_out.value) == exp[i], f"n={n} sh={sh} kthr={kthr} out[{i}]"
    dut._log.info(f"tokens pruned (V bytes skipped): {pruned_total}")
    assert pruned_total > 0, "pruning never triggered in test"


@cocotb.test()
async def test_run_mode_multi_head(dut):
    """Persistent run mode with pruning: one RUN command, host only streams bytes."""
    random.seed(2)
    await setup(dut)
    for heads, n, sh, kthr in [(1, 1, 4, 0), (2, 5, 4, 0), (4, 6, 3, 0), (3, 30, 3, 6)]:
        await cmd(dut, OP_RESET)
        await cmd(dut, OP_CFG, ((heads - 1) << 3) | sh)
        await cmd(dut, OP_CFG2, kthr)
        await cmd(dut, OP_RUN, n)
        for _ in range(heads):
            q, keys, vals = rand_head(n)
            exp, need = expected(q, keys, vals, sh, kthr)
            for b in (pack4(q[0], q[1]), pack4(q[2], q[3])):
                await wait_flag(dut, 4, 0)
                await strobe(dut, 0, b)
            for k, v, nd in zip(keys, vals, need):
                for b in (pack4(k[0], k[1]), pack4(k[2], k[3])):
                    await wait_flag(dut, 4, 0)
                    await strobe(dut, 0, b)
                await wait_flag(dut, 4, 0)
                assert flag(dut, 7) == int(nd), "NEED_V pin mismatch (run mode)"
                if nd:
                    for x in v:
                        await wait_flag(dut, 4, 0)
                        await strobe(dut, 0, x & 0xFF)
            for i in range(4):
                await wait_flag(dut, 4, 0)
                assert flag(dut, 5) == 1, "OUT_VALID expected"
                assert int(dut.uo_out.value) == exp[i], f"heads={heads} n={n} out[{i}]"
                await strobe(dut, 0, 0)             # pop
        await ClockCycles(dut.clk, 20)
        assert flag(dut, 4) == 0 and flag(dut, 5) == 0 and flag(dut, 7) == 0, "run mode did not finish"


@cocotb.test()
async def test_token_overflow_flag(dut):
    """A 256th token sets ERR and is ignored."""
    await setup(dut)
    await cmd(dut, OP_RESET)
    await cmd(dut, OP_LOADQ, 0x21); await cmd(dut, OP_LOADQ, 0x43)
    for _ in range(256):
        await cmd(dut, OP_PUSHK, 0x21); await cmd(dut, OP_PUSHK, 0x43)
        if flag(dut, 7):
            for x in (10, 0xEC, 30, 0xD8):
                await cmd(dut, OP_PUSHV, x)
    assert flag(dut, 6) == 1, "ERR flag should be set after 256 tokens"


@cocotb.test()
async def test_latency_report(dut):
    """Logs busy-burst lengths (clock cycles) for one token and one GET. Informational."""
    await setup(dut)
    bursts = []
    state = {"run": 0}

    async def monitor():
        while True:
            await RisingEdge(dut.clk)
            if flag(dut, 4):
                state["run"] += 1
            elif state["run"]:
                bursts.append(state["run"]); state["run"] = 0

    cocotb.start_soon(monitor())
    await cmd(dut, OP_RESET)
    await cmd(dut, OP_LOADQ, 0x21); await cmd(dut, OP_LOADQ, 0x43)
    await cmd(dut, OP_PUSHK, 0x21); await cmd(dut, OP_PUSHK, 0x43)      # dot + decide
    for x in (10, 0xEC, 30, 0xD8):
        await cmd(dut, OP_PUSHV, x)                                      # 4 V bytes
    n_before = len(bursts)
    await cmd(dut, OP_GET, 0)
    await ClockCycles(dut.clk, 5)
    dut._log.info(f"busy bursts (cycles): {bursts[:n_before]} | GET: {bursts[n_before:]}")


@cocotb.test()
async def test_worst_case_acc(dut):
    """255 tokens all at the max logit, v = -128 / 127. acc gets close to the 24 bit limit."""
    await setup(dut)
    for vv in (-128, 127):
        q = [-8] * 4
        keys = [[-8] * 4] * 255
        vals = [[vv] * 4] * 255
        exp, _ = expected(q, keys, vals, 0, 0)
        await cmd(dut, OP_RESET)
        await cmd(dut, OP_CFG, 0)
        await cmd(dut, OP_CFG2, 0)
        await cmd(dut, OP_LOADQ, pack4(q[0], q[1]))
        await cmd(dut, OP_LOADQ, pack4(q[2], q[3]))
        for k, v in zip(keys, vals):
            await cmd(dut, OP_PUSHK, pack4(k[0], k[1]))
            await cmd(dut, OP_PUSHK, pack4(k[2], k[3]))
            for x in v:
                await cmd(dut, OP_PUSHV, x & 0xFF)
        for i in range(4):
            await cmd(dut, OP_GET, i)
            assert int(dut.uo_out.value) == exp[i], f"v={vv} out[{i}]"
