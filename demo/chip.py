# Talks to the attention chip. Two backends:
#   Board("rtl")    - the real Verilog, running in Verilator through ./board
#   Board("golden") - the bit-exact Python model of the chip (same as test/test.py)
# Both use run mode: one RUN per layer does all heads.
import os, subprocess

LUT = [256, 215, 181, 152]
OP_CFG2, OP_CFG, OP_RUN, OP_DATA = 0, 2, 7, 0


def pack4(a, b):
    return ((b & 0xF) << 4) | (a & 0xF)


def s8(b):
    return b - 256 if b > 127 else b


def model(q, keys, vals, sh, kthr):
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
    q = (abs(a) + (l >> 1)) // l
    return -min(q, 128) if a < 0 else min(q, 127)


class Board:
    def __init__(self, backend="rtl"):
        self.backend = backend
        self.bytes_sent = 0      # bytes the host had to send
        self.v_skipped = 0       # V bytes saved by pruning
        self.cycles = 0          # chip clock cycles (rtl only)
        if backend == "rtl":
            exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "board")
            if not os.path.exists(exe):
                raise SystemExit("board not built: run 'make' in the demo folder first")
            self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True, bufsize=1)

    # send several strobes, then read all the replies
    def _strobes(self, cmds):
        self.p.stdin.write("".join(f"s {op} {d}\n" for op, d in cmds))
        self.p.stdin.flush()
        out = []
        for _ in cmds:
            line = self.p.stdout.readline().split()
            if len(line) != 3:
                raise RuntimeError(f"board said: {line}")
            uo, flags, cyc = map(int, line)
            out.append((uo, flags))
            self.cycles = cyc
        return out

    def run_heads(self, heads, sh, kthr):
        """heads: list of (q[4], keys[N][4], vals[N][4]), all with the same N.
        Returns the 4 int8 outputs for each head."""
        n = len(heads[0][1])
        if self.backend == "golden":
            res = []
            for q, keys, vals in heads:
                acc, l, need = model(q, keys, vals, sh, kthr)
                res.append([hw_div(a, l) for a in acc])
                self.bytes_sent += 2 + 2 * n + 4 * sum(need)
                self.v_skipped += 4 * need.count(False)
            return res

        self._strobes([(OP_CFG, sh | ((len(heads) - 1) << 3)), (OP_CFG2, kthr), (OP_RUN, n)])
        res = []
        for q, keys, vals in heads:
            self._strobes([(OP_DATA, pack4(q[0], q[1])), (OP_DATA, pack4(q[2], q[3]))])
            self.bytes_sent += 2
            for i, (k, v) in enumerate(zip(keys, vals)):
                last = self._strobes([(OP_DATA, pack4(k[0], k[1])), (OP_DATA, pack4(k[2], k[3]))])[-1]
                self.bytes_sent += 2
                if last[1] & 8:                                   # NEED_V
                    last = self._strobes([(OP_DATA, b & 0xFF) for b in v])[-1]
                    self.bytes_sent += 4
                else:
                    self.v_skipped += 4
            if not last[1] & 2:
                raise RuntimeError("OUT_VALID not set after the last token")
            outs = [s8(last[0])]
            pops = self._strobes([(OP_DATA, 0)] * 4)               # 4 pops; first 3 give out1..3
            outs += [s8(uo) for uo, _ in pops[:3]]
            res.append(outs)
        return res

    def close(self):
        if self.backend == "rtl":
            self.p.stdin.write("q\n"); self.p.stdin.flush(); self.p.wait()
