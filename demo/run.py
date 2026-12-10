# Tiny transformer that does every attention step on the chip.
# Plain Python, no packages needed. Examples:
#
#   python3 run.py                          # generate text, attention on the Verilog (needs ./board)
#   python3 run.py --backend golden         # same, using the Python model of the chip
#   python3 run.py --check                  # run both and stop if they ever differ
#   python3 run.py --prompt "ROMEO:" --n 100 --kthr 0
#   python3 run.py --backend serial --port /dev/ttyACM0   # attention on the real FPGA (LILYGO T-FPGA)
import argparse, json, math, os, random, sys, time
from chip import Board

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="rtl", choices=["rtl", "golden", "serial"])
ap.add_argument("--port", default="/dev/ttyACM0", help="serial port of the T-FPGA (serial backend)")
ap.add_argument("--check", action="store_true", help="also run the golden model and compare")
ap.add_argument("--prompt", default="ROMEO:\n")
ap.add_argument("--n", type=int, default=80, help="characters to generate")
ap.add_argument("--kthr", type=int, default=9, help="pruning threshold, 9 = lossless, 0 = off")
ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
W = json.load(open(os.path.join(here, "weights.json")))
P = W["params"]
D, H, DH, L, CTX, SH, VS = (W[k] for k in ("D", "H", "DH", "L", "CTX", "SH", "VS"))
chars = W["chars"]
stoi = {c: i for i, c in enumerate(chars)}


# --- small helpers on plain lists ---
def matvec(x, M):                       # x[len(M)] @ M[len(M)][cols]
    cols = len(M[0])
    out = [0.0] * cols
    for xi, row in zip(x, M):
        if xi:
            for j in range(cols):
                out[j] += xi * row[j]
    return out


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def layernorm(x, g, b):
    m = sum(x) / len(x)
    v = sum((t - m) ** 2 for t in x) / len(x)
    s = 1 / math.sqrt(v + 1e-5)
    return [(t - m) * s * gi + bi for t, gi, bi in zip(x, g, b)]


def qint(x, lo, hi):
    return max(lo, min(hi, round(x)))


# --- the model ---
board = Board(args.backend, args.port)
ref = Board("golden") if args.check else None
kcache = [[] for _ in range(L)]         # kcache[layer][t][head] = [4 x int4]
vcache = [[] for _ in range(L)]         # vcache[layer][t][head] = [4 x int8]
chip_calls = 0


def forward(c, t):
    """feed one character at position t, return next-char logits"""
    global chip_calls
    x = add(P["tok"][stoi[c]], P["pos"][t])
    for li, ly in enumerate(P["layers"]):
        h = layernorm(x, ly["ln1_g"], ly["ln1_b"])
        q, k, v = matvec(h, ly["wq"]), matvec(h, ly["wk"]), matvec(h, ly["wv"])
        qi = [[qint(q[hh * DH + d], -8, 7) for d in range(DH)] for hh in range(H)]
        kcache[li].append([[qint(k[hh * DH + d], -8, 7) for d in range(DH)] for hh in range(H)])
        vcache[li].append([[qint(v[hh * DH + d] * VS, -128, 127) for d in range(DH)] for hh in range(H)])

        heads = [(qi[hh], [kt[hh] for kt in kcache[li]], [vt[hh] for vt in vcache[li]]) for hh in range(H)]
        out = board.run_heads(heads, SH, args.kthr)          # <- the chip does this
        chip_calls += 1
        if ref is not None:
            exp = ref.run_heads(heads, SH, args.kthr)
            if out != exp:
                sys.exit(f"\nMISMATCH at pos {t} layer {li}:\n chip   {out}\n golden {exp}")

        a = [o / VS for head in out for o in head]
        x = add(x, add(matvec(a, ly["wo"]), ly["bo"]))
        h = layernorm(x, ly["ln2_g"], ly["ln2_b"])
        f = [max(0.0, z) for z in add(matvec(h, ly["w1"]), ly["b1"])]
        x = add(x, add(matvec(f, ly["w2"]), ly["b2"]))
    x = layernorm(x, P["lnf_g"], P["lnf_b"])
    return add(matvec(x, P["out"]), P["out_b"])


def sample(logits):
    if args.temp <= 0:
        return max(range(len(logits)), key=logits.__getitem__)
    m = max(logits)
    p = [math.exp((z - m) / args.temp) for z in logits]
    return random.choices(range(len(p)), weights=p)[0]


random.seed(args.seed)
prompt = "".join(c for c in args.prompt if c in stoi) or "\n"
n = min(args.n, CTX - len(prompt))
print(f"backend: {args.backend}{' (checked against golden)' if args.check else ''}, "
      f"kthr={args.kthr}, sh={SH}, {L} layers x {H} heads, head size {DH}\n")
print(prompt, end="", flush=True)

t0 = time.time()
for t, c in enumerate(prompt):
    logits = forward(c, t)
for t in range(len(prompt), len(prompt) + n):
    c = chars[sample(logits)]
    print(c, end="", flush=True)
    if t + 1 < len(prompt) + n:
        logits = forward(c, t)
dt = time.time() - t0
board.close()

total_v = board.bytes_sent + board.v_skipped
print("\n\n--- stats ---")
print(f"attention runs on chip : {chip_calls} ({chip_calls * H} heads)")
print(f"bytes sent to chip     : {board.bytes_sent}")
print(f"V bytes skipped        : {board.v_skipped} ({100 * board.v_skipped / max(total_v, 1):.1f}% of all bytes)")
if args.backend == "rtl":
    print(f"chip clock cycles      : {board.cycles} ({board.cycles / 10e6 * 1000:.0f} ms at 10 MHz)")
if args.check:
    print("golden check           : every output matched")
print(f"wall time              : {dt:.1f} s")
