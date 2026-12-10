# Checks the real FPGA against the Python model of the chip with random data.
#   python3 hwtest.py --port /dev/ttyACM0
import argparse, random, time
from chip import Board

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--runs", type=int, default=50)
args = ap.parse_args()

hw = Board("serial", args.port)
gold = Board("golden")
print("connected, FPGA reset ok")

# 1. single strobes: CFG and CFG2 should never set BUSY or ERR
for line in ("s 2 3\n", "s 0 0\n", "p\n"):
    r = (hw.link.command(line, timeout=5) or "timeout -").split()
    print(f"{line.strip():8s} -> uo={r[0]} flags={r[1]}")

# 2. random multi-head runs
random.seed(42)
bad = 0
t0 = time.time()
for i in range(args.runs):
    H = random.randint(1, 8); N = random.randint(1, 64)
    sh = random.randint(0, 7); kthr = random.choice([0, 3, 9])
    heads = [([random.randint(-8, 7) for _ in range(4)],
              [[random.randint(-8, 7) for _ in range(4)] for _ in range(N)],
              [[random.randint(-128, 127) for _ in range(4)] for _ in range(N)]) for _ in range(H)]
    a = hw.run_heads(heads, sh, kthr)
    b = gold.run_heads(heads, sh, kthr)
    if a != b:
        bad += 1
        print(f"MISMATCH run {i}: H={H} N={N} sh={sh} kthr={kthr}\n  fpga   {a}\n  golden {b}")
dt = time.time() - t0
print(f"\n{args.runs} runs, {bad} mismatches, {hw.bytes_sent} bytes sent, "
      f"{hw.v_skipped} V bytes skipped, {dt:.1f} s")
print("PASS" if bad == 0 and hw.bytes_sent == gold.bytes_sent else "FAIL")
