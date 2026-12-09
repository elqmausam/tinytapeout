## How it works

This is the attention step of a transformer, for one query vector. The host sends the query q, then
streams the key k and value v of each token one by one. The chip keeps a running softmax so it never
has to store the tokens. At the end it outputs

    out = sum_t softmax2(q . k_t / 2^sh) * v_t

- d = 4. q and k are signed 4 bit, v and the outputs are signed 8 bit. Up to 255 tokens per head.
- softmax uses powers of 2 instead of e: w = 2^-(d/4), where d is the distance from the running max in
  quarter steps. 2^(-f/4) for f = 0..3 comes from a 4 entry table.
- When a new token beats the max, the sum of weights l and the 4 accumulators are scaled down by one
  9 cycle shift-add multiplier and a shifter that moves 1 bit per cycle.
- At the end each output is acc / l, rounded and saturated to int8, using a 9 step divider.
- `sh` (0..7) sets the temperature: logit = (q . k) / 2^sh.

**Skipping V (pruning).** After a key arrives the chip already knows the token's weight. If it is below
2^-kthr the chip leaves NEED_V low and the host doesn't send the 4 V bytes. Since the weight is rounded
down to 8 fractional bits, tokens with kthr >= 9 would add 0 anyway, so kthr = 9 skips bytes with
exactly the same result as no pruning. Smaller kthr skips more and loses some accuracy:

| kthr | sh=3: mean / max err (LSB), V skipped | sh=4: mean / max err (LSB), V skipped |
|------|------|------|
| off  | 0.86 / 5.1, 0%   | 0.74 / 3.5, 0%   |
| 9    | same as off, 49% | same as off, 11% |
| 8    | 0.90 / 5.6, 58%  | 0.76 / 4.6, 17%  |
| 6    | 1.35 / 10.0, 70% | 1.06 / 12.8, 34% |
| 4    | 2.98 / 22.7, 79% | 2.46 / 20.9, 56% |

Random data, 64 tokens. Errors are compared to an exact base 2 softmax.

**Timing (clock cycles).** Dot product + decision: 5. Each V byte: about 10. GET: 13. When the running
max changes, the rescale takes 97 to 227 cycles depending on how far it jumped.

## How to test

Pins: `ui[7:0]` data in, `uo[7:0]` result out, `uio[0]` STB, `uio[3:1]` OP (inputs),
`uio[4]` BUSY, `uio[5]` OUT_VALID, `uio[6]` ERR, `uio[7]` NEED_V (outputs).

Each command: put the data on `ui` and the op on `uio[3:1]`, wait 4 clocks, raise STB for at least 4
clocks, lower it, wait 4 clocks, then wait for BUSY to go low.

| OP | Name  | Data |
|----|-------|------|
| 0  | CFG2  | `[3:0]` kthr, 0 = no pruning |
| 1  | LOADQ | 2 bytes: {q1,q0} then {q3,q2} |
| 2  | CFG   | `[2:0]` sh, `[5:3]` heads-1 (for run mode) |
| 3  | RESET | start a new sequence (keeps CFG and CFG2) |
| 4  | PUSHK | 2 bytes: {k1,k0} then {k3,k2} |
| 5  | PUSHV | 4 bytes v0..v3, only when NEED_V = 1 |
| 6  | GET   | `[1:0]` output index. Result on `uo` with OUT_VALID high |
| 7  | RUN   | number of tokens per head (1..255), starts run mode |

Command mode, for each token: PUSHK twice, wait for BUSY low, read NEED_V, and if it is 1 send PUSHV 4
times. Then GET 0..3. ERR goes high if you push a 256th token.

Run mode: send CFG (and CFG2), then RUN with N. After that every strobe is just the next byte (keep OP
at 0): q (2 bytes), then for each token k (2 bytes) and v (4 bytes) if NEED_V = 1. After the last
token the chip divides by itself. Read `uo` while OUT_VALID = 1 and strobe to get the next output.
After 4 outputs it moves to the next head. Only `rst_n` aborts run mode.

Example (command mode): RESET, CFG 4, CFG2 9, LOADQ 0x21, LOADQ 0x43, then for each token PUSHK,
PUSHK, check NEED_V, PUSHV x4. Then GET 0 .. GET 3.

## External hardware

None. Driven from the RP2040/RP2350 on the demo board, or any microcontroller with 13 GPIOs.
