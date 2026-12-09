# Train a tiny character-level transformer whose attention matches the chip:
# head size 4, q/k int4, v int8, base-2 softmax on quarter steps, int8 outputs.
# Only needed if you want to retrain. Needs: pip install jax numpy
#
#   python3 train.py input.txt          -> writes weights.json
import json, math, sys, time
import numpy as np
import jax, jax.numpy as jnp

D, H, DH, L, CTX, MLP = 32, 8, 4, 2, 128, 128
SH, VS = 3, 32           # chip temperature (logit = q.k / 2^SH) and v scale (v_int = v * VS)
STEPS, BATCH, LR = 6000, 32, 3e-3

text = open(sys.argv[1] if len(sys.argv) > 1 else "input.txt").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text], dtype=np.int32)
n = int(0.95 * len(data))
train, val = data[:n], data[n:]
V = len(chars)


def ste(x, f):
    """apply f in the forward pass, identity gradient in the backward pass"""
    return x + jax.lax.stop_gradient(f(x) - x)


def init(key):
    ks = iter(jax.random.split(key, 64))
    g = lambda *s, sc=0.02: jax.random.normal(next(ks), s) * sc
    p = {"tok": g(V, D), "pos": g(CTX, D), "lnf_g": jnp.ones(D), "lnf_b": jnp.zeros(D),
         "out": g(D, V), "out_b": jnp.zeros(V), "layers": []}
    for _ in range(L):
        p["layers"].append({
            "ln1_g": jnp.ones(D), "ln1_b": jnp.zeros(D),
            "wq": g(D, D, sc=0.3), "wk": g(D, D, sc=0.3), "wv": g(D, D, sc=0.05),
            "wo": g(D, D), "bo": jnp.zeros(D),
            "ln2_g": jnp.ones(D), "ln2_b": jnp.zeros(D),
            "w1": g(D, MLP), "b1": jnp.zeros(MLP), "w2": g(MLP, D), "b2": jnp.zeros(D)})
    return p


def ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * g + b


def chip_attention(q, k, v):
    # q, k, v: (B, T, H, DH) floats -> output like the chip, (B, T, H, DH)
    qi = ste(jnp.clip(q, -8, 7), jnp.round)
    ki = ste(jnp.clip(k, -8, 7), jnp.round)
    vi = ste(jnp.clip(v * VS, -128, 127), jnp.round)
    s = jnp.einsum("bthd,bshd->bhts", qi, ki)
    x = ste(s * 4 / 2 ** SH, jnp.floor) / 4          # logit in log2 units, quarter steps
    T = q.shape[1]
    mask = jnp.tril(jnp.ones((T, T), bool))
    x = jnp.where(mask, x, -1e9)
    w = jnp.exp2(x - x.max(-1, keepdims=True))
    w = w / w.sum(-1, keepdims=True)
    o = jnp.einsum("bhts,bshd->bthd", w, vi)
    o = ste(jnp.clip(o, -128, 127), jnp.round)
    return o / VS


def forward(p, idx):
    B, T = idx.shape
    x = p["tok"][idx] + p["pos"][:T]
    for ly in p["layers"]:
        h = ln(x, ly["ln1_g"], ly["ln1_b"])
        q = (h @ ly["wq"]).reshape(B, T, H, DH)
        k = (h @ ly["wk"]).reshape(B, T, H, DH)
        v = (h @ ly["wv"]).reshape(B, T, H, DH)
        a = chip_attention(q, k, v).reshape(B, T, D)
        x = x + a @ ly["wo"] + ly["bo"]
        h = ln(x, ly["ln2_g"], ly["ln2_b"])
        x = x + jax.nn.relu(h @ ly["w1"] + ly["b1"]) @ ly["w2"] + ly["b2"]
    x = ln(x, p["lnf_g"], p["lnf_b"])
    return x @ p["out"] + p["out_b"]


def loss_fn(p, xb, yb):
    logits = forward(p, xb)
    lp = jax.nn.log_softmax(logits)
    return -jnp.take_along_axis(lp, yb[..., None], -1).mean()


def batch(src, rng):
    ix = rng.integers(0, len(src) - CTX - 1, BATCH)
    x = np.stack([src[i:i + CTX] for i in ix])
    y = np.stack([src[i + 1:i + CTX + 1] for i in ix])
    return jnp.array(x), jnp.array(y)


def adam_update(p, g, m, v, t, lr):
    b1, b2, wd = 0.9, 0.99, 0.01
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
    mh = jax.tree.map(lambda m: m / (1 - b1 ** t), m)
    vh = jax.tree.map(lambda v: v / (1 - b2 ** t), v)
    p = jax.tree.map(lambda p, mh, vh: p - lr * (mh / (jnp.sqrt(vh) + 1e-8) + wd * p), p, mh, vh)
    return p, m, v


@jax.jit
def step(p, m, v, t, lr, xb, yb):
    l, g = jax.value_and_grad(loss_fn)(p, xb, yb)
    p, m, v = adam_update(p, g, m, v, t, lr)
    return p, m, v, l


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    p = init(jax.random.PRNGKey(0))
    m = jax.tree.map(jnp.zeros_like, p)
    v = jax.tree.map(jnp.zeros_like, p)
    eval_loss = jax.jit(loss_fn)
    t0 = time.time()
    for i in range(1, STEPS + 1):
        lr = LR * min(1, i / 200) * (0.5 * (1 + math.cos(math.pi * i / STEPS)) * 0.9 + 0.1)
        xb, yb = batch(train, rng)
        p, m, v, l = step(p, m, v, i, lr, xb, yb)
        if i % 500 == 0 or i == STEPS:
            vl = np.mean([float(eval_loss(p, *batch(val, rng))) for _ in range(10)])
            print(f"step {i:5d}  train {float(l):.3f}  val {vl:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    tolist = lambda a: np.round(np.asarray(a, dtype=np.float64), 6).tolist()
    out = {"chars": chars, "D": D, "H": H, "DH": DH, "L": L, "CTX": CTX, "SH": SH, "VS": VS,
           "params": jax.tree.map(tolist, p)}
    json.dump(out, open("weights.json", "w"))
    print("wrote weights.json")
