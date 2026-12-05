"""Compare backends for the rank-5 product A*s at n=256 (lattice dim 1280):
NumPy schoolbook, NumPy NTT, Numba-JIT NTT, and PyTorch (CPU) if installed.
Run from the repo root:  python research/bench_backends.py"""
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import ntt
from mlwe5d import Params, expand_A, cbd_vec, matvec, matvec_schoolbook

Q = 3329
N, K = 256, 5
p = Params(n=N)
A = np.array([[np.asarray(a) for a in row] for row in expand_A(b"\x01" * 32, p)], dtype=np.int64)
s = np.array(cbd_vec(p), dtype=np.int64) % Q
ref = np.array(matvec_schoolbook(list(map(list, A)), list(s), p))


def bench(name, fn, reps=200):
    out = fn()
    ok = np.array_equal(np.asarray(out) % Q, ref)
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ms = (time.perf_counter() - t0) / reps * 1e3
    print(f"  {name:<28} {ms:8.3f} ms   correct={ok}")
    return ms


print(f"A*s, k={K}, n={N}")
results = {}
results["numpy schoolbook"] = bench("NumPy schoolbook (convolve)", lambda: matvec_schoolbook(list(map(list, A)), list(s), p), 50)
results["numpy ntt"] = bench("NumPy NTT", lambda: matvec(list(map(list, A)), list(s), p), 50)

# ---------------- Numba
try:
    import numba as nb

    m, d, pw, levels, final_exps, fwd, inv = ntt._plan(N)
    FWD = [f.ravel().astype(np.int64) for f in fwd]
    INV = [x.ravel().astype(np.int64) for x in inv]
    CF = pw[final_exps].astype(np.int64)
    INV2 = pow(2, -1, Q)

    @nb.njit(cache=True)
    def ntt_nb(a, tw):
        a = a.copy()
        n = a.shape[0]
        h = n
        for lvl in range(len(tw)):
            h //= 2
            r = tw[lvl]
            for b in range(r.shape[0]):
                base = b * 2 * h
                rb = r[b]
                for i in range(h):
                    t = (rb * a[base + h + i]) % Q
                    lo = a[base + i]
                    a[base + i] = (lo + t) % Q
                    a[base + h + i] = (lo - t) % Q
        return a

    @nb.njit(cache=True)
    def intt_nb(a, tw):
        a = a.copy()
        n = a.shape[0]
        nl = len(tw)
        h = n >> nl
        for lvl in range(nl - 1, -1, -1):
            r = tw[lvl]
            for b in range(r.shape[0]):
                base = b * 2 * h
                rb = r[b]
                for i in range(h):
                    lo = a[base + i]
                    hi = a[base + h + i]
                    a[base + i] = ((lo + hi) * INV2) % Q
                    a[base + h + i] = (((lo - hi) * INV2) % Q * rb) % Q
            h *= 2
        return a

    @nb.njit(cache=True)
    def matvec_nb(A, s, fw, iv, cf):
        k, n = s.shape
        sh = np.empty_like(s)
        for j in range(k):
            sh[j] = ntt_nb(s[j], fw)
        out = np.zeros((k, n), dtype=np.int64)
        for i in range(k):
            acc = np.zeros(n, dtype=np.int64)
            for j in range(k):
                ah = ntt_nb(A[i, j], fw)
                for t in range(n // 2):          # degree-2 base multiplication
                    a0, a1 = ah[2 * t], ah[2 * t + 1]
                    b0, b1 = sh[j, 2 * t], sh[j, 2 * t + 1]
                    acc[2 * t] += (a0 * b0 + (a1 * b1 % Q) * cf[t]) % Q
                    acc[2 * t + 1] += (a0 * b1 + a1 * b0) % Q
            out[i] = intt_nb(acc % Q, iv)
        return out

    from numba.typed import List
    fw, iv = List(FWD), List(INV)
    results["numba ntt"] = bench("Numba-JIT NTT", lambda: matvec_nb(A, s, fw, iv, CF), 500)
except ImportError:
    print("  Numba not installed")

# ---------------- PyTorch
try:
    import torch

    At = torch.tensor(A)
    st = torch.tensor(s)

    def torch_schoolbook():
        # negacyclic convolution of all k*k pairs as one batched outer-product sum
        outer = At.unsqueeze(-1) * st.unsqueeze(0).unsqueeze(-2)          # (k,k,n,n): a_i * b_j
        idx = torch.arange(N)
        deg = idx[:, None] + idx[None, :]
        sign = torch.where(deg >= N, -1, 1)
        contrib = (outer * sign) % Q
        res = torch.zeros(K, N, dtype=torch.int64)
        flat = (deg % N).reshape(-1)
        summed = contrib.sum(1).reshape(K, -1) % Q                         # sum over j
        res.index_add_(1, flat, summed)
        return (res % Q).numpy()

    torch.set_num_threads(1)
    results["torch"] = bench("PyTorch CPU (batched)", torch_schoolbook, 50)
except ImportError:
    print("  PyTorch not installed")

base = results["numpy schoolbook"]
print("\nSpeed-up vs NumPy schoolbook:")
for k_, v in results.items():
    print(f"  {k_:<20} {base / v:6.1f}x")
