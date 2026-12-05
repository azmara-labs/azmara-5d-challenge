"""Benchmark: schoolbook (np.convolve) vs NTT for the rank-5 matrix-vector product A*s,
and full KEM encaps/decaps. Also cross-checks that both paths give identical results
and that the published v1.1 challenge files still verify."""
import json
import time

import numpy as np

import mlwe5d
from mlwe5d import Params, expand_A, cbd_vec, matvec, matvec_schoolbook, verify_secret, PublicKey
from kem5d import kem_keygen, kem_encaps, kem_decaps


def timeit(fn, reps):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1e3


print(f"{'n':>4} {'dim':>5} {'schoolbook A*s':>15} {'NTT A*s':>10} {'speed-up':>9}  equal")
rows = []
for n in (16, 64, 128, 256):
    p = Params(n=n)
    A = expand_A(b"\x01" * 32, p)
    s = cbd_vec(p)
    same = all(np.array_equal(x, y) for x, y in zip(matvec(A, s, p), matvec_schoolbook(A, s, p)))
    reps = 200 if n < 128 else 50
    t_sb = timeit(lambda: matvec_schoolbook(A, s, p), reps)
    t_ntt = timeit(lambda: matvec(A, s, p), reps)
    rows.append((n, p.lattice_dim, t_sb, t_ntt))
    print(f"{n:>4} {p.lattice_dim:>5} {t_sb:>12.3f} ms {t_ntt:>7.3f} ms {t_sb / t_ntt:>8.1f}x  {same}")

print("\nFull KEM at n=256 (dim 1280):")
p = Params(n=256)
pk, ksk = kem_keygen(p)
enc, k = kem_encaps(pk, p)
for label, flag in (("schoolbook", False), ("NTT", True)):
    mlwe5d.USE_NTT = flag
    te = timeit(lambda: kem_encaps(pk, p), 20)
    td = timeit(lambda: kem_decaps(ksk, enc, p), 20)
    assert kem_decaps(ksk, enc, p) == k
    print(f"  {label:<10} encaps {te:7.2f} ms   decaps {td:7.2f} ms")
mlwe5d.USE_NTT = True

print("\nPublished v1.1 tiers still verify under NTT:")
for n in (4, 8, 16, 32, 64, 128, 256):
    pub = json.load(open(f"challenges/tier-{n:03d}.json"))
    priv = json.load(open(f"private/tier-{n:03d}.json"))
    pk = PublicKey(bytes.fromhex(pub["public_key"]["rho"]), [np.array(x) for x in pub["public_key"]["t"]])
    print(f"  n={n:<4} {verify_secret(pk, priv['s'], Params(n=n))}")

json.dump([{"n": n, "dim": d, "schoolbook_ms": a, "ntt_ms": b} for n, d, a, b in rows],
          open("bench_results.json", "w"), indent=1)
