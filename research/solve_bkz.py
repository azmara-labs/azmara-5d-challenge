"""
Progressive-BKZ baseline for Azmara-5D challenge tiers (public data only). Needs fpylll,
which ships Linux wheels but no Windows wheels: run it on Linux or in CI
(.github/workflows/lattice-bench.yml).

Uses the same Kannan-embedding lattice as solve_primal.py, runs LLL, then BKZ with an
increasing block size, and after every stage tests every row with the public
verify_secret() and the published secret_key_commitment_sha256.

    python research/solve_bkz.py challenges/tier-016.json --max-block 50
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np
from fpylll import BKZ, LLL, IntegerMatrix

from solve_primal import Params, PublicKey, build_lattice, try_rows


def to_numpy(A: IntegerMatrix) -> np.ndarray:
    return np.array([[A[i, j] for j in range(A.ncols)] for i in range(A.nrows)], dtype=np.int64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tier")
    ap.add_argument("--start", type=int, default=20)
    ap.add_argument("--max-block", type=int, default=50)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--max-loops", type=int, default=8)
    ap.add_argument("--float-type", default=None,
                    help="fplll float type: double, long double, dd, qd, mpfr (default: auto). "
                         "BKZ aborts with 'infinite loop in babai' when precision is too low")
    ap.add_argument("--precision", type=int, default=0, help="bits, for mpfr only")
    ap.add_argument("--strategies", default=None,
                    help="fplll BKZ strategies JSON (the pip wheel does not ship it; see the workflow)")
    a = ap.parse_args()

    d = json.load(open(a.tier))
    par = d["params"]
    p = Params(n=par["n"], k=par["k"], q=par["q"], eta=par["eta"])
    pk = PublicKey(bytes.fromhex(d["public_key"]["rho"]),
                   [np.array(x, dtype=np.int64) for x in d["public_key"]["t"]])

    B = build_lattice(pk, p)
    dim = B.shape[0]
    A = IntegerMatrix.from_matrix(B.tolist())
    float_type = a.float_type or ("double" if dim <= 160 else "long double")
    t0 = time.time()
    LLL.reduction(A)
    stages = []

    def check(label: str):
        R = to_numpy(A)
        s = try_rows(R, pk, p)
        rec = {"stage": label, "elapsed_s": round(time.time() - t0, 1),
               "shortest_row_norm": round(float(np.sqrt((R.astype(float) ** 2).sum(1).min())), 2),
               "key_recovered": s is not None}
        if s is not None:
            c = hashlib.sha256(json.dumps([list(map(int, x)) for x in s]).encode()).hexdigest()
            rec["matches_published_commitment"] = c == d["secret_key_commitment_sha256"]
        print(json.dumps(rec), flush=True)
        stages.append(rec)
        return s is not None

    done = check("LLL")
    beta = a.start
    while not done and beta <= a.max_block:
        param = BKZ.Param(block_size=beta, strategies=a.strategies or BKZ.DEFAULT_STRATEGY, max_loops=a.max_loops,
                          flags=BKZ.MAX_LOOPS | BKZ.AUTO_ABORT)
        kw = {"precision": a.precision} if a.precision else {}
        BKZ.reduction(A, param, float_type=float_type, **kw)
        done = check(f"BKZ-{beta}")
        beta += a.step

    print(json.dumps({"tier": d["tier"], "embedding_dim": dim, "float_type": float_type,
                      "key_recovered": done, "stages": len(stages),
                      "total_s": round(time.time() - t0, 1)}), flush=True)
    return 0 if done else 3   # 3 = no key within the block limit (an uncaught crash exits 1)


if __name__ == "__main__":
    sys.exit(main())
