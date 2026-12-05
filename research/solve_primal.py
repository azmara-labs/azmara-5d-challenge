"""
Own-attack baseline for Azmara-5D challenge tiers (public data only).

Primal attack: public key (rho, t) gives t = A*s + e over Z_q (N = k*n equations).
Build the Kannan-embedding lattice with rows
    (e_i | M[:, i] | 0)   i < N       (M = matrix of x -> A*x, negacyclic blocks)
    (0   | q * e_j | 0)   j < N
    (0   | -t      | 1)
Combination s, k, 1 gives (s | A s - t + qk | 1) = (s | -e | 1), a vector of norm ~ sqrt(2N+1).
Reduce with LLL (own float64 numpy implementation, no fpylll available on this box) and
test every row (and its negation) with the repo's public verify_secret().
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlwe5d import Params, PublicKey, expand_A, verify_secret  # noqa: E402


def mult_matrix(a: np.ndarray, n: int, q: int) -> np.ndarray:
    """n x n matrix C with (C @ x) = a*x in Z_q[x]/(x^n+1)."""
    C = np.zeros((n, n), dtype=np.int64)
    for j in range(n):          # column j = a * x^j
        for i in range(n):
            idx = i - j
            C[i, j] = a[idx] if idx >= 0 else -a[idx + n]
    return C % q


def build_lattice(pk: PublicKey, p: Params) -> np.ndarray:
    n, k, q = p.n, p.k, p.q
    N = n * k
    A = expand_A(pk.rho, p)
    M = np.zeros((N, N), dtype=np.int64)
    for i in range(k):
        for j in range(k):
            M[i * n:(i + 1) * n, j * n:(j + 1) * n] = mult_matrix(A[i][j], n, q)
    t = np.concatenate([np.asarray(x, dtype=np.int64) for x in pk.t])
    dim = 2 * N + 1
    B = np.zeros((dim, dim), dtype=np.int64)
    for i in range(N):
        B[i, i] = 1
        B[i, N:2 * N] = M[:, i]
    for j in range(N):
        B[N + j, N + j] = q
    B[2 * N, N:2 * N] = (-t) % q
    B[2 * N, 2 * N] = 1
    return B


def lll(Bi: np.ndarray, delta: float = 0.99) -> np.ndarray:
    Bi = Bi.copy()
    n = len(Bi)
    Bf = Bi.astype(np.float64)
    bstar = np.zeros_like(Bf)
    bb = np.zeros(n)
    mu = np.eye(n)
    bstar[0] = Bf[0]
    bb[0] = bstar[0] @ bstar[0]
    k = 1
    while k < n:
        Bf[k] = Bi[k]
        mu[k, :k] = (bstar[:k] @ Bf[k]) / bb[:k]
        for j in range(k - 1, -1, -1):
            r = np.rint(mu[k, j])
            if r != 0:
                Bi[k] -= int(r) * Bi[j]
                mu[k, :j] -= r * mu[j, :j]
                mu[k, j] -= r
        Bf[k] = Bi[k]
        bstar[k] = Bf[k] - mu[k, :k] @ bstar[:k]
        bb[k] = bstar[k] @ bstar[k]
        if bb[k] >= (delta - mu[k, k - 1] ** 2) * bb[k - 1]:
            k += 1
        else:
            Bi[[k, k - 1]] = Bi[[k - 1, k]]
            Bf[[k, k - 1]] = Bf[[k - 1, k]]
            if k - 1 == 0:
                bstar[0] = Bf[0]
                bb[0] = bstar[0] @ bstar[0]
                k = 1
            else:
                k -= 1
    return Bi


def try_rows(R: np.ndarray, pk: PublicKey, p: Params):
    N = p.n * p.k
    for row in R:
        for sign in (1, -1):
            if row[2 * N] == sign:           # last coordinate +-1
                s_flat = row[:N] * sign
                if np.abs(s_flat).max() <= p.eta:
                    s = [s_flat[i * p.n:(i + 1) * p.n] for i in range(p.k)]
                    if verify_secret(pk, s, p):
                        return s
    return None


def main(path: str):
    d = json.load(open(path))
    par = d["params"]
    p = Params(n=par["n"], k=par["k"], q=par["q"], eta=par["eta"])
    pk = PublicKey(bytes.fromhex(d["public_key"]["rho"]),
                   [np.array(x, dtype=np.int64) for x in d["public_key"]["t"]])
    t0 = time.time()
    B = build_lattice(pk, p)
    t1 = time.time()
    R = lll(B)
    t2 = time.time()
    s = try_rows(R, pk, p)
    ok = s is not None
    commit_ok = None
    if ok:
        c = hashlib.sha256(json.dumps([list(map(int, x)) for x in s]).encode()).hexdigest()
        commit_ok = (c == d["secret_key_commitment_sha256"])
    print(json.dumps({
        "tier": d["tier"], "lattice_dim": par["lattice_dim"], "embedding_dim": B.shape[0],
        "build_s": round(t1 - t0, 2), "lll_s": round(t2 - t1, 2),
        "key_recovered": ok, "matches_published_commitment": commit_ok,
        "shortest_row_norm": round(float(np.sqrt((R.astype(float) ** 2).sum(1).min())), 2),
    }))


if __name__ == "__main__":
    main(sys.argv[1])
