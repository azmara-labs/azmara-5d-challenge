"""
Negacyclic Number Theoretic Transform (NTT) for R_q = Z_q[x]/(x^n + 1), q = 3329.

The NTT is a discrete Fourier transform over Z_q: it maps a polynomial to its
"spectrum" (residues modulo the factors of x^n + 1), where multiplication is
pointwise. q - 1 = 3328 = 2^8 * 13, so Z_q has a primitive 256th root of unity
(17, as in ML-KEM). That splits x^n + 1 into m = min(n, 128) factors
x^d - psi^e (d = n / m): complete for n <= 128, degree-2 base cases at n = 256,
exactly like ML-KEM's "incomplete" NTT.

Vectorised Cooley-Tukey: x^(2h) - c = (x^h - r)(x^h + r) with r^2 = c.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

Q = 3329
ZETA_256 = 17  # primitive 256th root of unity mod 3329


@lru_cache(maxsize=None)
def _plan(n: int):
    m = min(n, 128)
    psi = pow(ZETA_256, 256 // (2 * m), Q)          # primitive 2m-th root
    pw = np.array([pow(psi, i, Q) for i in range(2 * m)], dtype=np.int64)
    levels = []                                      # per level: exponents e of c = psi^e
    exps = np.array([m], dtype=np.int64)             # x^n + 1 = x^n - psi^m
    blen = n
    while blen > n // m:
        levels.append(exps)
        half = exps // 2
        exps = np.stack([half, (half + m) % (2 * m)], axis=1).reshape(-1)
        blen //= 2
    final_exps = exps                                # odd exponents, one per factor
    fwd = [pw[e // 2][:, None] for e in levels]       # precomputed twiddles
    inv = [np.array([pow(int(pw[x // 2]), -1, Q) for x in e], dtype=np.int64)[:, None] for e in levels]
    return m, n // m, pw, levels, final_exps, fwd, inv


def ntt(a: np.ndarray) -> np.ndarray:
    """a: (..., n) -> (..., m, d) residues mod (x^d - psi^e_i)."""
    n = a.shape[-1]
    m, d, pw, levels, _, fwd, _inv = _plan(n)
    lead = a.shape[:-1]
    A = (a % Q).reshape(*lead, 1, n)
    for r in fwd:                                    # r = sqrt(psi^e) = psi^(e/2)
        h = A.shape[-1] // 2
        lo, hi = A[..., :h], A[..., h:]
        t = (r * hi) % Q
        A = np.stack([(lo + t) % Q, (lo - t) % Q], axis=-2).reshape(*lead, -1, h)
    return A


def intt(A: np.ndarray) -> np.ndarray:
    m, d, pw, levels, _, _fwd, inv = _plan(A.shape[-2] * A.shape[-1])
    lead = A.shape[:-2]
    inv2 = pow(2, -1, Q)
    for r_inv in reversed(inv):
        B, h = A.shape[-2], A.shape[-1]
        A = A.reshape(*lead, B // 2, 2, h)
        lo, hi = A[..., 0, :], A[..., 1, :]
        x0 = ((lo + hi) * inv2) % Q
        x1 = ((lo - hi) * inv2 % Q) * r_inv % Q
        A = np.concatenate([x0, x1], axis=-1)
    return A.reshape(*lead, -1) % Q


def basemul(A: np.ndarray, B: np.ndarray, n: int) -> np.ndarray:
    """Pointwise product in the NTT domain (degree-d residues mod x^d - c_i)."""
    m, d, pw, _, final_exps, _f, _i = _plan(n)
    if d == 1:
        return (A * B) % Q
    c = pw[final_exps]                                # (m,)
    out = np.zeros(np.broadcast_shapes(A.shape, B.shape), dtype=np.int64)
    for i in range(d):
        for j in range(d):
            prod = (A[..., i] * B[..., j]) % Q
            k = i + j
            if k < d:
                out[..., k] += prod
            else:
                out[..., k - d] += prod * c % Q
    return out % Q


def ntt_matvec(A_hat: np.ndarray, s_hat: np.ndarray, n: int, transpose=False) -> np.ndarray:
    """A_hat: (k, k, m, d), s_hat: (k, m, d) -> (k, m, d)."""
    M = A_hat.transpose(1, 0, 2, 3) if transpose else A_hat
    return basemul(M, s_hat[None, :, :, :], n).sum(axis=1) % Q


def ntt_inner(a_hat: np.ndarray, b_hat: np.ndarray, n: int) -> np.ndarray:
    return basemul(a_hat, b_hat, n).sum(axis=0) % Q
