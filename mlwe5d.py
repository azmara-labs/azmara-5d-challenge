"""
Azmara-5D v1 - a rank-5 Module-LWE public-key encryption scheme (research challenge).

"5D" = the module has rank k = 5: the secret is a 5-dimensional vector of
polynomials in R_q = Z_q[x]/(x^n + 1). The underlying lattice has dimension 5n
(1280 at full size, n = 256). Construction follows the Kyber/ML-KEM CPA-PKE
pattern without compression, so the hardness assumption is standard MLWE.

RESEARCH / CHALLENGE CODE ONLY. Not constant-time, no CCA transform, not audited.
"""
from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass

import numpy as np

import ntt

Q = 3329
K = 5          # module rank -> the "5D"
ETA = 2        # centered binomial noise parameter


@dataclass(frozen=True)
class Params:
    n: int
    k: int = K
    q: int = Q
    eta: int = ETA

    @property
    def lattice_dim(self) -> int:
        return self.k * self.n

# ---------------------------------------------------------------- ring ops

def poly_mul(a: np.ndarray, b: np.ndarray, p: Params) -> np.ndarray:
    """Multiply in Z_q[x]/(x^n + 1) (negacyclic)."""
    full = np.convolve(a.astype(np.int64), b.astype(np.int64))
    res = full[: p.n].copy()
    res[: len(full) - p.n] -= full[p.n:]
    return res % p.q


USE_NTT = True   # set False to use the schoolbook reference path


def matvec(A, s, p: Params, transpose=False):
    if USE_NTT:
        A_hat = ntt.ntt(np.array([[np.asarray(a) for a in row] for row in A], dtype=np.int64))
        s_hat = ntt.ntt(np.array([np.asarray(x) for x in s], dtype=np.int64))
        return list(ntt.intt(ntt.ntt_matvec(A_hat, s_hat, p.n, transpose)))
    return matvec_schoolbook(A, s, p, transpose)


def inner(a, b, p: Params) -> np.ndarray:
    if USE_NTT:
        a_hat = ntt.ntt(np.array([np.asarray(x) for x in a], dtype=np.int64))
        b_hat = ntt.ntt(np.array([np.asarray(x) for x in b], dtype=np.int64))
        return ntt.intt(ntt.ntt_inner(a_hat, b_hat, p.n))
    return inner_schoolbook(a, b, p)


def matvec_schoolbook(A, s, p: Params, transpose=False):
    out = []
    for i in range(p.k):
        acc = np.zeros(p.n, dtype=np.int64)
        for j in range(p.k):
            a = A[j][i] if transpose else A[i][j]
            acc = (acc + poly_mul(a, s[j], p)) % p.q
        out.append(acc)
    return out


def inner_schoolbook(a, b, p: Params) -> np.ndarray:
    acc = np.zeros(p.n, dtype=np.int64)
    for x, y in zip(a, b):
        acc = (acc + poly_mul(x, y, p)) % p.q
    return acc

# ---------------------------------------------------------------- sampling

def expand_A(rho: bytes, p: Params):
    """Public matrix A from a 32-byte seed (rejection sampling on SHAKE-128)."""
    A = []
    for i in range(p.k):
        row = []
        for j in range(p.k):
            xof = hashlib.shake_128(rho + bytes([i, j])).digest(p.n * 8)
            coeffs, pos = [], 0
            while len(coeffs) < p.n:
                if pos + 2 > len(xof):
                    xof += hashlib.shake_128(rho + bytes([i, j]) + len(xof).to_bytes(4, "big")).digest(p.n * 4)
                v = int.from_bytes(xof[pos:pos + 2], "little") & 0x0FFF
                pos += 2
                if v < p.q:
                    coeffs.append(v)
            row.append(np.array(coeffs, dtype=np.int64))
        A.append(row)
    return A


def cbd(p: Params, seed: bytes | None = None, nonce: int = 0) -> np.ndarray:
    """Centered binomial noise in [-eta, eta]. Deterministic when a seed is given
    (needed by the FO transform to re-encrypt and compare)."""
    nbytes = p.n * 2 * p.eta
    raw = (secrets.token_bytes(nbytes) if seed is None
           else hashlib.shake_256(seed + nonce.to_bytes(2, "big")).digest(nbytes))
    bits = np.frombuffer(raw, dtype=np.uint8) & 1
    bits = bits.reshape(p.n, 2 * p.eta).astype(np.int64)
    return bits[:, : p.eta].sum(1) - bits[:, p.eta:].sum(1)


def cbd_vec(p: Params, seed: bytes | None = None, offset: int = 0):
    return [cbd(p, seed, offset + i) for i in range(p.k)]

# ---------------------------------------------------------------- PKE

@dataclass
class PublicKey:
    rho: bytes
    t: list


@dataclass
class SecretKey:
    s: list


def keygen(p: Params):
    rho = secrets.token_bytes(32)
    A = expand_A(rho, p)
    s, e = cbd_vec(p), cbd_vec(p)
    t = [(x + y) % p.q for x, y in zip(matvec(A, s, p), e)]
    return PublicKey(rho, t), SecretKey(s)


def encrypt(pk: PublicKey, m_bits: np.ndarray, p: Params, coins: bytes | None = None):
    A = expand_A(pk.rho, p)
    r, e1, e2 = cbd_vec(p, coins, 0), cbd_vec(p, coins, p.k), cbd(p, coins, 2 * p.k)
    u = [(x + y) % p.q for x, y in zip(matvec(A, r, p, transpose=True), e1)]
    v = (inner(pk.t, r, p) + e2 + m_bits.astype(np.int64) * ((p.q + 1) // 2)) % p.q
    return u, v


def decrypt(sk: SecretKey, ct, p: Params) -> np.ndarray:
    u, v = ct
    w = (v - inner(sk.s, u, p)) % p.q
    return ((w > p.q // 4) & (w < 3 * p.q // 4)).astype(np.int64)


def verify_secret(pk: PublicKey, s: list, p: Params) -> bool:
    """Anyone can check a claimed secret: t - A*s must be small noise (|e| <= eta)."""
    A = expand_A(pk.rho, p)
    As = matvec(A, [np.asarray(x, dtype=np.int64) % p.q for x in s], p)
    for ti, asi in zip(pk.t, As):
        e = (ti - asi) % p.q
        e = np.where(e > p.q // 2, e - p.q, e)
        if np.abs(e).max() > p.eta:
            return False
    return all(np.abs(np.asarray(x)).max() <= p.eta for x in s)
