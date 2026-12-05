"""
RSA-5D sandbox prototype (research only - NOT for production use).

Idea under test: derive RSA primes from vertices of a 5-dimensional polytope.
The secret is a walk (sequence of vertices) on a 5D polytope, optionally with a
secret rotation/scale. The walk's coordinates are hashed into a seed, and the
seed deterministically generates the primes p and q.

Swap `derive_seed` for your own vertex->key mapping; the attack bench in
attacks.py works against whatever this module produces.
"""
from __future__ import annotations

import hashlib
import itertools
import secrets
from dataclasses import dataclass
from fractions import Fraction

# ---------------------------------------------------------------- 5D polytopes

def hypercube_5d() -> list[tuple[int, ...]]:
    """32 vertices of the 5-cube {0,1}^5."""
    return list(itertools.product((0, 1), repeat=5))


def orthoplex_5d() -> list[tuple[int, ...]]:
    """10 vertices of the 5-orthoplex (+-e_i)."""
    out = []
    for i in range(5):
        for s in (1, -1):
            v = [0] * 5
            v[i] = s
            out.append(tuple(v))
    return out


def simplex_5d() -> list[tuple[int, ...]]:
    """6 vertices of the 5-simplex, embedded in 6D then projected (use 6 coords
    summing to 1 -> drop last coord)."""
    out = []
    for i in range(6):
        v = [0] * 6
        v[i] = 1
        out.append(tuple(v[:5]))
    return out


POLYTOPES = {
    "hypercube": hypercube_5d,
    "orthoplex": orthoplex_5d,
    "simplex": simplex_5d,
}

# ---------------------------------------------------------------- primes

_SMALL_PRIMES = [p for p in range(3, 2000, 2) if all(p % d for d in range(3, int(p**0.5) + 1, 2))]


def is_probable_prime(n: int, rounds: int = 40) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for i in range(rounds):
        # deterministic bases for reproducibility
        a = 2 + (int.from_bytes(hashlib.sha256(f"{n}:{i}".encode()).digest(), "big") % (n - 3))
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _expand(seed: bytes, label: str, nbytes: int) -> bytes:
    out, ctr = b"", 0
    while len(out) < nbytes:
        out += hashlib.sha256(seed + label.encode() + ctr.to_bytes(4, "big")).digest()
        ctr += 1
    return out[:nbytes]


def prime_from_seed(seed: bytes, label: str, bits: int) -> int:
    ctr = 0
    while True:
        raw = int.from_bytes(_expand(seed, f"{label}/{ctr}", (bits + 7) // 8), "big")
        cand = raw >> ((bits + 7) // 8 * 8 - bits)
        cand |= (1 << (bits - 1)) | (1 << (bits - 2)) | 1  # top two bits + odd
        if is_probable_prime(cand):
            return cand
        ctr += 1

# ---------------------------------------------------------------- the 5D key

@dataclass
class Secret5D:
    polytope: str
    walk: tuple[int, ...]               # indices of vertices visited
    scale: Fraction = Fraction(1)       # optional secret scale
    rotation_seed: bytes = b""          # optional secret rotation material


def derive_seed(s: Secret5D) -> bytes:
    """Map a 5D vertex walk to a seed. Replace this with your own construction."""
    verts = POLYTOPES[s.polytope]()
    h = hashlib.sha256(b"RSA5D-v0|" + s.polytope.encode() + b"|" + s.rotation_seed)
    for idx in s.walk:
        coords = verts[idx]
        h.update(b"|" + ",".join(str(Fraction(c) * s.scale) for c in coords).encode())
    return h.digest()


@dataclass
class KeyPair:
    n: int
    e: int
    d: int
    p: int
    q: int


def keygen_5d(secret: Secret5D, bits: int = 2048, e: int = 65537) -> KeyPair:
    seed = derive_seed(secret)
    ctr = 0
    while True:
        p = prime_from_seed(seed, f"p{ctr}", bits // 2)
        q = prime_from_seed(seed, f"q{ctr}", bits - bits // 2)
        phi = (p - 1) * (q - 1)
        if p != q and phi % e != 0:
            from math import gcd
            if gcd(e, phi) == 1:
                return KeyPair(p * q, e, pow(e, -1, phi), p, q)
        ctr += 1


def random_secret(polytope: str = "hypercube", walk_len: int = 8,
                  with_rotation: bool = False) -> Secret5D:
    nv = len(POLYTOPES[polytope]())
    walk = tuple(secrets.randbelow(nv) for _ in range(walk_len))
    return Secret5D(polytope, walk, Fraction(1),
                    secrets.token_bytes(32) if with_rotation else b"")

# textbook RSA (sandbox only - real use needs OAEP/PSS)
def encrypt(m: int, kp: KeyPair) -> int:
    return pow(m, kp.e, kp.n)


def decrypt(c: int, kp: KeyPair) -> int:
    return pow(c, kp.d, kp.n)
