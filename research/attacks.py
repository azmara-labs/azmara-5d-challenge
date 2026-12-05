"""
Attack bench for the RSA-5D sandbox.

1. Key-space measurement: how many bits of secret does a 5D vertex walk carry?
2. Key-recovery attack: enumerate walks on the public polytope, regenerate N,
   compare. (Kerckhoffs: assume the attacker knows the construction.)
3. Structure-independence: N is still an ordinary RSA modulus, so any factoring
   method (Pollard rho here, Shor on a quantum computer) works regardless of how
   the primes were chosen. Demonstrated on small key sizes.
"""
from __future__ import annotations

import itertools
import math
import random
import time

from rsa5d import (POLYTOPES, Secret5D, keygen_5d, random_secret, encrypt, decrypt)


def keyspace_bits(polytope: str, walk_len: int) -> float:
    return walk_len * math.log2(len(POLYTOPES[polytope]()))


def brute_force_walk(target_n: int, polytope: str, walk_len: int, bits: int):
    nv = len(POLYTOPES[polytope]())
    tried = 0
    t0 = time.time()
    for walk in itertools.product(range(nv), repeat=walk_len):
        tried += 1
        kp = keygen_5d(Secret5D(polytope, walk), bits=bits)
        if kp.n == target_n:
            return walk, tried, time.time() - t0
    return None, tried, time.time() - t0


def pollard_rho(n: int) -> int:
    if n % 2 == 0:
        return 2
    while True:
        x = y = random.randrange(2, n)
        c = random.randrange(1, n)
        d = 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d


def main():
    print("=" * 64)
    print("RSA-5D sandbox - attack bench")
    print("=" * 64)

    # 0. Sanity: real 2048-bit key from a 5D walk round-trips
    sec = random_secret("hypercube", walk_len=8)
    t0 = time.time()
    kp = keygen_5d(sec, bits=2048)
    m = 0xC0FFEE
    assert decrypt(encrypt(m, kp), kp) == m
    print(f"\n[0] 2048-bit keygen from 5D walk OK  (N has {kp.n.bit_length()} bits, "
          f"{time.time()-t0:.2f}s)")

    # 1. Key space
    print("\n[1] Secret entropy of a vertex walk (attacker knows the construction)")
    print(f"    {'polytope':<10} {'verts':>5} {'walk':>5} {'bits':>7}   vs RSA-2048 ~112-bit security")
    for poly in POLYTOPES:
        for L in (4, 8, 16, 23):
            print(f"    {poly:<10} {len(POLYTOPES[poly]()):>5} {L:>5} {keyspace_bits(poly, L):>7.1f}")

    # 2. Key recovery by enumeration (small walk so it finishes in seconds)
    print("\n[2] Key-recovery: enumerate walks on public 5D polytope")
    for poly, L in (("simplex", 3), ("orthoplex", 3), ("hypercube", 2)):
        victim = random_secret(poly, walk_len=L)
        target = keygen_5d(victim, bits=256)
        walk, tried, dt = brute_force_walk(target.n, poly, L, bits=256)
        ok = walk == victim.walk
        print(f"    {poly:<10} walk={L}  space={len(POLYTOPES[poly]())**L:>5}  "
              f"recovered={ok}  tried={tried}  {dt:.2f}s")

    # 3. Structure independence: factor N directly
    print("\n[3] Factoring N ignores the 5D structure (Pollard rho; Shor would too)")
    for bits in (40, 56, 64):
        sec = random_secret("hypercube", walk_len=16, with_rotation=True)
        kp = keygen_5d(sec, bits=bits)
        t0 = time.time()
        f = pollard_rho(kp.n)
        ok = f in (kp.p, kp.q)
        print(f"    {bits}-bit N  factored={ok}  {time.time()-t0:.3f}s  "
              f"(secret walk had {keyspace_bits('hypercube',16):.0f} bits + 256-bit rotation)")

    print("\nTakeaways")
    print(" - A walk on a known 5D polytope adds only log2(vertices) bits per step;")
    print("   with a fixed polytope it is a (weak) seed, not a new hard problem.")
    print(" - Once N exists, security = hardness of factoring N. Shor's algorithm")
    print("   factors N in polynomial time no matter how p and q were generated.")
    print(" - So 'RSA from 5D vertices' inherits RSA's quantum weakness; a genuinely")
    print("   quantum-resistant 5D idea must change the hard problem, not the keygen.")


if __name__ == "__main__":
    random.seed(1)
    main()
