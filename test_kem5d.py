"""Self-tests for Azmara-5D v1.1. Run: python test_kem5d.py"""
import copy

import numpy as np
from cryptography.exceptions import InvalidTag

from mlwe5d import Params
from kem5d import (kem_keygen, kem_encaps, kem_decaps, seal, open_, ReplayGuard, Encapsulation)

results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


for n in (16, 256):
    p = Params(n=n)
    print(f"\nn={n} (lattice dim {p.lattice_dim})")
    pk, ksk = kem_keygen(p)

    # 1. correctness over many encapsulations
    ok = all(kem_decaps(ksk, e, p) == k for e, k in (kem_encaps(pk, p, b"ctx") for _ in range(25)))
    check("KEM round-trip x25", ok)

    # 2. each encapsulation gets a fresh UUID and a fresh key
    (e1, k1), (e2, k2) = kem_encaps(pk, p), kem_encaps(pk, p)
    check("fresh UUIDv4 per message", e1.msg_id != e2.msg_id and len(e1.msg_id) == 36)
    check("fresh key per message", k1 != k2)

    # 3. tampered ciphertext -> FO re-encryption check fails -> implicit rejection key
    e, k = kem_encaps(pk, p)
    bad = copy.deepcopy(e)
    bad.blocks[0][1][0] = (bad.blocks[0][1][0] + 1) % p.q
    check("tampered ciphertext rejected (implicit)", kem_decaps(ksk, bad, p) != k)

    # 4. swapping the UUID or context changes the key (binding)
    check("UUID swap breaks key", kem_decaps(ksk, Encapsulation("00000000-0000-4000-8000-000000000000", e.context, e.blocks), p) != k)
    check("context swap breaks key", kem_decaps(ksk, Encapsulation(e.msg_id, b"other-tenant", e.blocks), p) != k)

    # 4b. non-canonical encodings (a coefficient outside [0, q)) must not decapsulate to the real key
    nc = copy.deepcopy(e)
    nc.blocks[0][0][0][0] += p.q
    check("non-canonical u (+q) not accepted", kem_decaps(ksk, nc, p) != k)
    nc = copy.deepcopy(e)
    nc.blocks[0][1][0] -= p.q
    check("non-canonical v (-q) not accepted", kem_decaps(ksk, nc, p) != k)
    nc = copy.deepcopy(e)
    nc.blocks[0][0][0][0] += p.q * 2**40
    check("non-canonical u (+q*2^40) not accepted", kem_decaps(ksk, nc, p) != k)
    check("canonical ciphertext still accepted", kem_decaps(ksk, e, p) == k)
    bad_pk = copy.deepcopy(pk)
    bad_pk.t[0][0] += p.q
    try:
        kem_encaps(bad_pk, p)
        check("out-of-range public key rejected", False)
    except ValueError:
        check("out-of-range public key rejected", True)

    # 5. envelope: seal/open, tamper detection, replay guard
    enc, nonce, ct = seal(pk, b"hello azmara", p, context=b"azmara/chat")
    guard = ReplayGuard()
    check("seal/open round-trip", open_(ksk, enc, nonce, ct, p, guard) == b"hello azmara")
    try:
        open_(ksk, enc, nonce, ct, p, guard)
        check("replay rejected", False)
    except ValueError:
        check("replay rejected", True)
    try:
        open_(ksk, Encapsulation(enc.msg_id, b"azmara/admin", enc.blocks), nonce, ct, p)
        check("re-labelled context rejected by AEAD", False)
    except InvalidTag:
        check("re-labelled context rejected by AEAD", True)
    tampered = bytearray(ct); tampered[0] ^= 1
    try:
        open_(ksk, enc, nonce, bytes(tampered), p)
        check("tampered payload rejected", False)
    except InvalidTag:
        check("tampered payload rejected", True)

passed = sum(r for _, r in results)
print(f"\n{passed}/{len(results)} passed")
raise SystemExit(0 if passed == len(results) else 1)
