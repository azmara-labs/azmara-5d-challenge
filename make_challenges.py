"""
Generate the public Azmara-5D v1.1 challenge tiers.

Writes:
  challenges/tier-<n>.json   public: params, public key, a sealed flag
                             (KEM encapsulation + UUID + AES-256-GCM), flag hash,
                             SHA-256 commitment of the secret key
  private/tier-<n>.json      PRIVATE: secret key + z + flag (never publish)
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets

from mlwe5d import Params, verify_secret
from kem5d import kem_keygen, seal, open_, enc_to_json

TIERS = [4, 8, 16, 32, 64, 128, 256]   # ring degree n; lattice dim = 5n


def commit(s) -> str:
    return hashlib.sha256(json.dumps([list(map(int, x)) for x in s]).encode()).hexdigest()


def main():
    os.makedirs("challenges", exist_ok=True)
    os.makedirs("private", exist_ok=True)
    for n in TIERS:
        p = Params(n=n)
        pk, ksk = kem_keygen(p)
        assert verify_secret(pk, ksk.sk.s, p)
        flag = b"AZMARA5D{" + secrets.token_hex(16).encode() + b"}"
        ctx = f"azmara-5d-challenge/tier-{n}".encode()
        enc, nonce, ct = seal(pk, flag, p, context=ctx)
        assert open_(ksk, enc, nonce, ct, p) == flag

        public = {
            "scheme": "Azmara-5D v1.1 (rank-5 MLWE + FO-KEM + UUID binding + AES-256-GCM)",
            "tier": f"n={n}",
            "params": {"n": n, "k": p.k, "q": p.q, "eta": p.eta, "lattice_dim": p.lattice_dim},
            "public_key": {"rho": pk.rho.hex(), "t": [list(map(int, x)) for x in pk.t]},
            "sealed_flag": {"encapsulation": enc_to_json(enc), "nonce": nonce.hex(), "aead_ciphertext": ct.hex()},
            "flag_sha256": hashlib.sha256(flag).hexdigest(),
            "secret_key_commitment_sha256": commit(ksk.sk.s),
        }
        with open(f"challenges/tier-{n:03d}.json", "w") as f:
            json.dump(public, f)
        with open(f"private/tier-{n:03d}.json", "w") as f:
            json.dump({"s": [list(map(int, x)) for x in ksk.sk.s], "z": ksk.z.hex(),
                       "flag": flag.decode()}, f)
        print(f"tier n={n:<4} lattice_dim={p.lattice_dim:<5} msg_id={enc.msg_id}  ok")


if __name__ == "__main__":
    main()
