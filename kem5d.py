"""
Azmara-5D v1.1 - CCA-secure KEM (Fujisaki-Okamoto transform) with UUID context binding,
plus an AES-256-GCM envelope for payloads.

Layers:
  mlwe5d.py   rank-5 MLWE CPA-PKE (the hard problem)
  kem5d.py    FO transform with implicit rejection (as in ML-KEM) -> IND-CCA2 in the ROM
              + a per-message UUIDv4 bound into key derivation and the AEAD
              + optional replay guard

The UUID is PUBLIC (it travels in the header). It adds no secrecy. It binds each
ciphertext to one message ID/context, so ciphertexts can't be swapped, re-labelled
or replayed. Secrecy still comes entirely from the MLWE problem.

RESEARCH / CHALLENGE CODE ONLY. Not constant-time, not audited.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import uuid as uuidlib
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from mlwe5d import Params, PublicKey, SecretKey, keygen as pke_keygen, encrypt as pke_encrypt, decrypt as pke_decrypt

DOMAIN = b"Azmara-5D-KEM-v1.1"
MSG_BYTES = 32


def H(*parts: bytes) -> bytes:
    h = hashlib.sha3_256(DOMAIN)
    for x in parts:
        h.update(len(x).to_bytes(4, "big") + x)
    return h.digest()


def G(*parts: bytes) -> tuple[bytes, bytes]:
    h = hashlib.sha3_512(DOMAIN + b"/G")
    for x in parts:
        h.update(len(x).to_bytes(4, "big") + x)
    d = h.digest()
    return d[:32], d[32:]


def J(*parts: bytes) -> bytes:
    """Implicit-rejection key (keyed by the secret z)."""
    return hashlib.shake_256(DOMAIN + b"/J" + b"".join(len(x).to_bytes(4, "big") + x for x in parts)).digest(32)

# ---------------------------------------------------------------- serialization

def pk_bytes(pk: PublicKey) -> bytes:
    return pk.rho + b"".join(np.asarray(x, dtype="<u2").tobytes() for x in pk.t)


def ct_bytes(blocks) -> bytes:
    out = b""
    for u, v in blocks:
        out += b"".join(np.asarray(x % 3329, dtype="<u2").tobytes() for x in u)
        out += np.asarray(v % 3329, dtype="<u2").tobytes()
    return out

# ---------------------------------------------------------------- multi-block PKE of a 32-byte message

def _bits(m: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(m, dtype=np.uint8)).astype(np.int64)


def pke_enc_msg(pk: PublicKey, m: bytes, coins: bytes, p: Params):
    bits = _bits(m)
    pad = (-len(bits)) % p.n
    bits = np.concatenate([bits, np.zeros(pad, dtype=np.int64)])
    return [pke_encrypt(pk, bits[i:i + p.n], p, coins=coins + i.to_bytes(2, "big"))
            for i in range(0, len(bits), p.n)]


def pke_dec_msg(sk: SecretKey, blocks, p: Params) -> bytes:
    bits = np.concatenate([pke_decrypt(sk, c, p) for c in blocks])[: MSG_BYTES * 8]
    return np.packbits(bits.astype(np.uint8)).tobytes()

# ---------------------------------------------------------------- KEM

@dataclass
class KemSecretKey:
    sk: SecretKey
    pk: PublicKey
    h_pk: bytes
    z: bytes


@dataclass
class Encapsulation:
    msg_id: str          # UUIDv4, public, travels with the ciphertext
    context: bytes       # public app context (e.g. b"azmara/tenant-42/chat")
    blocks: list         # MLWE ciphertext blocks


def kem_keygen(p: Params):
    pk, sk = pke_keygen(p)
    return pk, KemSecretKey(sk, pk, H(pk_bytes(pk)), secrets.token_bytes(32))


def _in_range(arrays, q: int) -> bool:
    """True if every coefficient is an integer in [0, q) (canonical form)."""
    return all(((a >= 0) & (a < q)).all() for a in (np.asarray(x, dtype=object) for x in arrays))


def _blocks_canonical(blocks, q: int) -> bool:
    return all(_in_range(list(u) + [v], q) for u, v in blocks)


def kem_encaps(pk: PublicKey, p: Params, context: bytes = b"", msg_id: str | None = None):
    if len(pk.rho) != 32 or not _in_range(pk.t, p.q):
        raise ValueError("invalid public key: bad seed length or coefficient outside [0, q)")
    msg_id = msg_id or str(uuidlib.uuid4())
    m = secrets.token_bytes(MSG_BYTES)
    h_pk = H(pk_bytes(pk))
    k_bar, coins = G(m, h_pk, msg_id.encode(), context)
    blocks = pke_enc_msg(pk, m, coins, p)
    key = H(b"K", k_bar, H(ct_bytes(blocks)), msg_id.encode(), context)
    return Encapsulation(msg_id, context, blocks), key


def kem_decaps(ksk: KemSecretKey, enc: Encapsulation, p: Params) -> bytes:
    if not _blocks_canonical(enc.blocks, p.q):
        # Non-canonical encoding (a coefficient outside [0, q), e.g. x + q). Without this
        # check ct_bytes() would reduce it mod q and accept it as the canonical ciphertext.
        # Reject implicitly, with a domain-separated pseudorandom key and no error signal.
        raw = json.dumps([[[int(c) for c in u] for u in ub] + [[int(c) for c in v]] for ub, v in enc.blocks]).encode()
        return J(ksk.z, b"non-canonical", raw, enc.msg_id.encode(), enc.context)
    m2 = pke_dec_msg(ksk.sk, enc.blocks, p)
    k_bar, coins = G(m2, ksk.h_pk, enc.msg_id.encode(), enc.context)
    re = pke_enc_msg(ksk.pk, m2, coins, p)
    c_bytes = ct_bytes(enc.blocks)
    if hmac.compare_digest(ct_bytes(re), c_bytes):
        return H(b"K", k_bar, H(c_bytes), enc.msg_id.encode(), enc.context)
    # implicit rejection: pseudorandom key, no error signal to the attacker
    return J(ksk.z, c_bytes, enc.msg_id.encode(), enc.context)

# ---------------------------------------------------------------- envelope (KEM + AES-256-GCM)

class ReplayGuard:
    """Rejects a msg_id seen before. In production back this with a DB / TTL cache."""
    def __init__(self):
        self.seen: set[str] = set()

    def check(self, msg_id: str):
        if msg_id in self.seen:
            raise ValueError(f"replay detected for msg_id {msg_id}")
        self.seen.add(msg_id)


def _aad(enc: Encapsulation) -> bytes:
    return DOMAIN + b"|" + enc.msg_id.encode() + b"|" + enc.context


def seal(pk: PublicKey, plaintext: bytes, p: Params, context: bytes = b""):
    enc, key = kem_encaps(pk, p, context)
    nonce = secrets.token_bytes(12)
    return enc, nonce, AESGCM(key).encrypt(nonce, plaintext, _aad(enc))


def open_(ksk: KemSecretKey, enc: Encapsulation, nonce: bytes, ct: bytes, p: Params,
          guard: ReplayGuard | None = None) -> bytes:
    key = kem_decaps(ksk, enc, p)
    pt = AESGCM(key).decrypt(nonce, ct, _aad(enc))   # raises InvalidTag on any tampering
    if guard:
        guard.check(enc.msg_id)
    return pt

# ---------------------------------------------------------------- JSON helpers for the challenge files

def enc_to_json(enc: Encapsulation) -> dict:
    return {"msg_id": enc.msg_id, "context": enc.context.decode(),
            "blocks": [{"u": [list(map(int, x)) for x in u], "v": list(map(int, v))} for u, v in enc.blocks]}


def enc_from_json(d: dict) -> Encapsulation:
    return Encapsulation(d["msg_id"], d["context"].encode(),
                         [([np.array(x, dtype=np.int64) for x in b["u"]], np.array(b["v"], dtype=np.int64))
                          for b in d["blocks"]])
