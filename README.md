# Azmara-5D Cryptanalysis Challenge (v1.1)

Break it. That's the point.

Azmara-5D v1 is a public-key encryption scheme whose security rests on a **rank-5 Module Learning-With-Errors (MLWE)** problem: the secret is a 5-dimensional vector of polynomials over `Z_q[x]/(x^n + 1)`. We publish the full specification and code. Only the keys are secret.

> **Research and learning project. Not for production use.** Not audited and not constant-time. Azmara's production systems are not built on it; for real data use an audited ML-KEM implementation.

## Why rank 5

ML-KEM (FIPS 203) uses module rank 2, 3 or 4 with n = 256. Azmara-5D pushes the rank to 5 (lattice dimension 1280 at full size). The question this challenge asks is simple: **how does concrete security scale as the 5D module lattice shrinks, and does anything about rank 5 open a shortcut?**

The design grew out of an earlier "RSA from 5D vertices" idea. Our own attack bench showed that deriving RSA primes from a 5D vertex walk adds little entropy, and the result is still an RSA modulus, which Shor's algorithm factors on a quantum computer. So in v1 the 5D structure sits in the hard problem itself.

## Specification

| Symbol | Value |
|---|---|
| Ring | `R_q = Z_q[x]/(x^n + 1)` |
| q | 3329 |
| k (module rank) | 5 |
| η (noise) | 2, centred binomial |
| A | 5×5 matrix over R_q, expanded from seed `rho` with SHAKE-128 (12-bit rejection sampling, see `expand_A`) |

- **KeyGen:** s, e ← CBD_η^5; t = A·s + e. Public key = (rho, t). Secret key = s.
- **Encrypt** (n message bits m): r, e1 ← CBD_η^5, e2 ← CBD_η; u = Aᵀ·r + e1; v = tᵀ·r + e2 + ⌈q/2⌋·m.
- **Decrypt:** m = round(2/q · (v − sᵀ·u)) mod 2.

No compression is applied. The reference implementation is `mlwe5d.py`.

### v1.1 layers (`kem5d.py`)

- **FO-transform KEM.** The Fujisaki–Okamoto transform with implicit rejection, as in ML-KEM. Encryption coins are derived as `G(m, H(pk), msg_id, context)`. On decapsulation the ciphertext is re-encrypted and compared in constant time. If they differ, the receiver gets a pseudorandom key `J(z, ct, msg_id, context)` and no error signal. This gives IND-CCA2 security in the random-oracle model.
- **UUID binding.** Every encapsulation gets a fresh UUIDv4 `msg_id`. **It is public and adds no secrecy.** It is hashed into the coins, the shared key and the AEAD associated data, so a ciphertext can't be re-labelled, moved to another context, or replayed (`ReplayGuard`).
- **Envelope.** The shared key drives AES-256-GCM, with AAD = `domain | msg_id | context`.

Hashes: SHA3-256 (H), SHA3-512 (G), SHAKE-256 (J and noise), SHAKE-128 (matrix A).

## Challenge tiers

| Tier file | n | Lattice dim (5n) | Expected |
|---|---|---|---|
| `tier-004.json` | 4 | 20 | Warm-up |
| `tier-008.json` | 8 | 40 | Should fall to LLL/BKZ |
| `tier-016.json` | 16 | 80 | BKZ |
| `tier-032.json` | 32 | 160 | Serious BKZ / sieving |
| `tier-064.json` | 64 | 320 | Hard |
| `tier-128.json` | 128 | 640 | Very hard |
| `tier-256.json` | 256 | 1280 | Full strength |

Each tier file contains the public key, a sealed flag (KEM encapsulation with its `msg_id` and `context`, a GCM nonce and the AEAD ciphertext), `flag_sha256`, and `secret_key_commitment_sha256`. Flags look like `AZMARA5D{...}`.

## Ways to win (per tier)

1. **Key recovery.** Find s. Anyone can verify it with `verify_secret(pk, s, params)`: t − A·s must have all coefficients in [−2, 2].
2. **Message recovery.** Open the sealed flag. Check that `sha256(flag) == flag_sha256`.
3. **Structural break.** Show any attack that uses rank 5 specifically and does better than standard primal/dual lattice estimates (e.g. the lattice-estimator).
4. **Construction break.** Show a flaw in the FO / UUID-binding / envelope layer (a forgery, a re-labelling or replay that `kem5d.py` accepts, or a CCA attack), with a script that reproduces it.

Submit by opening an issue with the **Challenge solution / break** template (or post a hash of your write-up first, to timestamp priority). Solutions are verified with the public functions above. The secret-key commitments let anyone audit that we never swapped keys.

**There is no bounty.** This is a learning project: solvers go into the hall of fame below, and every method gets written up for everyone to learn from. The low tiers (lattice dimension 20 to 80) are *expected* to fall, and that is the experiment working.

## Reproduce

```bash
pip install numpy cryptography
python test_kem5d.py        # 20 self-tests: round-trip, tamper, UUID/context swap, replay
python make_challenges.py   # generates fresh tiers (your own keys)
```

## Status

## Hall of fame

| Tier | Status | Solver | Method | Date |
|---|---|---|---|---|
| n=4 | open | | | |
| n=8 | open | | | |
| n=16 | open | | | |
| n=32 | open | | | |
| n=64 | open | | | |
| n=128 | open | | | |
| n=256 | open | | | |

## Related

- Rust implementation, WASM and Node bindings: [azmara-labs/azmara5d-rs](https://github.com/azmara-labs/azmara5d-rs)
- Thesis chapter "Fourier: the Weapon and the Tool": `research/fourier_chapter.tex`

## Licence

MIT. Research and learning code from Azmara Labs. **Not for production use.**
