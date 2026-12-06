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

## Claimed properties and where they are tested

What we claim, what in `test_kem5d.py` covers it (each test runs at n=16 and n=256), and what is not covered. This is the target for construction breaks.

| Property | Claim | Covered by | Not covered |
|---|---|---|---|
| Correctness | An honest ciphertext decapsulates to the encapsulated key | "KEM round-trip x25"; "seal/open round-trip" | No decryption-failure-rate test. A back-of-envelope estimate at n=256 puts the noise standard deviation near 50 against a decision threshold near 832 (about 16 standard deviations); not measured |
| Fresh keys | Each encapsulation has a fresh UUIDv4 and a fresh key | "fresh UUIDv4 per message"; "fresh key per message" | No statistical test of the keys |
| CCA security | FO transform with implicit rejection gives IND-CCA2 in the random-oracle model | "tampered ciphertext rejected (implicit)" (checks only that the key differs) | No test that the rejection key looks random. The proof is the standard FO argument and has not been checked by us. Not claimed in the quantum random-oracle model |
| Binding | A ciphertext can't be moved to another UUID or context | "UUID swap breaks key"; "context swap breaks key"; "re-labelled context rejected by AEAD" | |
| Canonical encoding | Only canonical ciphertexts (coefficients in [0, q)) and public keys are accepted | "non-canonical u (+q) / v (-q) / u (+q*2^40) not accepted"; "canonical ciphertext still accepted"; "out-of-range public key rejected" | Only three variants of non-canonical input are tested; seed length and ciphertext shape are not fuzzed |
| Integrity | A modified payload is rejected | "tampered payload rejected" | |
| Replay | A `msg_id` is accepted once | "replay rejected" | `ReplayGuard` is an in-memory set that you must persist yourself. It records an ID only after the AEAD check passes |

### Known limitations

- Not constant-time and not audited. Only the re-encryption comparison uses a constant-time compare.

### Found and fixed in our own review (6 Dec 2026, before public promotion)

- **Non-canonical ciphertext encodings were accepted.** A ciphertext coefficient outside [0, q), for example `x + q` or `x + q * 2^40`, decapsulated to the same key as the canonical value, because `ct_bytes` reduces mod q before the re-encryption comparison. ML-KEM's fixed-size encoding has no such alternative representation. This was a malleability issue in the encoding, not a break of the underlying problem. `kem_decaps` now returns a domain-separated implicit-rejection key for any coefficient outside [0, q), before decrypting anything.
- **Public keys were not range-checked.** `kem_encaps` now raises `ValueError` for a seed that is not 32 bytes or a coefficient outside [0, q).
- Five new tests cover both fixes. Against the old code, four of them fail at each of n=16 and n=256. The published tier files already used canonical encodings throughout, so no tier changed.

## Challenge tiers

| Tier file | n | Lattice dim (5n) | Estimated BKZ block size | Estimated classical cost (core-SVP) | Expectation |
|---|---|---|---|---|---|
| `tier-004.json` | 4 | 20 | ≤ 40 | about 2^12 | Falls to plain LLL (measured) |
| `tier-008.json` | 8 | 40 | ≤ 40 | about 2^12 | Falls to plain LLL (measured) |
| `tier-016.json` | 16 | 80 | ≤ 40 | about 2^12 | Falls to plain LLL in fpylll (measured, 1.4 s) |
| `tier-032.json` | 32 | 160 | 72 | about 2^21 | Open. LLL and BKZ up to block 50 find nothing (measured); needs larger blocks or sieving |
| `tier-064.json` | 64 | 320 | 209 | about 2^61 | Not expected to fall to known attacks |
| `tier-128.json` | 128 | 640 | 502 | about 2^147 | Not expected to fall to known attacks |
| `tier-256.json` | 256 | 1280 | 1129 | about 2^330 | Not expected to fall to known attacks |

The estimates come from `research/estimate.py`, a rough primal uSVP core-SVP calculation (no dual attack, no lattice-estimator refinements). As a sanity check the same script gives about 2^112, 2^182 and 2^255 for ML-KEM-512, 768 and 1024. Treat the numbers as orders of magnitude, not security claims.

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
python test_kem5d.py        # 30 self-tests: round-trip, tamper, UUID/context swap, canonical encoding, replay
python make_challenges.py   # generates fresh tiers (your own keys)
python research/solve_primal.py challenges/tier-004.json   # starter solver, see below
```

No local setup? Run the starter attack on tier n=4 in your browser:
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/azmara-labs/azmara-5d-challenge/blob/main/notebooks/attack-tier-004.ipynb)

## Status

Maintainer baseline, run before launch with public data only (not hall-of-fame entries):

- `research/solve_primal.py` is a small primal attack (Kannan embedding plus a plain numpy LLL, no BKZ). It recovers the key for **tier n=4 in 0.6 s** and **n=8 in 4.4 s**, and the recovered keys match the published `secret_key_commitment_sha256`.
- On **tier n=16** (embedding dimension 161) our numpy LLL fails after 27 s: it uses float64 and loses precision, and the shortest vector it finds has norm about 1443, against a target of about 13. fpylll's LLL (`research/solve_bkz.py`, run in CI) recovers the key in **1.4 s**, and it matches the published commitment. So the failure was our toy implementation, not the lattice, and **tier 16 is broken by a standard tool**.
- Tiers n=4, 8 and 16 are therefore baseline breaks by the maintainers. They stay in the challenge as warm-ups, but they are not novel results.
- **Tier n=32** (embedding dimension 321) is **open**. fpylll's LLL runs for about 100 s and finds no key. Progressive BKZ with 256-bit MPFR arithmetic (`research/solve_bkz.py`, CI) ran block sizes 20, 25, ..., 50 over about 2.3 hours and found no key; the shortest row stayed at a raw `q` vector (norm 3329) the whole time, so BKZ-50 makes no visible progress. The estimator puts the needed block size near 72. The run then hit its 4-hour cap during BKZ-55. At lower precision BKZ aborted with `infinite loop in babai` (`long double`), and the pip wheel has no double-double type. We did not try a sieving solver such as G6K. Treat tier 32 as beyond a plain fpylll BKZ-50, not as proven hard: the estimator below puts it near 2^50 in its default cost model.
- Tiers n=64 and up: not attempted. See the estimator results below.

The starter solver is a starting point, not a recipe for the higher tiers.

### Lattice-estimator results (CI, `research/estimate_lattice.sage`)

malb/lattice-estimator at commit `67e4e7d`, Sage 10.10, **default cost model** (it gives higher numbers than the core-SVP model above, so the two tables are not comparable). The module structure is ignored: each tier is a plain LWE instance of dimension 5n, q = 3329, centred binomial secret and error with η = 2, m = 5n samples. Costs are log2 of the estimated operation count.

| Target | Primal uSVP (block size β) | Cheapest attack in `estimate.rough` |
|---|---|---|
| n=8 (dim 40) | 35.8 (β=49) | 11.7 |
| n=16 (dim 80) | 39.3 (β=40) | 11.7 |
| n=32 (dim 160) | 50.3 (β=72) | 21.0 |
| n=64 (dim 320) | 88.7 (β=209) | 61.0 |
| n=128 (dim 640) | 170.7 (β=502) | 140.8 |
| n=256 (dim 1280) | 346.8 (β=1129) | 310.2 |
| ML-KEM-512 (reference) | 143.8 (β=406) | 115.5 |
| ML-KEM-768 (reference) | 204.9 (β=624) | 174.3 |
| ML-KEM-1024 (reference) | 275.1 (β=874) | 241.8 |

n=4 raised an `AssertionError` in primal uSVP (dimension too small for the estimator) and is omitted. The ML-KEM-512 primal figure matches the lattice-estimator's own README. These are estimates for generic LWE, not attacks we ran, and they say nothing about a rank-5-specific shortcut.

## Hall of fame

Tiers n=4, 8 and 16 were already broken by the maintainers with LLL before launch (see Status), so a solution there is a warm-up, not a discovery. Credit starts at n=32.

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
- Citing this challenge: see `CITATION.cff` (GitHub's "Cite this repository" button).

## Licence

MIT. Research and learning code from Azmara Labs. **Not for production use.**
