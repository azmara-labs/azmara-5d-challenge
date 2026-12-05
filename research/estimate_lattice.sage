"""
Run malb/lattice-estimator on the Azmara-5D tiers and on the ML-KEM sets for reference.

The module structure is ignored (the standard conservative practice): rank k = 5 and ring
degree n become a plain LWE instance of dimension 5n with m = 5n samples, q = 3329 and a
centred binomial secret and error with eta = 2.

Needs Sage. In CI this runs inside the sagemath/sagemath Docker image:
    sage research/estimate_lattice.sage
Set LATTICE_ESTIMATOR_PATH to the clone of malb/lattice-estimator (default /tmp/lattice-estimator).
"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.environ.get("LATTICE_ESTIMATOR_PATH", "/tmp/lattice-estimator"))
from estimator import *  # noqa: E402,F403

Q = 3329
ETA = 2
TIERS = [4, 8, 16, 32, 64, 128, 256]


def tier_params(n):
    dim = 5 * n
    return LWE.Parameters(n=dim, q=Q, Xs=ND.CenteredBinomial(ETA), Xe=ND.CenteredBinomial(ETA),
                          m=dim, tag="azmara5d-n%d" % n)


def log2cost(r):
    try:
        return "%.1f" % float(log(r["rop"], 2))
    except Exception:
        return "?"


def run(name, params):
    for label, fn in (("primal_usvp", LWE.primal_usvp), ("rough (all attacks)", None)):
        t0 = time.time()
        try:
            if fn is None:
                res = LWE.estimate.rough(params)
                best = min(res.items(), key=lambda kv: kv[1]["rop"])
                print("| %s | %s | best=%s | log2(rop) %s | %.0fs |" % (name, label, best[0], log2cost(best[1]), time.time() - t0), flush=True)
            else:
                res = fn(params)
                print("| %s | %s | beta=%s d=%s | log2(rop) %s | %.0fs |" % (name, label, res.get("beta"), res.get("d"), log2cost(res), time.time() - t0), flush=True)
        except Exception:
            print("| %s | %s | ERROR | %s | |" % (name, label, traceback.format_exc().strip().splitlines()[-1]), flush=True)


print("| target | attack | detail | cost | time |")
print("|---|---|---|---|---|")
for n in TIERS:
    run("Azmara-5D n=%d (dim %d)" % (n, 5 * n), tier_params(n))
for nm, sch in (("ML-KEM-512 (reference)", schemes.Kyber512), ("ML-KEM-768 (reference)", schemes.Kyber768),
                ("ML-KEM-1024 (reference)", schemes.Kyber1024)):
    run(nm, sch)
