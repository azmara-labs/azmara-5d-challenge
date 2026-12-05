"""Primal uSVP core-SVP estimate (Alkim et al. 2016 style, sigma=1 for CBD eta=2), min over samples m<=N."""
import math
def delta(b): return ((math.pi*b)**(1/b)*b/(2*math.pi*math.e))**(1/(2*(b-1)))
def beta_needed(N, q=3329, sigma=1.0):
    best=None
    for m in range(max(8,N//4), N+1, max(1,N//64)):
        d = N+m+1
        for b in range(40, d+1):
            if math.sqrt(b)*sigma <= delta(b)**(2*b-d-1) * q**(m/d):
                if best is None or b<best[0]: best=(b,m)
                break
    return best
rows=[("tier n=4",20),("tier n=8",40),("tier n=16",80),("tier n=32",160),("tier n=64",320),("tier n=128",640),("tier n=256",1280),
      ("ML-KEM-512 (ref)",512),("ML-KEM-768 (ref)",768),("ML-KEM-1024 (ref)",1024)]
print(f"{'target':20} {'dim':>5} {'beta':>5} {'m':>5} {'classical 0.292b':>17} {'quantum 0.265b':>15}")
for name,N in rows:
    b,m = beta_needed(N)
    print(f"{name:20} {N:>5} {b:>5} {m:>5} {0.292*b:>17.0f} {0.265*b:>15.0f}")
