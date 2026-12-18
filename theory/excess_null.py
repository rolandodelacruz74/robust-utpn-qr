# Distribucion nula por banda: rechazo empirico al nivel 1% (critico de Bonferroni 5%/5) con la aproximacion normal,
# con la cola exacta de Poisson-binomial (sin la varianza de estimacion) y con una correccion por asimetria
# (Cornish-Fisher de un termino) que incluye la varianza de estimacion.
import sys
import numpy as np
from scipy.stats import norm
import mc_trunc as m
import excess as ex

R = int(sys.argv[1]) if len(sys.argv) > 1 else 600
GRID = [0.0025, 0.005, 0.01, 0.02, 0.04]; A = 0.25; LEV = 0.01
def pb_upper(p, k):
    """P(N >= k), N Poisson-binomial(p), por convolucion."""
    dist = np.zeros(1); dist[0] = 1.0
    for pi in p:
        dist = np.append(dist * (1 - pi), 0.0) + np.append(0.0, dist * pi)
    return dist[k:].sum()
rng = np.random.default_rng(99)
res = {c: {"norm": 0, "pb": 0, "cf": 0, "E": [], "share": []} for c in GRID}
for r in range(R):
    X = m.design(500, rng); z = m.sample_z(X, rng)
    st = ex.start_value(X, z); prev = 0.0
    for c in GRID:
        th = ex.fit_T(X, z, c, A, st)
        p = ex.band_prob(prev, c, th, X); N = int(np.sum((z > prev) & (z <= c))); E = p.sum()
        V = ex.sandwich_V(lambda t: m.loss(t, X, z, A, c), th, 500)
        h = 1e-6; g = np.zeros(4)
        for j in range(4):
            e = np.zeros(4); e[j] = h
            g[j] = (ex.band_prob(prev, c, th + e, X).sum() - ex.band_prob(prev, c, th - e, X).sum()) / (2 * h)
        v0 = np.sum(p * (1 - p)); v1 = g @ V @ g; var = v0 + v1
        t = (N - E) / np.sqrt(var)
        res[c]["norm"] += t > norm.isf(LEV)
        res[c]["pb"] += pb_upper(p, N) < LEV
        skew = np.sum(p * (1 - p) * (1 - 2 * p)) / var ** 1.5      # tercer cumulante de N (la parte estimada es ~ normal)
        zc = norm.isf(LEV); crit = zc + skew / 6 * (zc ** 2 - 1)
        res[c]["cf"] += (N - 0.5 - E) / np.sqrt(var) > crit      # correccion de continuidad y de asimetria
        res[c]["E"].append(E); res[c]["share"].append(v1 / var)
        prev = c
print(f"R = {R}; nivel por banda {LEV} (Bonferroni 5%/5). Rechazo empirico bajo el modelo:")
print(f"{'banda':>16} {'E medio':>8} {'var est/var':>11} {'normal':>7} {'Poisson-bin':>11} {'CF+cont':>8}")
prev = 0.0
for c in GRID:
    d = res[c]
    print(f"({prev:.4f},{c:.4f}] {np.mean(d['E']):8.2f} {np.mean(d['share']):11.3f} {d['norm']/R:7.3f} {d['pb']/R:11.3f} {d['cf']/R:8.3f}")
    prev = c
