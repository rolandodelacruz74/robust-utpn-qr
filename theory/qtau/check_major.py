import sys, numpy as np
sys.path.insert(0, '..'); sys.path.insert(0, '.')
import tml as T, tml1 as T1
from majority import *
from scipy.optimize import brentq
def find_ab(lam0, lp, mu, frac=0.5):
    lr = logf(v, lam0) - logf(v - mu, lp); F, C = cdf(v, lam0), cdf(v - mu, lp)
    SF, SC = sf(v, lam0), sf(v - mu, lp); j = np.searchsorted(C, C + frac); best = (np.inf,)
    for i in range(0, len(v), 5):
        if j[i] >= len(v): break
        R = max(np.exp(lr[i:j[i] + 1].max()), F[i] / max(C[i], 1e-300), SF[j[i]] / max(SC[j[i]], 1e-300))
        if R < best[0]: best = (R, v[i], v[j[i]])
    return 1 - 1 / best[0], best[1], best[2]
def quant_G(lam0, lp, mu, eps, a, b, n=4000):
    u = (np.arange(1, n + 1) - 0.5) / n
    Fa, Fb = cdf(a, lam0), cdf(b, lam0); Ca, Cb = cdf(a - mu, lp), cdf(b - mu, lp)
    q = np.empty(n)
    m1 = u <= (1 - eps) * Fa; q[m1] = T.v_quant(u[m1] / (1 - eps), lam0)
    m2 = (u > (1 - eps) * Fa) & (u <= Ca); q[m2] = a
    m3 = (u > Ca) & (u <= Cb); q[m3] = mu + T.v_quant(u[m3], lp)
    top = Cb + (1 - eps) * (1 - Fb)
    m4 = (u > Cb) & (u <= top); q[m4] = T.v_quant(np.minimum(Fb + (u[m4] - Cb) / (1 - eps), 1 - 1e-15), lam0)
    m5 = u > top; q[m5] = b + 10
    return q
for lam0, lp, mu in [(0.75, -2.3, 1.208), (-1.0, -2.3, 0.441)]:
    eps, a, b = find_ab(lam0, lp, mu)
    e2 = eps + 1e-3
    q = quant_G(lam0, lp, mu, e2, a, b)
    print(lam0, lp, "eps", round(eps, 4), "a,b", round(a, 3), round(b, 3), "-> Qtau:", T1.qtau_almy(q), flush=True)
