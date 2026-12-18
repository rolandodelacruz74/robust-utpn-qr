# Funcional de 1TML-FS y 2TML-FS en el caso homogeneo (x = 1) bajo G = (1-eps) G_lam0 + eps delta_{y_c}, escala log.
import sys, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import tml as T, tml1 as T1
from je_det import zeta, ABC
sys.path.insert(0, '.')
exec(open('qtau_contam.py').read().split("lam0 = float")[0])   # qG, n, u

def PF_interval(lam0, a, b):  # P(V in [a, b]) con V ~ g_lam0 (mu0 = 0)
    return T.G_cdf(b, lam0) - T.G_cdf(a, lam0)

def step(mu, lam, lam0, eps, yc, c=2.0):
    z = zeta(lam)
    dF = lambda t: PF_interval(lam0, *(np.array(T.d_roots(t, lam)) + mu))   # P_F(d <= t)
    Fd = lambda t: T.F_d(t, lam)
    dc = T.neglog_g(yc - mu, lam)
    FG = lambda t: (1 - eps) * dF(t) + eps * (dc <= t)
    ts = z + np.concatenate([np.linspace(0, 5, 501), np.linspace(5.01, 60, 300)])
    ts = np.sort(np.append(ts, [dc - 1e-9] if dc > z else []))
    eta = max(0.0, max(Fd(t) - FG(t) for t in ts))
    if eta > 0:
        hi = z + 1
        while FG(hi) < 1 - eta: hi += 1
        phi = brentq(lambda t: FG(t) - (1 - eta) + 1e-15, z - 1e-9 if FG(z) < 1 - eta else z - 50, hi) if FG(z) < 1 - eta else z
    else:
        phi = np.inf
    w = lambda d: float(T1.omega(d - phi, c)) if np.isfinite(phi) else 1.0
    hl = T1.hfun(lam)
    def sc(v):  # score en v = y - mu
        s = np.exp(v); return np.array([s * (s - lam) - 1, s - lam - hl])
    g0 = lambda v: np.exp(-T.neglog_g(v, lam0))
    lo, up = (np.array(T.d_roots(phi, lam)) + mu) if np.isfinite(phi) else (-40.0, 6.0)
    EF = np.array([quad(lambda y: w(T.neglog_g(y - mu, lam)) * sc(y - mu)[k] * g0(y), lo, up, limit=300)[0] for k in range(2)])
    S = (1 - eps) * EF + eps * w(dc) * sc(yc - mu)
    gl = lambda v: np.exp(-T.neglog_g(v, lam))
    lo2, up2 = T.d_roots(phi, lam) if np.isfinite(phi) else (-40.0, 6.0)
    h = np.array([0.0, quad(lambda v: w(T.neglog_g(v, lam)) * sc(v)[1] * gl(v), lo2, up2, limit=300)[0]])
    A, B, C = ABC(lam, phi, c)
    J = -np.array([[A, B], [B, C]])
    d = np.linalg.solve(J, S - h)
    return mu - d[0], lam - d[1], phi, (A * C - B * B) / (A * C)

if __name__ == "__main__":
    for lam0, ycs in [(0.75, [np.log(6.25), np.log(5.8), -5.0]), (-1.0, [-2.25, -2.5])]:
        for yc in ycs:
            for eps in [0.05, 0.1, 0.17, 0.2, 0.25, 0.3]:
                mu, lam = T1.qtau_almy(qG(lam0, eps, yc))
                try:
                    mu1, lam1, ph1, r1 = step(mu, lam, lam0, eps, yc)
                    mu2, lam2, ph2, r2 = step(mu1, lam1, lam0, eps, yc) if lam1 > -25 else (np.nan,) * 4
                except Exception as e:
                    lam1 = lam2 = r1 = r2 = np.nan; ph1 = np.nan
                print(f"lam0={lam0} logz_c={yc:.2f} eps={eps}: start {lam:.3f}, step1 {lam1:.3f} (relDet {r1:+.1e}, phi {ph1:.2f}), step2 {lam2:.3f} (relDet {r2:+.1e})", flush=True)
