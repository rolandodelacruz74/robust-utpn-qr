# Prototipo (punto flotante) de la cota inferior del inicio Qtau, uniforme en K.
import sys, numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
sys.path.insert(0, '..')
import tml as T
C1, C2, B = 1.548, 6.08, 0.5
def rhoT(t): t = np.minimum(np.abs(t), 1.0); return 1 - (1 - t * t) ** 3

def design(pb):
    v1 = 1 - 2 * 3 * norm.pdf(3) / (norm.cdf(3) - norm.cdf(-3))
    S = np.array([[1, 0, pb], [0, v1, 0], [pb, 0, pb]]); Si = np.linalg.inv(S)
    X = [np.array([1, a, b]) for a in (-3, 3) for b in (0, 1)]
    Mx = max(np.sqrt(x @ Si @ x) for x in X)
    Ms = max(np.sqrt((x - [1, 0, 0]) @ Si @ (x - [1, 0, 0])) for x in X)
    return Mx, Ms

def fV(v, lam): return np.exp(v) * norm.pdf(np.exp(v) - lam) / norm.cdf(lam)

def Delta(eps, lam0, pb):
    Mx, Ms = design(pb); m = T.v_quant(0.5, lam0); best = np.inf
    for A in np.geomspace(1e-3, 5, 400):
        fmin = min(fV(m - A, lam0), fV(m + A, lam0)); r = eps / ((1 - eps) * fmin)
        if r * Mx <= A: best = min(best, r * Ms)
    return best

def tau_step(d, w):
    """tau de una funcion escalonada (valores d >= 0, inf permitido, pesos w)."""
    f = lambda s: np.sum(w * rhoT(d / (C1 * s))) - B
    if f(1e-12) < 0: return 0.0
    s = brentq(f, 1e-12, 1e6)
    return s * np.sqrt(np.sum(w * rhoT(d / (C2 * s))))

def bounds(eps, lam0, Dl, N=4000):
    """celdas uniformes en (eps, 1-eps) + extremos; devuelve funciones para cotas."""
    ub = np.linspace(eps, 1 - eps, N + 1); w = np.diff(ub)
    a = (ub - eps) / (1 - eps); bq = ub / (1 - eps)
    with np.errstate(divide='ignore'):
        L = np.where(a > 0, T.v_quant(np.clip(a, 1e-300, 1), lam0), -np.inf) - Dl     # mu0 = 0
        U = np.where(bq < 1, T.v_quant(np.clip(bq, 0, 1 - 1e-16), lam0), np.inf) + Dl
    return ub, w, L, U

def tau_up(eps, lam0, Dl, N=4000):
    ub, w, L, U = bounds(eps, lam0, Dl, N)
    Q0 = T.v_quant(ub, lam0)
    D = np.maximum(U[1:] - Q0[:-1], Q0[1:] - L[:-1])
    d = np.concatenate([D, [np.inf]]); ww = np.concatenate([w, [2 * eps]])
    return tau_step(d, ww)

def tau_lo_box(eps, lam0, Dl, mu1, mu2, l1, l2, cache):
    ub, w, L, U = cache
    lo = mu1 + T.v_quant(ub, l1); hi = mu2 + T.v_quant(ub, l2)
    d = np.maximum.reduce([lo[:-1] - U[1:], L[:-1] - hi[1:], np.zeros(len(w))])
    return tau_step(np.nan_to_num(d, posinf=1e300), w)

if __name__ == "__main__":
    lam0 = float(sys.argv[1]); lm = float(sys.argv[2]); pb = 0.5
    for eps in [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]:
        Dl = Delta(eps, lam0, pb)
        if not np.isfinite(Dl): print(eps, "Delta no acotado"); continue
        tu = tau_up(eps, lam0, Dl, 2000)
        cache = bounds(eps, lam0, Dl, 2000)
        # minimo aproximado de la cota inferior sobre lambda < lm (malla puntual)
        best = np.inf
        for l in np.linspace(-25, lm, 120):
            q = T.v_quant(cache[0], l)
            for mu in np.linspace(-15, 15, 301):
                v = tau_lo_box(eps, lam0, Dl, mu, mu, l, l, cache)
                best = min(best, v)
        print(f"eps={eps}: Delta={Dl:.4f} tau_up={tu:.4f} min tau_lo(lam<{lm})={best:.4f} -> {'OK' if best > tu else 'no'}", flush=True)
