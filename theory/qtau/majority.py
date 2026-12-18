# Cota superior para la ruptura del inicio Qtau (propiedad de ajuste exacto del tau-escala con b = 1/2):
# si una curva del modelo (mu', lam') coincide con Q_G en un conjunto de niveles u de medida > 1/2,
# su tau-escala es 0 y es el minimizador unico. G = (1-eps)F + eps K con G = C en [a, b] es factible si
#   C(a) >= (1-eps)F(a),  c(v) >= (1-eps) f(v) en [a,b],  1-C(b) >= (1-eps)(1-F(b)),  C(b) - C(a) > 1/2.
import sys, numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
v = np.linspace(-25, 5, 60001)
def logf(v, lam): return v + norm.logpdf(np.exp(v) - lam) - norm.logcdf(lam)
def cdf(v, lam): return (norm.cdf(lam) - norm.cdf(lam - np.exp(v))) / norm.cdf(lam)
def sf(v, lam): return norm.cdf(lam - np.exp(v)) / norm.cdf(lam)
def eps_major(lam0, lp, mu, frac=0.5):
    lr = logf(v, lam0) - logf(v - mu, lp)                     # log f/c
    F, C = cdf(v, lam0), cdf(v - mu, lp); SF, SC = sf(v, lam0), sf(v - mu, lp)
    rA = np.where(C > 0, F / np.maximum(C, 1e-300), np.inf)   # F(a)/C(a)
    rB = np.where(SC > 0, SF / np.maximum(SC, 1e-300), np.inf)
    best = np.inf
    # para cada a, el menor b con C(b) - C(a) >= frac; el maximo de f/c en [a,b] por ventana
    j = np.searchsorted(C, C + frac)
    from numpy.lib.stride_tricks import sliding_window_view
    # maximo de lr en [i, j_i]: recorrido con estructura simple (j creciente)
    import collections
    dq = collections.deque(); k = 0
    for i in range(len(v)):
        if j[i] >= len(v): break
        while k <= j[i]:
            while dq and lr[dq[-1]] <= lr[k]: dq.pop()
            dq.append(k); k += 1
        while dq[0] < i: dq.popleft()
        R = max(np.exp(lr[dq[0]]), rA[i], rB[j[i]])
        best = min(best, R)
    return 1 - 1 / best
if __name__ == "__main__":
    for lam0 in [0.75, -1.0, 3.0]:
        for lp in [-2.3, -5, -25]:
            r = minimize_scalar(lambda mu: eps_major(lam0, lp, mu), bounds=(-3, 6), method="bounded", options={"xatol": 1e-4})
            print(f"lam0={lam0} lam'={lp}: eps={r.fun:.4f} (mu'={r.x:.3f})", flush=True)
