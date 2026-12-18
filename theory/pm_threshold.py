# Umbral de masa puntual hacia la cara (modelo homogeneo, sigma0 = 1, lambda0 = 0.75), recalculado tras la auditoria.
# Para (alpha, eps, t): la cara gana si min_r H(e_r) <= inf sobre el interior. El interior se explora en dos regiones:
# (i) coordenadas (log sigma, lambda) con lambda > -20 (multiarranque); (ii) cerca de la cara, coordenadas
# (log r, log v) con r = -lambda/sigma, v = 1/(2 sigma^2) en [1e-9, 1e-2] (malla y refinamiento), que cubre la
# deriva continua del minimizador interior hacia la cara.
import sys
import numpy as np
from scipy.optimize import minimize, minimize_scalar, brentq
import interior_check as m

L0 = 0.75

def Hint(ls, lam, eps, t):
    with np.errstate(all="ignore"):
        v = m.Hint((ls, lam), L0, eps, t)
    return np.where(np.isfinite(v), v, np.inf)

def Hface(lr, eps, t):
    return m.Hface(lr, L0, eps, t)

def face_min(eps, t):
    g = np.linspace(-8, 4, 6001); v = Hface(g, eps, t); i = int(np.argmin(v))
    r = minimize_scalar(lambda q: Hface(q, eps, t), bounds=(g[max(i-1,0)], g[min(i+1,6000)]), method="bounded", options={"xatol": 1e-12})
    return min(v[i], r.fun)

def near_face_min(eps, t):
    LR, LV = np.meshgrid(np.linspace(-5, 3, 161), np.linspace(np.log(1e-9), np.log(1e-2), 121))
    S = np.exp(-0.5 * np.log(2 * np.exp(LV)))
    V = Hint(np.log(S), -np.exp(LR) * S, eps, t)
    k = np.unravel_index(np.argmin(V), V.shape)
    f = lambda p: float(Hint(-0.5 * np.log(2 * np.exp(min(p[1], np.log(1e-2)))), -np.exp(p[0]) * np.exp(-0.5 * np.log(2 * np.exp(min(p[1], np.log(1e-2))))), eps, t))
    r = minimize(f, [LR[k], LV[k]], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-13, "maxiter": 4000})
    return min(V[k], r.fun), (r.x[0], r.x[1])

def interior_min(eps, t):
    LS, LA = np.meshgrid(np.linspace(-9, 4, 131), np.linspace(-20, 8, 141))
    V = Hint(LS, LA, eps, t)
    idx = np.argsort(V.ravel())[:12]
    best = np.inf
    for k in idx:
        x0 = [LS.ravel()[k], LA.ravel()[k]]
        r = minimize(lambda p: float(Hint(p[0], max(p[1], -20.0), eps, t)), x0, method="Nelder-Mead",
                     options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 6000})
        best = min(best, r.fun)
    return best

def gap(eps, t):
    """> 0: la cara gana (todo interior por encima del minimo de la cara)."""
    F = face_min(eps, t)
    return min(interior_min(eps, t), near_face_min(eps, t)[0]) - F

if __name__ == "__main__":
    a = float(sys.argv[1]); m.A = a
    lo, hi = [float(s) for s in sys.argv[2].split(",")]
    ts = np.arange(3.0, 14.01, 0.25)
    print(f"alpha = {a}, lambda0 = {L0}; t en [3, 14] paso 0.25; eps en [{lo}, {hi}]", flush=True)
    for eps in np.linspace(lo, hi, 9):
        gs = np.array([gap(eps, t) for t in ts]); j = int(np.argmax(gs))
        print(f"eps = {eps:.4f}: max_t gap = {gs[j]:+.6f} en t = {ts[j]:.2f}", flush=True)
