# Umbral de contaminacion (5% -> ? en z_c = 3) en que el criterio agregado deja de cumplirse y en que el
# infimo de la cara iguala al minimo interior. Version vectorizada (grilla en log r de 4001 puntos).
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize, brentq
import interior_check as m
from interior_extra import arrays
from interior_aggregate import design_grid

A = m.A
pts = design_grid(301)
LR = np.linspace(-14, 10, 4001)

def pieces(c, eps):
    return arrays(pts, c, eps)

def gamma_low(c, eps):
    X, b, wt, s0, l, e, t, w = pieces(c, eps)
    V = m.Hface(LR[None, :], l[:, None], e[:, None], t[:, None])
    return np.sum(wt * w * s0 ** (-A) * np.minimum(V.min(axis=1), 0.0))

def interior_min(c, eps, start):
    X, b, wt, s0, l, e, t, w = pieces(c, eps)
    def Hc(th):
        sx = np.exp(X @ th[:3])
        return np.sum(wt * w * s0 ** (-A) * m.Hint((np.log(sx / s0), th[3] - c / sx), l, e, t))
    r = minimize(Hc, start, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 6000})
    return r.fun, r.x

def face_inf(c, eps):
    X, b, wt, s0, l, e, t, w = pieces(c, eps)
    def HE(g):
        r = np.exp(-(X @ g))
        return np.sum(wt * w * s0 ** (-A) * m.Hface(np.log(r * s0), l, e, t))
    return min(minimize(HE, g0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 8000}).fun
               for g0 in [np.array([1.0, -0.4, 0.3]), np.array([-0.5, 0.43, -0.32]), np.array([0.0, 0.0, 0.0])])

if __name__ == "__main__":
    start = np.append(m.BETA0, m.LAM0)
    print("alpha = 0.25, lambda0 = 0.75, contaminacion en z_c = 3; x ~ N(0,1) truncada a [-3,3], b ~ Bern(0.5)")
    for c in [0.0, 0.01, 0.02]:
        g1 = lambda eps: gamma_low(c, eps) - interior_min(c, eps, start)[0]
        g2 = lambda eps: face_inf(c, eps) - interior_min(c, eps, start)[0]
        e1 = brentq(g1, 0.07, 0.10, xtol=1e-4)
        e2 = brentq(g2, 0.07, 0.10, xtol=1e-4)
        print(f"c = {c:4.2f}: criterio agregado se cumple hasta eps = {e1:.4f}; cara = interior en eps = {e2:.4f}", flush=True)
