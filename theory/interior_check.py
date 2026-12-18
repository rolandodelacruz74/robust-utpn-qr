# Verificacion del criterio especifico de K (Proposicion "K-specific criterion") para el escenario
# 5% (o 7%) en z_c = 3, alpha = 0.25, c in {0, 0.01, 0.02}, lambda0 = 0.75, beta0 = (-1, 0.4, -0.3),
# x ~ N(0,1) truncada a [-3, 3] (sin atomos), b ~ Bernoulli(0.5).
# En unidades estandarizadas (sigma0(x) = 1), la ley de (Z - c)/sigma0(x) dado Z > c es
#   G' = (1 - e') TPN(l') + e' delta_{t'},  l' = lambda0 - c/sigma0, t' = (z_c - c)/sigma0,
#   e' = eps / ((1 - eps) S0 + eps),  S0 = Phi(l')/Phi(lambda0).
# (a) margen de cara por termino (no es la condicion (i) de prop:Kcrit): phi(r) = H(e_r) - H(eta0') > 0 para todo r > 0 y todo x (formas cerradas);
# (ii) (D_{P,c}): int_{b=0} w(-H0) dP > int_{b=1} w Delta dP y viceversa (unicos hiperplanos de soporte con masa).
import sys
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize, minimize_scalar

A = 0.25; LAM0 = 0.75; BETA0 = np.array([-1.0, 0.4, -0.3]); ZC = 3.0
L2PI = np.log(2 * np.pi)

def m_alpha(l):  # int q_l^{1+a}
    return np.exp(-A / 2 * L2PI - 0.5 * np.log(1 + A) + norm.logcdf(l * np.sqrt(1 + A)) - (1 + A) * norm.logcdf(l))

def q_pow(t, l, p):  # q_l(t)^p
    return np.exp(p * (norm.logpdf(t - l) - norm.logcdf(l)))

def H0(l, e, t):  # H_{G'}(eta0') en unidades estandarizadas
    M0 = m_alpha(l)
    return M0 * (1 - (1 + 1 / A) * (1 - e)) - (1 + 1 / A) * e * q_pow(t, l, A)

def Hface(logr, l, e, t):
    r = np.exp(logr)
    I = np.exp(A * logr - A * r * l + A * A * r * r / 2 + norm.logcdf(l - A * r) - norm.logcdf(l))
    return r ** A / (1 + A) - (1 + 1 / A) * ((1 - e) * I + e * np.exp(A * (logr - r * t)))

def Hint(p, l, e, t):  # objetivo interior en (log sigma, lambda)
    ls, lam = p; s = np.exp(ls)
    Aq = A / (2 * s * s) + 0.5; B = A * lam / s + l; C = (A * lam * lam + l * l) / 2
    logc = -A * ls - A / 2 * L2PI - A * norm.logcdf(lam) - 0.5 * L2PI - norm.logcdf(l)
    I = np.exp(logc + 0.5 * np.log(np.pi / Aq) + B * B / (4 * Aq) - C + norm.logcdf(B / np.sqrt(2 * Aq)))
    fat = np.exp(A * (-ls - 0.5 * L2PI - 0.5 * (t / s - lam) ** 2 - norm.logcdf(lam)))
    return np.exp(-A * ls) * m_alpha(lam) - (1 + 1 / A) * ((1 - e) * I + e * fat)

def face_margin(l, e, t, grid):
    v = Hface(grid, l, e, t) - H0(l, e, t)
    i = int(np.argmin(v))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(lambda g: Hface(g, l, e, t) - H0(l, e, t), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-12})
    return min(v[i], res.fun), (grid[i] if v[i] <= res.fun else res.x)

def per_x(x, b, c, eps, grid):
    s0 = np.exp(BETA0 @ np.array([1.0, x, b]))
    l = LAM0 - c / s0; S0 = np.exp(norm.logcdf(l) - norm.logcdf(LAM0))
    e = eps / ((1 - eps) * S0 + eps); t = (ZC - c) / s0
    w = (1 - eps) * S0 + eps
    mg, lr = face_margin(l, e, t, grid)
    return s0, l, e, t, w, mg, lr

if __name__ == "__main__":
    nx = int(sys.argv[1]) if len(sys.argv) > 1 else 601
    xs = np.linspace(-3, 3, nx)
    wx = norm.pdf(xs); wx /= wx.sum()               # N(0,1) truncada a [-3,3], cuadratura en grilla
    print(f"alpha = {A}, lambda0 = {LAM0}, z_c = {ZC}; grilla x: {nx} puntos en [-3,3]; grilla log r: dos resoluciones")
    for eps in [0.05, 0.07]:
        for c in [0.0, 0.01, 0.02]:
            out = {}
            for res_r in [2001, 8001]:
                grid = np.linspace(-14, 10, res_r)
                rows = [per_x(x, b, c, eps, grid) for b in (0.0, 1.0) for x in xs]
                out[res_r] = rows
            rows = out[8001]
            std_m = np.array([r[5] for r in rows]); abs_m = np.array([r[0] ** (-A) * r[5] for r in rows])
            diff = np.max(np.abs(np.array([r[5] for r in out[2001]]) - std_m))
            emax = max(r[2] for r in rows)
            # (D_{P,c}): Delta y -H0 por x (escala sigma0^{-alpha})
            sub = slice(None, None, max(1, nx // 121))
            D = {0.0: [0.0, 0.0], 1.0: [0.0, 0.0]}   # [int w(-H0), int w Delta] por grupo b
            for b in (0.0, 1.0):
                for x, wgt in zip(xs[sub], (wx[sub] / wx[sub].sum())):
                    s0, l, e, t, w, mg, lr = per_x(x, b, c, eps, np.linspace(-14, 10, 2001))
                    h0 = H0(l, e, t)
                    # minimo de H en N: interior (multi-inicio) y cara
                    best = min(minimize(Hint, p0, args=(l, e, t), method="Nelder-Mead",
                                        options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000}).fun
                               for p0 in [(0.0, l), (-0.5, l + 0.5), (0.5, l - 0.5), (0.0, 2.0)])
                    hf = Hface(lr, l, e, t)
                    hmin = min(best, hf, h0)
                    D[b][0] += 0.5 * wgt * w * s0 ** (-A) * (-h0)
                    D[b][1] += 0.5 * wgt * w * s0 ** (-A) * (h0 - hmin)
            ok1 = D[0.0][0] > D[1.0][1]; ok2 = D[1.0][0] > D[0.0][1]
            print(f"\neps = {eps:.2f}, c = {c:4.2f}: max_x eps_c = {emax:.4f} (< alpha/(1+alpha)^2 = {A/(1+A)**2:.4f})")
            print(f"  margen de cara (unid. estandarizadas): min_x = {std_m.min():.5f}; absoluto min_x = {abs_m.min():.5f}; "
                  f"cambio al refinar r: {diff:.1e}")
            print(f"  (D_P,c) cara b=1 (d = (1,0,-1)): int_(b=0) w(-H0) = {D[0.0][0]:.4f} > int_(b=1) w Delta = {D[1.0][1]:.4f}: {ok1}")
            print(f"  (D_P,c) cara b=0 (d = (0,0, 1)): int_(b=1) w(-H0) = {D[1.0][0]:.4f} > int_(b=0) w Delta = {D[0.0][1]:.4f}: {ok2}")
