# (1) (D_{P,c}) por la cota explicita de R-Lema 1: -H0 >= kappa_L M0', Delta <= kappa_U M0' (para todo K),
#     con eps reemplazado por eps_c(x) y M0' = sigma0^{-alpha} m_alpha(lambda0'(x)).
# (2) Valor exacto del infimo sobre la cara de regresion, inf_gamma E[w H_x(e_{r_x(gamma)})], frente a H^c(theta_bar),
#     para eps = 0.10 (donde el criterio agregado no se cumple).
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
import interior_check as m
from interior_aggregate import design_grid, Hc

A = m.A
def kappas(e):
    c1 = 1 - (1 + A) ** 2 * e / A; kL = (1 - e * (1 + A)) / A
    km = (1 / (1 + A)) * (A / ((1 + A) * c1)) ** A * ((1 + 1 / A) * (1 - e)) ** (1 + A)
    return kL, km - kL

def arrays(pts, c, eps):
    x = np.array([p[0] for p in pts]); b = np.array([p[1] for p in pts]); wt = np.array([p[2] for p in pts])
    X = np.column_stack([np.ones_like(x), x, b]); s0 = np.exp(X @ m.BETA0)
    l = m.LAM0 - c / s0; S0 = np.exp(norm.logcdf(l) - norm.logcdf(m.LAM0))
    e = eps / ((1 - eps) * S0 + eps); t = (m.ZC - c) / s0; w = (1 - eps) * S0 + eps
    return X, b, wt, s0, l, e, t, w

if __name__ == "__main__":
    pts = design_grid(301)
    print("(1) (D_P,c) por R-Lema 1 (cota explicita, valida para todo K):")
    for eps in [0.05, 0.07, 0.10]:
        for c in [0.0, 0.01, 0.02]:
            X, b, wt, s0, l, e, t, w = arrays(pts, c, eps)
            kL, kU = kappas(e); M0 = s0 ** (-A) * m.m_alpha(l)
            L0 = np.sum((wt * w * kL * M0)[b == 0]); U1 = np.sum((wt * w * kU * M0)[b == 1])
            L1 = np.sum((wt * w * kL * M0)[b == 1]); U0 = np.sum((wt * w * kU * M0)[b == 0])
            print(f"  eps={eps:.2f} c={c:4.2f}: cara b=1: {L0:.3f} > {U1:.3f} {L0 > U1}; cara b=0: {L1:.3f} > {U0:.3f} {L1 > U0}")

    print("\n(2) infimo exacto sobre la cara de regresion con eps = 0.10:")
    for c in [0.0, 0.01, 0.02]:
        eps = 0.10
        X, b, wt, s0, l, e, t, w = arrays(pts, c, eps)
        def HE(g):
            r = np.exp(-(X @ g))
            return np.sum(wt * w * s0 ** (-A) * m.Hface(np.log(r * s0), l, e, t))
        best = min((minimize(HE, g0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 8000})
                    for g0 in [np.array([1.0, -0.4, 0.3]), np.array([0.0, 0.0, 0.0]), np.array([2.0, -0.4, 0.3]), np.array([1.5, -0.6, 0.5])]),
                   key=lambda r: r.fun)
        th = minimize(Hc, np.append(m.BETA0, m.LAM0), args=(pts, c, eps), method="Nelder-Mead",
                      options={"xatol": 1e-7, "fatol": 1e-11, "maxiter": 4000})
        print(f"  c={c:4.2f}: inf cara = {best.fun:.4f} (gamma = {np.round(best.x, 3)}), H^c(theta_bar) = {th.fun:.4f}, "
              f"diferencia = {best.fun - th.fun:.4f}")
