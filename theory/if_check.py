# Aproximacion lineal por funcion de influencia: theta_G(eps) - theta0 ~ -eps J0^{-1} E_X psi(theta0; X, z_c),
# comparada con el theta_G exacto (minimizacion del objetivo poblacional). Tambien: J0 analitico (Prop. N2)
# frente al Hessiano numerico del objetivo poblacional.
import sys
import numpy as np
import mc_sandwich as m
from scipy.optimize import minimize
for al in [0.1, 0.25, 0.5]:
    m.a = al
    rng = np.random.default_rng(7)
    X = m.design(40000, rng)
    # Hessiano numerico del objetivo poblacional en theta0
    h = 1e-4; k = 4; Hn = np.zeros((k, k))
    f = lambda th: m.H_pop(th, X, 0.0, None)
    for i in range(k):
        for j in range(k):
            ei = np.zeros(k); ej = np.zeros(k); ei[i] = h; ej[j] = h
            Hn[i, j] = (f(m.TH0+ei+ej) - f(m.TH0+ei-ej) - f(m.TH0-ei+ej) + f(m.TH0-ei-ej)) / (4*h*h)
    # J0 por formula: (1+alpha) E_X sigma0^{-alpha} D j D^T, j en escala t
    import are
    j, kk, i0 = are.jki(m.LAM0, al)
    w = np.exp(-al * (X @ m.BETA0))
    J0 = (1 + al) * np.einsum('n,nij->ij', w, are.blocks(X, j)) / X.shape[0]
    print(f"alpha = {al}: max |Hess num - J0 formula| / max|J0| = {np.max(np.abs(Hn-J0))/np.max(np.abs(J0)):.2e}")
    for eps, zc in [(0.01, 0.001), (0.05, 0.001), (0.01, 3.0), (0.05, 3.0)]:
        d = -np.linalg.solve(J0, m.psi_obs(m.TH0, X, np.full(X.shape[0], zc)).mean(axis=0))
        rg = minimize(m.H_pop, m.TH0, args=(X, eps, zc), method="Nelder-Mead",
                      options={"xatol": 1e-10, "fatol": 1e-15, "maxiter": 40000})
        print(f"   eps={eps:4.2f} z_c={zc:5.3f}  lineal: {np.round(eps*d,4)}  exacto: {np.round(rg.x-m.TH0,4)}")
