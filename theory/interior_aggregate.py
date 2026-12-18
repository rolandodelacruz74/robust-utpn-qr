# Criterio agregado (Proposicion K-especifica, condicion (iii) de prop:Kcrit): basta
#   Gamma_low = E_X[ w_X * sigma0(X)^{-alpha} * min( inf_r H^std_{G'_X}(e_r), 0 ) ]  >  H^c(theta_bar)
# para algun theta_bar en Theta (cota superior de inf H^c). Solo usa minimizaciones en una dimension (r).
import sys
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
import interior_check as m

def design_grid(nx):
    xs = np.linspace(-3, 3, nx); wx = norm.pdf(xs); wx = wx / wx.sum()
    pts = [(x, b, 0.5 * w) for b in (0.0, 1.0) for x, w in zip(xs, wx)]
    return pts

def Hc(theta, pts, c, eps):
    beta, lam = theta[:3], theta[3]
    tot = 0.0
    for x, b, wt in pts:
        xv = np.array([1.0, x, b]); s0 = np.exp(m.BETA0 @ xv); sx = np.exp(beta @ xv)
        l = m.LAM0 - c / s0; S0 = np.exp(norm.logcdf(l) - norm.logcdf(m.LAM0))
        e = eps / ((1 - eps) * S0 + eps); t = (m.ZC - c) / s0; w = (1 - eps) * S0 + eps
        tot += wt * w * s0 ** (-m.A) * m.Hint((np.log(sx / s0), lam - c / sx), l, e, t)
    return tot

def gamma_low(pts, c, eps, grid):
    tot = 0.0
    for x, b, wt in pts:
        s0, l, e, t, w, mg, lr = m.per_x(x, b, c, eps, grid)
        finf = m.Hface(lr, l, e, t)            # inf_r H^std(e_r) (mg = finf - H0)
        tot += wt * w * s0 ** (-m.A) * min(finf, 0.0)
    return tot

if __name__ == "__main__":
    grid = np.linspace(-14, 10, 4001)
    print(f"alpha = {m.A}, lambda0 = {m.LAM0}, z_c = {m.ZC}; x ~ N(0,1) truncada a [-3,3], b ~ Bern(0.5)")
    for eps in [0.05, 0.07, 0.10]:
        for c in [0.0, 0.01, 0.02]:
            res = {}
            for nx in [151, 301]:
                pts = design_grid(nx)
                gl = gamma_low(pts, c, eps, grid)
                r = minimize(Hc, np.append(m.BETA0, m.LAM0), args=(pts, c, eps), method="Nelder-Mead",
                             options={"xatol": 1e-7, "fatol": 1e-11, "maxiter": 4000})
                res[nx] = (gl, r.fun, r.x)
            gl, hb, th = res[301]
            print(f"eps = {eps:.2f}, c = {c:4.2f}: Gamma_low = {gl:.4f}, H^c(theta_bar) = {hb:.4f}, "
                  f"diferencia = {gl - hb:.4f} ({'se cumple' if gl > hb else 'NO se cumple'}); "
                  f"cambio 151->301 puntos: {abs(res[151][0]-gl)+abs(res[151][1]-hb):.1e}; theta_bar = {np.round(th, 3)}", flush=True)
