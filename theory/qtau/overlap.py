# Menor eps tal que G = (1-eps) F_{lam0} + eps K sea exactamente una ley del modelo (mu', lam'):
#   eps(mu', lam') = 1 - 1/sup_v g_{lam0}(v)/g_{lam'}(v - mu').  (escala log, V = log W)
import sys, numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
def logg(v, lam): return v + norm.logpdf(np.exp(v) - lam) - norm.logcdf(lam)
v = np.linspace(-40, 6, 200001)
def eps_needed(lam0, lp):
    f = lambda mu: np.max(logg(v, lam0) - logg(v - mu, lp))
    r = minimize_scalar(f, bounds=(-10, 10), method="bounded", options={"xatol": 1e-9})
    return 1 - np.exp(-r.fun), r.x
for lam0 in [0.75, -1.0, 3.0]:
    for lp in [-2.25, -2.3, -3, -5, -10, -25]:
        e, mu = eps_needed(lam0, lp)
        print(f"lam0={lam0} lam'={lp}: eps={e:.4f} (mu'={mu:.3f})", flush=True)
