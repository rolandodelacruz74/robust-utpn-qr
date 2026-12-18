# Condicion de existencia del funcional truncado (Teorema T): eps_c(x) < eps_E(alpha; lambda0'(x)) para todo x,
# con lambda0'(x) = lambda0 - c/sigma0(x), S0(x) = Phi(lambda0')/Phi(lambda0),
# eps_c(x) = eps*kappa / ((1-eps) S0(x) + eps*kappa), kappa = K((c,inf)).
# Diseno del Estudio C restringido a |x| <= 3 (X compacto), b en {0,1}; lambda0 = 0.75.
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from epsE import epsE

LAM0 = 0.75
xs = np.linspace(-3, 3, 61)
pts = [(x, b) for x in xs for b in (0.0, 1.0)]
s0 = np.array([np.exp(-1 + 0.4*x - 0.3*b) for x, b in pts])
print("lambda0 = 0.75; X = [-3,3] x {0,1}; sigma0(x) en [%.3f, %.3f]" % (s0.min(), s0.max()))
for alpha in [0.25, 0.5]:
    lam_grid = np.linspace(LAM0 - 0.35, LAM0, 15)
    eE = np.array([epsE(alpha, l, ngrid=200) for l in lam_grid])
    fE = lambda l: np.interp(l, lam_grid, eE)
    print(f"\nalpha = {alpha}: eps_E(alpha; lambda) en lambda = {lam_grid[0]:.2f} ... {LAM0}: {eE[0]:.4f} ... {eE[-1]:.4f}")
    for c in [0.0, 0.01, 0.02]:
        lp = LAM0 - c/s0
        S0 = norm.cdf(lp)/norm.cdf(LAM0)
        e_min = fE(lp).min()
        # mayor eps (contaminacion solo en la cola, kappa = 1) con eps_c(x) < eps_E(lambda0'(x)) para todo x
        def gap(eps):
            ec = eps/((1-eps)*S0 + eps)
            return np.min(fE(lp) - ec)
        epsmax = brentq(gap, 1e-6, 0.3)
        print(f"  c = {c:4.2f}: lambda0' en [{lp.min():.3f}, {lp.max():.3f}], min_x eps_E = {e_min:.4f}; "
              f"eps maximo garantizado (cola, kappa = 1) = {epsmax:.4f}; "
              f"con eps = 0.05: max_x eps_c = {np.max(0.05/(0.95*S0+0.05)):.4f}")
