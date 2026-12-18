# Funcional poblacional del MDPDE truncado (Estudio C, lambda0 = 0.75, 5% en z = 3) y comparacion con la cara.
# Objetivo: E[1{Z>c} h_c] = P_G(Z>c|x) M(eta') - (1+1/a)[(1-eps) int_c^inf f_c^a f0 dz + eps f_c^a(z_c)] promediado en X.
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
L2PI = np.log(2*np.pi)
BETA0 = np.array([-1.0, 0.4, -0.3]); LAM0 = 0.75; TH0 = np.append(BETA0, LAM0)

def pop(th, X, a, c, eps, zc):
    l = X @ th[:-1]; lam = th[-1]; s = np.exp(l); l0 = X @ BETA0; s0 = np.exp(l0)
    lamc = lam - c/s
    logS = norm.logcdf(lamc) - norm.logcdf(lam)                   # log P_theta(Z>c)
    M = np.exp(-a*l - a/2*L2PI - 0.5*np.log(1+a) + norm.logcdf(lamc*np.sqrt(1+a)) - (1+a)*norm.logcdf(lamc))
    A = a/(2*s**2) + 1/(2*s0**2); B = a*lam/s + LAM0/s0; C = (a*lam**2 + LAM0**2)/2
    logc = -a*l - a/2*L2PI - a*norm.logcdf(lam) - a*logS - l0 - 0.5*L2PI - norm.logcdf(LAM0)
    I = np.exp(logc + 0.5*np.log(np.pi/A) + B**2/(4*A) - C + norm.logcdf((B - 2*A*c)/np.sqrt(2*A)))
    fac = np.exp(a*(-l - 0.5*L2PI - 0.5*(zc/s - lam)**2 - norm.logcdf(lam) - logS)) if zc > c else 0.0
    PG = (1-eps)*np.exp(norm.logcdf(LAM0 - c/s0) - norm.logcdf(LAM0)) + eps*(zc > c)
    return np.mean(PG*M - (1+1/a)*((1-eps)*I + eps*fac))

rng = np.random.default_rng(3)
N = 40000
x = np.clip(rng.standard_normal(N), -3, 3); b = (rng.random(N) < 0.5).astype(float)
X = np.column_stack([np.ones(N), x, b])
print("Funcional poblacional truncado, 5% en z = 3; disenno con |x| <= 3. Valor en el minimo interior frente a la cara (lambda -> -inf).")
for a in [0.25]:
    for c in [0.0, 0.01, 0.02]:
        for eps in [0.05, 0.07]:
            r = minimize(pop, TH0, args=(X, a, c, eps, 3.0), method="Nelder-Mead",
                         options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 20000})
            # cara: lambda = -L, beta = gamma + log(L) e1, minimizar en gamma para L grande
            def face(g, L=2000.0):
                return pop(np.array([g[0] + np.log(L), g[1], g[2], -L]), X, a, c, eps, 3.0)
            rf = minimize(face, np.array([-0.3, 0.4, -0.3]), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 20000})
            print(f"alpha={a} c={c:4.2f} eps={eps:.2f}: interior theta={np.round(r.x,3)} H={r.fun:.6f} | cara (lambda=-2000) H={rf.fun:.6f} "
                  f"| {'interior' if r.fun < rf.fun and r.x[-1] > -10 else 'CARA'}")
