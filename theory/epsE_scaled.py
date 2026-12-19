# eps_E(alpha; lambda0) with a z grid adapted to the scale of the true law (sigma0 = 1); used for Table A.1 of the Supplementary Material
# (2 lambda0^2 eps_E for lambda0 = -1, -3, -6, -12) and Remark 2 (lambda0 = 0.75). Floating point.
import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm

def epsE(alpha, lam0):
    mz = norm.pdf(lam0) / norm.cdf(lam0) + lam0
    lf0 = lambda z: norm.logpdf(z - lam0) - norm.logcdf(lam0)
    M0 = (2 * np.pi) ** (-alpha / 2) * (1 + alpha) ** -0.5 * np.exp(norm.logcdf(lam0 * np.sqrt(1 + alpha)) - (1 + alpha) * norm.logcdf(lam0))
    up = 60 * mz
    zz = np.concatenate([np.linspace(0, 2 * mz, 20001), np.linspace(2 * mz, up, 20001)])
    def chi(lr):
        r = np.exp(lr)
        I = integrate.quad(lambda z: np.exp(lf0(z) + alpha * (np.log(r) - r * z)), 0, up, limit=400, points=[mz, 5 * mz])[0]
        d = r ** alpha / (1 + alpha) - (1 + 1 / alpha) * I + M0 / alpha; a = alpha / (1 + alpha) * d
        sup = np.max(np.exp(alpha * (np.log(r) - r * zz)) - np.exp(alpha * lf0(zz)))
        b = sup + alpha / (1 + alpha) * (M0 - r ** alpha / (1 + alpha))
        return a / (a + b) if b > 0 else 1.0
    c = -np.log(mz); g = np.linspace(c - 6, c + 6, 801); v = np.array([chi(x) for x in g]); i = int(np.argmin(v))
    r = optimize.minimize_scalar(chi, bounds=(g[max(i - 1, 0)], g[min(i + 1, 800)]), method="bounded", options={"xatol": 1e-9})
    return min(r.fun, v[i])

if __name__ == "__main__":
    for a in (0.25, 0.5):
        for l in (0.75, -1.0, -3.0, -6.0, -12.0):
            e = epsE(a, l); print(f"alpha={a} lambda0={l}: eps_E={e:.6g}  2*lambda0^2*eps_E={2 * l * l * e:.4f}")
