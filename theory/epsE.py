# epsilon_E(alpha; lambda0) de la nota homogenea (eq. epsE), con sigma0 = 1 (invariancia de escala).
import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm

def epsE(alpha, lam0, ngrid=400):
    f0 = lambda z: norm.pdf(z - lam0) / norm.cdf(lam0)
    M0 = (2*np.pi)**(-alpha/2) * (1+alpha)**-0.5 * norm.cdf(lam0*np.sqrt(1+alpha)) / norm.cdf(lam0)**(1+alpha)
    def rho(logr):
        r = np.exp(logr)
        I = integrate.quad(lambda z: f0(z) * (r*np.exp(-r*z))**alpha, 0, max(lam0, 0) + 12, limit=200)[0]
        d = r**alpha/(1+alpha) - (1+1/alpha)*I + M0/alpha
        a = alpha/(1+alpha)*d
        zz = np.linspace(0, max(lam0, 0) + 12, 4001)
        sup = np.max((r*np.exp(-r*zz))**alpha - f0(zz)**alpha)
        b = sup + alpha/(1+alpha)*(M0 - r**alpha/(1+alpha))
        return a/(a+b) if b > 0 else 1.0
    grid = np.linspace(-6, 6, ngrid)
    vals = np.array([rho(g) for g in grid])
    i = np.argmin(vals)
    res = optimize.minimize_scalar(rho, bounds=(grid[max(i-1,0)], grid[min(i+1,ngrid-1)]), method="bounded")
    # cota demostrada eps_E <= alpha/(1+alpha)^2 (H-Lema 6); la grilla en r no cubre r grande para lambda0 grande
    return min(res.fun, vals[i], alpha / (1 + alpha) ** 2)

if __name__ == "__main__":
    for a in [0.1, 0.25, 0.5, 1.0]:
        print(a, round(epsE(a, 0.75), 4))
