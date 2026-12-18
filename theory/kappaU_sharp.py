# kappa_U exacto (uniforme en K): sup_K Delta / M0, con Delta = H_K(eta0) - inf_eta H_K(eta), modelo homogeneo sigma0 = 1.
# sup_K se alcanza con masas puntuales: sup_K int (f_eta^a - f0^a) dK = sup_z (f_eta^a - f0^a).
# Delta*(eps) = sup_eta { M0 - M(eta) - (1+1/a)(1-eps)(M0 - I(eta)) + (1+1/a) eps sup_z (f_eta^a - f0^a) }.
import sys
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize, brentq
import interior_check as m

LAM0 = 0.75
Z = np.concatenate([np.linspace(0, 1e-3, 50), np.geomspace(1e-3, 60, 4000)])

def setA(a): m.A = a

def logf(z, ls, lam):
    s = np.exp(ls); return norm.logpdf(z / s - lam) - ls - norm.logcdf(lam)

def parts_int(p):
    ls, lam = p; a = m.A
    M = np.exp(-a * ls) * m.m_alpha(lam)
    I = (M - m.Hint(p, LAM0, 0.0, 1.0)) / (1 + 1 / a)
    f0a = np.exp(a * logf(Z, 0.0, LAM0)); fa = np.exp(a * logf(Z, ls, lam))
    return M, I, np.max(fa - f0a)

def parts_face(lr):
    a = m.A; r = np.exp(lr)
    M = r ** a / (1 + a)
    I = (M - m.Hface(lr, LAM0, 0.0, 1.0)) / (1 + 1 / a)
    f0a = np.exp(a * logf(Z, 0.0, LAM0)); fa = np.exp(a * (lr - r * Z))
    return M, I, np.max(fa - f0a)

def delta(M, I, S, eps, M0):
    a = m.A
    return M0 - M - (1 + 1 / a) * (1 - eps) * (M0 - I) + (1 + 1 / a) * eps * S

def kappaU_sharp(eps):
    a = m.A; M0 = m.m_alpha(LAM0)
    best = -np.inf
    # interior: multiarranque
    for ls0 in np.linspace(-4, 3, 8):
        for l0 in np.linspace(-6, 6, 7):
            f = lambda p: -delta(*parts_int(p), eps, M0)
            r = minimize(f, [ls0, l0], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 2000})
            best = max(best, -r.fun)
    for lr0 in np.linspace(-6, 4, 11):
        f = lambda q: -delta(*parts_face(q[0]), eps, M0)
        r = minimize(f, [lr0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12})
        best = max(best, -r.fun)
    return best / M0

def kappas(eps):
    a = m.A; c1 = 1 - (1 + a) ** 2 * eps / a; kL = (1 - eps * (1 + a)) / a
    km = (1 / (1 + a)) * (a / ((1 + a) * c1)) ** a * ((1 + 1 / a) * (1 - eps)) ** (1 + a)
    return kL, km - kL

if __name__ == "__main__":
    for a in [0.1, 0.25, 0.5, 1.0]:
        setA(a)
        top = a / (1 + a) ** 2
        for eps in [0.25 * top, 0.5 * top, 0.75 * top]:
            kL, kU = kappas(eps); kUs = kappaU_sharp(eps)
            print(f"alpha={a:4}: eps={eps:.4f}  kappa_L={kL:.4f}  kappa_U(Holder)={kU:.4f}  kappa_U(exacto)={kUs:.4f}  razon={kUs/kU:.3f}", flush=True)
