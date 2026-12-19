# Numerical point-mass threshold eps*_pm(alpha; lambda0) (Section C.4 and Table A.1 of the Supplementary Material): face slope of Lemma C.2 by quadrature, near-face grid in (log r, log w), interior multistart; t scanned over 34 log-spaced multiples of E_F Z with local refinement; bisection in eps.
# Modelo homogeneo con sigma0 = 1. Para (eps, t): la cara gana si el minimo de H sobre E es <= inf sobre el interior.
# Interior: (i) malla y Nelder-Mead en (log sigma, lambda), lambda en [lam_lo, 8]; (ii) cerca de la cara, coordenadas
# invariantes de escala (log r, log w), w = 1/(2 lambda^2) en [1e-12, 1/(2 lam_lo^2)], sigma = -lambda/r.
# t recorre una malla t = s * E_F(Z), s en [0.01, 40]; eps* = menor eps (biseccion en log eps) con max_t gap > 0.
import sys, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm
import interior_check as m

def setup(a): m.A = a

def Hint(ls, lam, l, e, t):
    with np.errstate(all="ignore"):
        v = m.Hint((ls, lam), l, e, t)
    return np.where(np.isfinite(v), v, np.inf)

def face_min(l, e, t, ret_r=False):
    g = np.linspace(-8, 7, 7501); v = m.Hface(g, l, e, t); i = int(np.argmin(v))
    r = minimize_scalar(lambda q: m.Hface(q, l, e, t), bounds=(g[max(i-1, 0)], g[min(i+1, len(g)-1)]), method="bounded", options={"xatol": 1e-12})
    val, lr = (v[i], g[i]) if v[i] < r.fun else (r.fun, r.x)
    return (val, np.exp(lr)) if ret_r else val

def face_slope(l, e, t, r):
    # A = d/du H(r, u) en u = 0+ (Lema C.2), u = -eta2, con sigma0 = 1 y ley verdadera TPN(l)
    from scipy.integrate import quad
    a = m.A; f0 = lambda z: np.exp(norm.logpdf(z - l) - norm.logcdf(l))
    up = max(l, 0) + 40
    I0 = quad(lambda z: np.exp(-a * r * z) * f0(z), 0, up, limit=400, epsabs=0, epsrel=1e-13)[0]
    I2 = quad(lambda z: z * z * np.exp(-a * r * z) * f0(z), 0, up, limit=400, epsabs=0, epsrel=1e-13)[0]
    dM = r ** a * (2 / r ** 2) * (1 - 1 / (1 + a) ** 2)
    dF = (1 - e) * r ** a * (2 / r ** 2 * I0 - I2) + e * r ** a * np.exp(-a * r * t) * (2 / r ** 2 - t * t)
    return dM - (1 + a) * dF

def interior_min(l, e, t, lam_lo):
    LS, LA = np.meshgrid(np.linspace(-9, 4, 131), np.linspace(lam_lo, 8, 161))
    V = Hint(LS, LA, l, e, t); idx = np.argsort(V.ravel())[:4]; best = np.inf
    for k in idx:
        r = minimize(lambda p: float(Hint(p[0], min(max(p[1], lam_lo), 8.0), l, e, t)), [LS.ravel()[k], LA.ravel()[k]],
                     method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
        best = min(best, r.fun, V.ravel()[k])
    return best

def near_face_min(l, e, t, lam_lo, rs):
    wmax = 1 / (2 * lam_lo ** 2)
    def f(lr, lw):
        lw = np.clip(lw, np.log(1e-6), np.log(wmax)); lam = -1 / np.sqrt(2 * np.exp(lw)); s = -lam / np.exp(lr)
        return Hint(np.log(s), lam, l, e, t)
    LR, LW = np.meshgrid(np.linspace(np.log(rs) - 5, np.log(rs) + 4, 181), np.linspace(np.log(1e-6), np.log(wmax), 141))
    V = f(LR, LW); k = np.unravel_index(np.argmin(V), V.shape)
    r = minimize(lambda p: float(f(p[0], p[1])), [LR[k], LW[k]], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
    return min(V[k], r.fun)

def gap(l, e, t, lam_lo, rs):
    # > 0: la cara gana. Requiere pendiente A > 0 en el minimizador de la cara (Lema C.2) y que ningun punto interior
    # explorado (lambda >= lam_lo, o w >= 1e-6 cerca de la cara) quede bajo el minimo de la cara.
    F, r = face_min(l, e, t, ret_r=True)
    A = face_slope(l, e, t, r)
    G = min(interior_min(l, e, t, lam_lo), near_face_min(l, e, t, lam_lo, rs)) - F
    return min(A, G)

def threshold(args):
    a, l = args; setup(a)
    mz = norm.pdf(l) / norm.cdf(l) + l            # E_F Z con sigma0 = 1
    rs = 1 / mz; lam_lo = min(-20.0, 2.5 * l)
    ts = mz * np.exp(np.linspace(np.log(0.01), np.log(40), 34))
    def G(e):
        gs = [gap(l, e, t, lam_lo, rs) for t in ts]; i = int(np.argmax(gs))
        a_, b_ = np.log(ts[max(i - 1, 0)]), np.log(ts[min(i + 1, len(ts) - 1)])
        r = minimize_scalar(lambda q: -gap(l, e, np.exp(q), lam_lo, rs), bounds=(a_, b_), method="bounded", options={"xatol": 2e-3})
        return (-r.fun, np.exp(r.x)) if -r.fun > gs[i] else (gs[i], ts[i])
    lo, hi = np.log(1e-5), np.log(0.35)
    gh = G(np.exp(hi))
    if gh[0] <= 0: return a, l, np.nan, np.nan, "sin cruce"
    best_t = gh[1]
    for _ in range(13):
        mid = (lo + hi) / 2; gm = G(np.exp(mid))
        if gm[0] > 0: hi, best_t = mid, gm[1]
        else: lo = mid
    return a, l, np.exp(lo), np.exp(hi), best_t / mz

if __name__ == "__main__":
    combos = [(a, l) for a in (0.25, 0.5) for l in (0.75, -1.0, -3.0, -6.0, -12.0)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for res in p.imap_unordered(threshold, combos):
            a, l, elo, ehi, ts = res
            print(f"alpha={a} lambda0={l}: eps_pm en [{elo:.6g}, {ehi:.6g}]; 2*lambda0^2*eps_pm = {2*l*l*ehi:.4f}; t*/E_F(Z) = {ts}", flush=True)
