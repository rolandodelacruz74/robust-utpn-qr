# 1TML / 2TML de Agostinelli, Locatelli, Marazzi y Yohai (2017, CSDA 107, 92-106; arXiv 1512.01473) adaptado a la
# regresion UTPN log-log sin censura. Escala log: y = log z = x'b + V, V con densidad g_lambda(v) = e^v phi(e^v - lam)/Phi(lam)
# (familia de localizacion y forma; sin parametro de escala). Parametro gamma = (b, lam), b incluye el intercepto.
# Etapas: (1) pendientes LAD; (2) Qtau de ALMY (argmin_{mu,lam} de la escala tau de r_j = w_(j) - mu - Q*(u_j, lam)),
# rho_1 bicuadrada c = 1.548, b = 0.5; rho_2 bicuadrada c = 6.08; (3) corte adaptativo (Gervini-Yohai / Marazzi-Yohai) en
# d = l_lam(u) = -log g_lam(u), phi* = t_n; (4) pesos suaves w = omega(l - phi*), omega(t) = rho_T(t/c) 1{t <= 0} (A2 y C^1);
# (5) un paso de Newton (1TML) o dos (2TML) para g(gamma) = h(gamma_tilde).
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
import tml as T

LAM_LO, LAM_HI = -25.0, 40.0          # Theta compacto (B1); la cara no es un punto de Theta

def hfun(lam):  # phi/Phi
    return np.exp(norm.logpdf(lam) - norm.logcdf(lam))

def l_neg(u, lam):  # -log g_lam(u)
    return T.neglog_g(u, lam)

def rho_T(t):
    t = np.abs(t); return np.where(t <= 1, 1 - (1 - t * t) ** 3, 1.0)

def omega(t, c):
    """A2: no creciente, 1 en -inf, 0 para t > 0; C^1 si c > 0."""
    return np.where(t <= 0, rho_T(t / c), 0.0)

# ---------------- etapa 2: Qtau de ALMY ----------------
def tau_scale_almy(r, c1=1.548, c2=6.08, b=0.5):
    s = T.mscale(r, c=c1, b=b)
    if s <= 0: return 0.0
    return s * np.sqrt(np.mean(rho_T(r / (s * c2))))

def qtau_almy(w):
    """argmin_{mu, lam in [LAM_LO, LAM_HI]} tau(w_(j) - mu - Q*(u_j, lam)), u_j = (j - 0.5)/n."""
    ws = np.sort(w); n = len(ws); p = (np.arange(1, n + 1) - 0.5) / n
    def crit_lam(lam):
        q = T.v_quant(p, lam); d = ws - q
        f = lambda mu: tau_scale_almy(d - mu)
        m0 = np.median(d); s0 = np.median(np.abs(d - m0)) + 1e-12
        r = minimize_scalar(f, bounds=(m0 - 3 * s0, m0 + 3 * s0), method="bounded", options={"xatol": 1e-8})
        return r.fun, r.x
    grid = np.concatenate([np.linspace(LAM_LO, -5, 9), np.linspace(-4.5, 6, 22), np.linspace(7, LAM_HI, 12)])
    vals = [crit_lam(l)[0] for l in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    r = minimize_scalar(lambda l: crit_lam(l)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    lam = r.x if r.fun <= vals[i] else grid[i]
    return crit_lam(lam)[1], lam

def start(X, y):
    """Inicio LAD-Qtau: pendientes LAD (sqrt(n)-consistentes) e (intercepto, lambda) por Qtau de ALMY en los residuos."""
    bl = T.l1_fit(X, y)
    w = y - X[:, 1:] @ bl[1:]
    mu, lam = qtau_almy(w)
    b = bl.copy(); b[0] = mu
    return b, lam

# ---------------- score, Hessiano y correccion h ----------------
def score(X, y, b, lam):
    u = y - X @ b; s = np.exp(u)
    psi_b = s * (s - lam) - 1.0                     # d/du log g = 1 - s(s - lam); d/db = -x * (d/du)
    vb = X * psi_b[:, None]
    vl = (s - lam) - hfun(lam)
    return np.column_stack([vb, vl])

def hess_terms(X, y, b, lam):
    """Derivadas de las componentes del score respecto de (b, lam), por observacion."""
    u = y - X @ b; s = np.exp(u)
    d_bb = -(2 * s * s - lam * s)                   # d psi_b / du * (du/db = -x): psi_b' = s(2s - lam)
    d_bl = -s                                      # d psi_b / d lam
    hp = -hfun(lam) * (lam + hfun(lam))            # h'(lam)
    d_ll = -1.0 - hp
    return u, d_bb, d_bl, d_ll

def h_correction(X, lam, phistar, c):
    """h = E_lam[w0(U) v] con U ~ g_lam; componentes b: mean(x) * E[w0 psi_b], lam: E[w0 (S - lam - h(lam))]."""
    if not np.isfinite(phistar):
        return np.zeros(X.shape[1] + 1)
    g = lambda u: np.exp(-l_neg(u, lam))
    w0 = lambda u: float(omega(l_neg(u, lam) - phistar, c))
    vm = T.v_mode(lam)
    a, bnd = T.d_roots(phistar, lam)               # fuera de [a, bnd] el peso es 0
    Eb = quad(lambda u: w0(u) * (np.exp(u) * (np.exp(u) - lam) - 1) * g(u), a, bnd, points=[vm], limit=200)[0]
    El = quad(lambda u: w0(u) * (np.exp(u) - lam - hfun(lam)) * g(u), a, bnd, points=[vm], limit=200)[0]
    return np.append(X.mean(axis=0) * Eb, El)

def newton_step(X, y, b, lam, wts, h):
    n, p = X.shape
    v = score(X, y, b, lam)
    gbar = (wts[:, None] * v).mean(axis=0)
    u, d_bb, d_bl, d_ll = hess_terms(X, y, b, lam)
    J = np.zeros((p + 1, p + 1))
    J[:p, :p] = (X * (wts * d_bb)[:, None]).T @ X / n
    J[:p, p] = J[p, :p] = (X * (wts * d_bl)[:, None]).mean(axis=0)
    J[p, p] = np.mean(wts * d_ll)
    step = np.linalg.solve(J, gbar - h)
    gam = np.append(b, lam) - step
    return gam[:-1], gam[-1], J

def tml1(X, z, c=2.0, steps=1, zeta_p=0.99, start_val=None):
    """1TML (steps=1) o 2TML (steps=2). Devuelve (b, lam), J, phi*, pesos y el inicio."""
    y = np.log(z)
    b, lam = start(X, y) if start_val is None else start_val
    b0, lam0 = b.copy(), lam
    out = None
    for k in range(steps):
        u = y - X @ b
        t_n, roots, kk, keep = T.adaptive_cut(u, lam, zeta_p)
        phistar = t_n
        wts = np.ones(len(y)) if not np.isfinite(phistar) else omega(l_neg(u, lam) - phistar, c)
        h = h_correction(X, lam, phistar, c)
        b, lam, J = newton_step(X, y, b, lam, wts, h)
        out = dict(J=J, phistar=phistar, wts=wts, h=h, k=kk)
    out.update(start=(b0, lam0))
    return b, lam, out

def sandwich_1tml(X, z, b, lam, wts, h):
    """Variante del sandwich de ALMY (Observacion 1): score y J en el estimador, pesos y h del inicio."""
    y = np.log(z); n = len(y)
    v = score(X, y, b, lam); r = wts[:, None] * v - h
    u, d_bb, d_bl, d_ll = hess_terms(X, y, b, lam)
    p = X.shape[1]; J = np.zeros((p + 1, p + 1))
    J[:p, :p] = (X * (wts * d_bb)[:, None]).T @ X / n
    J[:p, p] = J[p, :p] = (X * (wts * d_bl)[:, None]).mean(axis=0)
    J[p, p] = np.mean(wts * d_ll)
    Ji = np.linalg.inv(J)
    return np.sqrt(np.diag(Ji @ (r.T @ r / n) @ Ji.T / n))

# ---------------- variante con Jacobiano esperado (Fisher scoring) ----------------
def expected_J(X, lam, phistar, c):
    """E_gamma~[w0 grad v] con U ~ g_lam y x empirico: asintoticamente igual a J (ambos -> G), mas estable en muestra finita."""
    g = lambda u: np.exp(-l_neg(u, lam))
    if np.isfinite(phistar):
        w0 = lambda u: float(omega(l_neg(u, lam) - phistar, c)); a, bnd = T.d_roots(phistar, lam)
    else:
        w0 = lambda u: 1.0; a, bnd = -40.0, 6.0
    vm = T.v_mode(lam)
    E = lambda f: quad(lambda u: w0(u) * f(u) * g(u), a, bnd, points=[vm], limit=200)[0]
    e_bb = E(lambda u: -(2 * np.exp(2 * u) - lam * np.exp(u)))
    e_bl = E(lambda u: -np.exp(u))
    hp = -hfun(lam) * (lam + hfun(lam))
    e_ll = E(lambda u: -1.0 - hp)
    n, p = X.shape
    J = np.zeros((p + 1, p + 1))
    J[:p, :p] = e_bb * X.T @ X / n
    J[:p, p] = J[p, :p] = e_bl * X.mean(axis=0)
    J[p, p] = e_ll
    return J

def tml1_fs(X, z, c=2.0, steps=1, zeta_p=0.99, start_val=None):
    """1TML/2TML con Jacobiano esperado bajo el modelo en el valor actual."""
    y = np.log(z); n, p = X.shape
    b, lam = start(X, y) if start_val is None else start_val
    b0, lam0 = b.copy(), lam
    for k in range(steps):
        u = y - X @ b
        t_n, roots, kk, keep = T.adaptive_cut(u, lam, zeta_p)
        phistar = t_n
        wts = np.ones(n) if not np.isfinite(phistar) else omega(l_neg(u, lam) - phistar, c)
        h = h_correction(X, lam, phistar, c)
        v = score(X, y, b, lam); gbar = (wts[:, None] * v).mean(axis=0)
        J = expected_J(X, lam, phistar, c)
        gam = np.append(b, lam) - np.linalg.solve(J, gbar - h)
        b, lam = gam[:-1], gam[-1]
        out = dict(J=J, phistar=phistar, wts=wts, h=h, k=kk)
    out.update(start=(b0, lam0))
    return b, lam, out

def sandwich_fs(X, z, b, lam, wts, h, phistar, c=2.0):
    """Sandwich con el Jacobiano esperado en el estimador y pesos/h del ultimo paso."""
    y = np.log(z); n = len(y)
    r = wts[:, None] * score(X, y, b, lam) - h
    J = expected_J(X, lam, phistar, c); Ji = np.linalg.inv(J)
    return np.sqrt(np.diag(Ji @ (r.T @ r / n) @ Ji.T / n))
