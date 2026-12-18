# Estimador practico para la regresion UTPN log-log: Qtau -> 1TML con corte adaptativo.
# Modelo: log z = x'beta + V, V = log W, W ~ TPN(lambda) en (0, inf).
# Etapa 0: pendientes por regresion L1 de log z en x (programacion lineal).
# Etapa 1 (Qtau): para cada lambda en una malla (mas la cara, lambda = -inf), d_i = u_(i) - G_lambda^{-1}(p_i),
#   mu = mediana(d), escala tau de d - mu; se elige lambda con menor escala; intercepto = b0 + mu.
# Etapa 2 (1TML): d_i = -log g_lambda(v_i), v_i = log z_i - x_i'beta~; corte adaptativo de Marazzi y Yohai (2004):
#   eta = sup_{t >= zeta} {F_d(t) - F_n(t)}^+, se rechazan las floor(n eta) observaciones con mayor d;
#   verosimilitud condicional a v en [v-(t_n), v+(t_n)] (cotas fijas en z: [sigma~_i e^{v-}, sigma~_i e^{v+}]),
#   opcionalmente ademas z > c (TML-T). Se maximiza partiendo del inicial.
import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar, brentq
from scipy.stats import norm

FACE = -np.inf
LAM_GRID = np.concatenate([np.linspace(-25, -5, 41), np.linspace(-5, 10, 301)[1:], np.linspace(10, 40, 31)[1:]])

# ---------- utilidades de la ley de V = log W ----------
def w_quant(p, lam):
    """Cuantil p de W ~ TPN(lam); en la cara (lam = -inf) se devuelve el cuantil de la exponencial estandar."""
    if lam == FACE:
        return -np.log1p(-p)
    return lam + norm.isf((1 - p) * norm.cdf(lam))

def v_quant(p, lam):
    return np.log(w_quant(p, lam))

def neglog_g(v, lam):
    """-log de la densidad de V = log W (en la cara: V = log E, E exponencial estandar)."""
    if lam == FACE:
        return -v + np.exp(v)
    return -v + 0.5 * np.log(2 * np.pi) + 0.5 * (np.exp(v) - lam) ** 2 + norm.logcdf(lam)

def G_cdf(v, lam):
    if lam == FACE:
        return -np.expm1(-np.exp(v))
    a = np.exp(v) - lam
    # forma estable: con lambda < 0, Phi(a) - Phi(-lambda) cancela; se usan supervivencias
    return (norm.sf(-lam) - norm.sf(a)) / norm.cdf(lam) if lam < 0 else (norm.cdf(a) - norm.cdf(-lam)) / norm.cdf(lam)

def v_mode(lam):
    return 0.0 if lam == FACE else np.log((lam + np.sqrt(lam * lam + 4)) / 2)

def d_roots(t, lam):
    vm = v_mode(lam); f = lambda v: neglog_g(v, lam) - t
    if f(vm) >= 0:
        return vm, vm
    lo = vm - 1.0
    while f(lo) < 0: lo -= 2 * (vm - lo)
    hi = vm + 0.5
    while f(hi) < 0: hi += (hi - vm)
    return brentq(f, lo, vm, xtol=1e-12), brentq(f, vm, hi, xtol=1e-12)

def F_d(t, lam):
    a, b = d_roots(t, lam)
    return G_cdf(b, lam) - G_cdf(a, lam)   # P(d(V) <= t) = P(V in [a, b])

# ---------- etapa 0: L1 ----------
def l1_fit(X, y):
    n, p = X.shape
    c = np.concatenate([np.zeros(p), np.ones(n), np.ones(n)])
    A = np.hstack([X, np.eye(n), -np.eye(n)])
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    r = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    return r.x[:p]

# ---------- escala tau ----------
def rho_bisq(u, c):
    u = np.minimum(np.abs(u) / c, 1.0)
    return 1 - (1 - u * u) ** 3

def mscale(r, c=1.547, b=0.5, it=30):
    s = np.median(np.abs(r)) / 0.6745
    if s <= 0:
        return 0.0
    for _ in range(it):
        s = s * np.sqrt(np.mean(rho_bisq(r / s, c)) / b)
    return s

def tau_scale(r, c2=3.0):
    """Escala tau de Yohai y Zamar (1988), sin constante de normalizacion (solo se compara entre lambdas)."""
    s = mscale(r)
    return 0.0 if s <= 0 else s * np.sqrt(np.mean(rho_bisq(r / s, c2)))

def qtau(X, z):
    y = np.log(z); b = l1_fit(X, y); u = np.sort(y - X @ b); n = len(u)
    p = (np.arange(1, n + 1) - 0.5) / n
    def crit(lam):
        q = v_quant(p, lam); d = u - q; mu = np.median(d)
        return tau_scale(d - mu), mu
    vals = [crit(l)[0] for l in LAM_GRID]
    face_val = crit(FACE)[0]
    i = int(np.argmin(vals))
    if face_val < vals[i]:
        lam = FACE
    else:
        lo = LAM_GRID[max(i - 1, 0)]; hi = LAM_GRID[min(i + 1, len(LAM_GRID) - 1)]
        r = minimize_scalar(lambda l: crit(l)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
        lam = r.x if r.fun < vals[i] else LAM_GRID[i]
    mu = crit(lam)[1]
    beta = b.copy(); beta[0] += mu
    return beta, lam

# ---------- etapa 2: corte adaptativo y TML ----------
def adaptive_cut(v, lam, zeta_p=0.99):
    d = neglog_g(v, lam); n = len(d); ds = np.sort(d)
    # zeta: cuantil zeta_p de la ley modelo de d
    hi = np.max(ds) + 50
    zeta = brentq(lambda t: F_d(t, lam) - zeta_p, neglog_g(v_mode(lam), lam) + 1e-9, hi + 100)
    eta = 0.0
    for j in range(n):
        if ds[j] >= zeta:
            eta = max(eta, F_d(ds[j], lam) - j / n)   # F_n(t-) = j/n en t = ds[j] (indice 0)
    k = int(np.floor(n * eta))
    if k == 0:
        return np.inf, (-np.inf, np.inf), 0, np.ones(n, bool)
    t_n = ds[n - k - 1]
    keep = d <= t_n                       # retencion por el valor de d, no por las cotas recalculadas
    return t_n, d_roots(t_n, lam), k, keep

def log_diff_cdf(a, b):
    """log(Phi(b) - Phi(a)) para a < b, estable en ambas colas."""
    with np.errstate(divide="ignore", invalid="ignore"):
        la, lb = norm.logsf(a), norm.logsf(b); ca, cb = norm.logcdf(a), norm.logcdf(b)
        return np.where(a > 0, la + np.log1p(-np.exp(lb - la)), cb + np.log1p(-np.exp(ca - cb)))

def tml_loss(th, X, z, L, U, keep=None):
    """-log verosimilitud condicional a z en [L_i, U_i] (vector; 0 para las observaciones no retenidas)."""
    l = X @ th[:-1]; lam = th[-1]; s = np.exp(l)
    if keep is None:
        keep = (z > L) & (z < U)
    a = L / s - lam; b = np.where(np.isinf(U), np.inf, U / s - lam)
    ll = -l - 0.5 * np.log(2 * np.pi) - 0.5 * (z / s - lam) ** 2 - log_diff_cdf(a, b)
    return np.where(keep, -ll, 0.0)

def tml(X, z, beta0, lam0, c=0.0, zeta_p=0.99):
    lam_s = -30.0 if lam0 == FACE else lam0
    if lam0 == FACE:  # en la cara, el intercepto es log de la media exponencial; TPN(-30) ~ Exp(tasa 30): log sigma = b0 + log 30
        beta0 = beta0.copy(); beta0[0] += np.log(30.0)
    s0 = np.exp(X @ beta0)
    v = np.log(z) - np.log(s0)
    t_n, (vm, vp), k, keep = adaptive_cut(v, lam_s, zeta_p)
    L = np.maximum(s0 * np.exp(vm), c); U = s0 * np.exp(vp)
    keep = keep & (z > c)
    th0 = np.append(beta0, lam_s)
    obj = lambda th: tml_loss(th, X, z, L, U, keep).mean()
    r = minimize(obj, th0, method="BFGS", options={"gtol": 1e-9, "maxiter": 3000})
    return r.x, L, U, k, keep
