# Nucleo del estudio de simulacion del paper 2 (estimacion robusta en regresion UTPN log-log).
# Modelo: z = -log y, z | x ~ TPN(sigma(x), lambda), log sigma(x) = x'beta, x = (1, x1, b), x1 ~ N(0,1) truncada a [-3, 3],
# b ~ Bernoulli(0.5). beta0 = (-1, 0.4, -0.3) (diseno del Estudio C del paper 1).
# Estimadores: MLE; MDPDE(alpha); MDPDE-T(alpha, c) (verosimilitud truncada en z > c, objetivo DPD sobre la ley condicional);
# MDPDE-T con c seleccionado por la prueba de exceso en el borde (theory/boundary_excess.tex); 2TML-FS (theory/onetml_utpn.tex).
# MLE y MDPDE: minimo de tres busquedas locales (inicio robusto LAD-Qtau, minimos cuadrados recortados y uno en la cara), lambda en
# [-60, 60]; ajuste "en la cara" si lambda_hat < -15.
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "theory"))
_argv = sys.argv; sys.argv = sys.argv[:1]
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, truncnorm
from scipy.special import ndtri_exp
import tml as T
import tml1 as A
sys.argv = _argv
from scipy.special import ndtr, log_ndtr, ndtri

class _FastNorm:
    # sustituto numericamente equivalente de scipy.stats.norm para escalares/arreglos (sin la sobrecarga de rv_continuous)
    cdf = staticmethod(ndtr)
    logcdf = staticmethod(log_ndtr)
    sf = staticmethod(lambda x: ndtr(-np.asarray(x)))
    logsf = staticmethod(lambda x: log_ndtr(-np.asarray(x)))
    logpdf = staticmethod(lambda x: -0.5 * np.asarray(x) ** 2 - 0.5 * np.log(2 * np.pi))
    pdf = staticmethod(lambda x: np.exp(-0.5 * np.asarray(x) ** 2) / np.sqrt(2 * np.pi))
    ppf = staticmethod(ndtri)
    isf = staticmethod(lambda q: -ndtri(np.asarray(q)))
    @staticmethod
    def rvs(*a, **k):
        return norm.rvs(*a, **k)
T.norm = _FastNorm; A.norm = _FastNorm

L2PI = np.log(2 * np.pi)
BETA0 = np.array([-1.0, 0.4, -0.3])
FACE_LAM = -15.0
LAM_BOUNDS = (-60.0, 60.0)
TAUS = np.array([0.1, 0.5, 0.9])
_xg = np.linspace(-2, 2, 21)
XREF = np.vstack([np.column_stack([np.ones(21), _xg, np.full(21, bb)]) for bb in (0.0, 1.0)])   # 42 puntos de referencia
GRID_C = [0.0025, 0.005, 0.01, 0.02, 0.04]

# ---------------- datos ----------------
def design(n, rng):
    x = truncnorm.rvs(-3, 3, size=n, random_state=rng)
    b = (rng.random(n) < 0.5).astype(float)
    return np.column_stack([np.ones(n), x, b])

def sample_z(X, beta, lam, rng):
    s = np.exp(X @ beta); u = rng.random(X.shape[0])
    # W = lam + Phi^{-1}(Phi(-lam) + u Phi(lam)) en forma estable: W = lam - Phi^{-1}((1-u) Phi(lam))
    w = lam - ndtri_exp(np.log1p(-u) + log_ndtr(lam))
    return s * w

def contaminate(z, X, cont, beta, rng):
    """cont: lista de (eps, tipo, valor). Tipos: 'pt' (z = valor), 'unif' (z ~ U(0, valor)),
    'eqv' (z = valor * sigma0(x), masa puntual equivariante en escala). Se reemplazan floor(eps n) observaciones (ceil(eps n) si el cuarto elemento es 'ceil')."""
    z = z.copy(); n = len(z); free = np.arange(n); rng.shuffle(free); pos = 0
    for item in cont:
        eps, kind, val = item[:3]; rnd = item[3] if len(item) > 3 else "floor"
        k = int(np.floor(eps * n + 1e-9)) if rnd == "floor" else int(np.ceil(eps * n - 1e-9)); idx = free[pos:pos + k]; pos += k
        if kind == "pt":
            z[idx] = val
        elif kind == "unif":
            z[idx] = rng.random(k) * val
        elif kind == "eqv":
            z[idx] = val * np.exp(X[idx] @ beta)
    return z

# ---------------- perdida DPD (truncada) con gradiente analitico ----------------
def _rho(a):  # phi/Phi estable
    return np.exp(-0.5 * a * a - 0.5 * L2PI - log_ndtr(a))

def loss_grad(th, X, z, alpha, c):
    """Perdida por observacion y su gradiente (n x k). Observaciones con z <= c aportan 0 (si c > 0)."""
    l = X @ th[:-1]; lam = th[-1]; s = np.exp(l)
    lc = lam - c / s; t = (z - c) / s; r = t - lc
    logf = -l - 0.5 * L2PI - 0.5 * r * r - log_ndtr(lc)
    rl = _rho(lc)
    dlogf_l = -1.0 + r * (t + c / s) - rl * (c / s)
    dlogf_lam = r - rl
    if alpha == 0:
        out = -logf; gl = -dlogf_l; glam = -dlogf_lam
    else:
        sa = np.sqrt(1 + alpha)
        logm = -alpha * l - alpha / 2 * L2PI - 0.5 * np.log(1 + alpha) + log_ndtr(lc * sa) - (1 + alpha) * log_ndtr(lc)
        dm_lam = sa * _rho(lc * sa) - (1 + alpha) * rl
        dm_l = -alpha + dm_lam * (c / s)
        M = np.exp(logm); fa = np.exp(alpha * logf)
        out = M - (1 + 1 / alpha) * fa
        gl = M * dm_l - (1 + alpha) * fa * dlogf_l
        glam = M * dm_lam - (1 + alpha) * fa * dlogf_lam
    keep = (z > c) if c > 0 else np.ones(len(z), bool)
    out = np.where(keep, out, 0.0); gl = np.where(keep, gl, 0.0); glam = np.where(keep, glam, 0.0)
    G = np.column_stack([X * gl[:, None], glam])
    return out, G

def obj(th, X, z, alpha, c):
    with np.errstate(all="ignore"):
        o, G = loss_grad(th, X, z, alpha, c)
        f, g = o.mean(), G.mean(axis=0)
    if not (np.isfinite(f) and np.all(np.isfinite(g))):
        return 1e10, np.zeros(len(th))       # punto no evaluable (desborde en la busqueda de linea): se rechaza
    return f, g

def local_fit(X, z, alpha, c, th0, polish=False):
    bnds = [(None, None)] * (len(th0) - 1) + [LAM_BOUNDS]
    th0 = th0.copy(); th0[-1] = np.clip(th0[-1], *LAM_BOUNDS)
    r = minimize(obj, th0, args=(X, z, alpha, c), jac=True, method="L-BFGS-B", bounds=bnds,
                 options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10})
    if polish and not r.success:       # reinicio desde el punto de parada (busqueda de linea fallida cerca de la cara)
        r2 = minimize(obj, r.x, args=(X, z, alpha, c), jac=True, method="L-BFGS-B", bounds=bnds,
                      options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10})
        if np.isfinite(r2.fun) and r2.fun <= r.fun:
            r = r2
    f = r.fun if np.isfinite(r.fun) and r.fun < 1e9 else np.inf
    return r.x, f

def starts(X, z, robust):
    """Inicios: robusto LAD-Qtau (tml1.start), minimos cuadrados de log z sobre z > cuantil 0.1, y uno en la cara."""
    b, l = robust
    if not np.isfinite(l) or l <= A.LAM_LO + 1e-6:
        b = b.copy(); b[0] += np.log(30.0); l = -30.0
    keep = z > np.quantile(z, 0.1)
    g = np.linalg.lstsq(X[keep], np.log(z[keep]), rcond=None)[0]; g[0] -= 0.1
    gf = g.copy(); gf[0] += 0.1 + np.log(30.0)                      # inicio en la cara: media sigma/|lambda| ~ exp(x'g)
    return [np.append(b, l), np.append(g, 0.5), np.append(gf, -30.0)]

def fit(X, z, alpha, c, st, polish=False):
    best = None
    for th0 in st:
        th, f = local_fit(X, z, alpha, c, th0, polish)
        if best is None or f < best[1]:
            best = (th, f)
    return best[0]

def sandwich_se(X, z, alpha, c, th, h=1e-5):
    n, k = X.shape[0], len(th)
    _, G = loss_grad(th, X, z, alpha, c)
    H = np.zeros((k, k))
    for j in range(k):
        e = np.zeros(k); e[j] = h
        H[:, j] = (obj(th + e, X, z, alpha, c)[1] - obj(th - e, X, z, alpha, c)[1]) / (2 * h)
    H = (H + H.T) / 2
    Hi = np.linalg.inv(H)
    V = Hi @ (G.T @ G / n) @ Hi / n
    return np.sqrt(np.clip(np.diag(V), 0, None)), H

# ---------------- prueba de exceso en el borde y seleccion de c ----------------
def _logS(c, th, X):
    s = np.exp(X @ th[:-1]); lam = th[-1]
    return log_ndtr(lam - c / s) - log_ndtr(lam)

def band_prob(a, b, th, X):
    return np.exp(_logS(a, th, X)) - np.exp(_logS(b, th, X))

def band_stat(X, z, a, b, th, alpha):
    p = band_prob(a, b, th, X); N = np.sum((z > a) & (z <= b)); E = p.sum()
    se, H = sandwich_se(X, z, alpha, b, th)
    _, G = loss_grad(th, X, z, alpha, b); n = len(z)
    Hi = np.linalg.inv(H); V = Hi @ (G.T @ G / n) @ Hi / n
    k = len(th); g = np.zeros(k); h = 1e-6
    for j in range(k):
        e = np.zeros(k); e[j] = h
        g[j] = (band_prob(a, b, th + e, X).sum() - band_prob(a, b, th - e, X).sum()) / (2 * h)
    var = np.sum(p * (1 - p)) + g @ V @ g
    skew = np.sum(p * (1 - p) * (1 - 2 * p)) / var ** 1.5
    return N, E, var, skew, se

def reject(N, E, var, skew, level):
    zc = norm.isf(level)
    return (N - 0.5 - E) / np.sqrt(var) > zc + skew / 6 * (zc ** 2 - 1)

def select_c(X, z, alpha, st, grid=GRID_C, level=0.05):
    """Bandas (c_{j-1}, c_j]; ajuste MDPDE-T en c_j; Bonferroni sobre K bandas; c_hat = c_J, J mayor banda significativa.
    Si ninguna es significativa, c_hat = 0 (MDPDE sin truncar). Devuelve c_hat, ajuste y EE en c_hat."""
    K = len(grid); prev = 0.0; fits = {}; sig = []
    for j, cj in enumerate(grid):
        th = fit(X, z, alpha, cj, st)
        N, E, var, skew, se = band_stat(X, z, prev, cj, th, alpha)
        fits[cj] = (th, se)
        if reject(N, E, var, skew, level / K):
            sig.append(j)
        prev = cj
    if sig:
        ch = grid[max(sig)]; return ch, fits[ch][0], fits[ch][1]
    th = fit(X, z, alpha, 0.0, st)
    return 0.0, th, sandwich_se(X, z, alpha, 0.0, th)[0]

# ---------------- cuantiles condicionales de y ----------------
def q_y(th, Xr, taus=TAUS):
    """Q_Y(tau | x) = exp(-sigma(x) w_{1-tau}(lambda)), w_p = lambda - Phi^{-1}((1-p) Phi(lambda))."""
    s = np.exp(Xr @ th[:-1]); lam = th[-1]; out = np.empty((len(taus), Xr.shape[0]))
    for i, tau in enumerate(taus):
        p = 1 - tau
        w = lam - ndtri_exp(np.log1p(-p) + log_ndtr(lam))
        out[i] = np.exp(-s * w)
    return out
