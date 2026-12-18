# Diagnostico de exceso de masa en el borde (y cerca de 1) para el MDPDE truncado.
# Banda (a, b] (0 <= a < b): N = #{a < z_i <= b}; esperado E(theta) = sum_i [S_i(a; theta) - S_i(b; theta)],
# S_i(c; theta) = P_theta(Z > c | x_i) = Phi(lambda - c/sigma_i)/Phi(lambda), con theta = MDPDE-T ajustado con umbral b.
# Estadistico T = (N - E(theta_hat)) / sqrt( sum p_i (1 - p_i) + g' V g ), g = grad E, V = sandwich de theta_hat.
# Bajo el modelo, T -> N(0,1) (Proposicion en boundary_excess.tex). Prueba unilateral (exceso).
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
import mc_trunc as m
import tml as T

def logS(c, th, X):
    s = np.exp(X @ th[:-1]); lam = th[-1]
    return norm.logcdf(lam - c / s) - norm.logcdf(lam)

def band_prob(a, b, th, X):
    return np.exp(logS(a, th, X)) - np.exp(logS(b, th, X))

def sandwich_V(loss, th, n):
    k = len(th); h = 1e-6
    G = np.zeros((n, k))
    for j in range(k):
        e = np.zeros(k); e[j] = h
        G[:, j] = (loss(th + e) - loss(th - e)) / (2 * h)
    f = lambda t: loss(t).mean(); H = np.zeros((k, k)); hh = 1e-4
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ej = np.zeros(k); ei[i] = hh; ej[j] = hh
            H[i, j] = H[j, i] = (f(th+ei+ej) - f(th+ei-ej) - f(th-ei+ej) + f(th-ei-ej)) / (4*hh*hh)
    Hi = np.linalg.inv(H)
    return Hi @ (G.T @ G / n) @ Hi / n

def fit_T(X, z, c, alpha, start):
    r = minimize(m.objective, start, args=(X, z, alpha, c), method="BFGS", options={"gtol": 1e-9, "maxiter": 3000})
    return r.x

def band_test(X, z, a, b, th, alpha):
    n = len(z)
    p = band_prob(a, b, th, X)
    N = np.sum((z > a) & (z <= b)); E = p.sum()
    V = sandwich_V(lambda t: m.loss(t, X, z, alpha, b), th, n)
    h = 1e-6; g = np.zeros(len(th))
    for j in range(len(th)):
        e = np.zeros(len(th)); e[j] = h
        g[j] = (band_prob(a, b, th + e, X).sum() - band_prob(a, b, th - e, X).sum()) / (2 * h)
    var = np.sum(p * (1 - p)) + g @ V @ g
    skew = np.sum(p * (1 - p) * (1 - 2 * p)) / var ** 1.5
    return (N - E) / np.sqrt(var), N, E, var, skew

def corrected_reject(N, E, var, skew, level):
    """Rechazo unilateral con correccion de continuidad y de asimetria (Cornish-Fisher de un termino)."""
    zc = norm.isf(level)
    return (N - 0.5 - E) / np.sqrt(var) > zc + skew / 6 * (zc ** 2 - 1)

def start_value(X, z):
    b, l = T.qtau(X, z)
    if l == T.FACE:
        b = b.copy(); b[0] += np.log(30.0); l = -30.0
    return np.append(b, l)

def select_c(X, z, grid, alpha, level=0.05, start=None):
    """Bandas (c_{j-1}, c_j], c_0 = 0; prueba de cada banda con el ajuste en c_j; Bonferroni sobre K bandas.
    c_hat = c_J con J la mayor banda significativa (c_hat = 0 si ninguna lo es)."""
    if start is None:
        start = start_value(X, z)
    K = len(grid)
    fits, Ts, rej = {}, [], []
    prev = 0.0
    for cj in grid:
        th = fit_T(X, z, cj, alpha, start); fits[cj] = th
        t, N, E, var, skew = band_test(X, z, prev, cj, th, alpha); Ts.append(t)
        rej.append(corrected_reject(N, E, var, skew, level / K))
        prev = cj
    sig = [j for j in range(K) if rej[j]]
    c_hat = grid[max(sig)] if sig else 0.0
    return c_hat, np.array(Ts), fits
