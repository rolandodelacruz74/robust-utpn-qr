# Verificacion Monte Carlo de la normalidad asintotica del MDPDE en regresion UTPN log-log.
# Diseno del Estudio C: x ~ N(0,1), b ~ Bernoulli(0.5), beta0 = (-1, 0.4, -0.3), lambda0 = 0.75.
# Escenarios: sin contaminacion; 5% en un punto cerca de y = 1 (z = 0.001); 5% en z = 3 (y = 0.05).
# Para cada escenario: theta_G por minimizacion del objetivo poblacional (forma cerrada,
# X promediado en 40000 puntos), sesgo, DE empirica frente a EE sandwich medio, cobertura Wald 95%.
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else 0.25
N_OBS = int(sys.argv[2]) if len(sys.argv) > 2 else 500
R = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
BETA0 = np.array([-1.0, 0.4, -0.3]); LAM0 = 0.75; PB = 0.5
TH0 = np.append(BETA0, LAM0)
a = ALPHA

def design(n, rng):
    x = rng.standard_normal(n); b = (rng.random(n) < PB).astype(float)
    return np.column_stack([np.ones(n), x, b])

def log_m(lam):
    return (-a / 2 * np.log(2 * np.pi) - 0.5 * np.log(1 + a)
            + norm.logcdf(lam * np.sqrt(1 + a)) - (1 + a) * norm.logcdf(lam))

def dlog_m(lam):
    s = np.sqrt(1 + a)
    return s * np.exp(norm.logpdf(lam * s) - norm.logcdf(lam * s)) - (1 + a) * np.exp(norm.logpdf(lam) - norm.logcdf(lam))

def pieces(th, X, z):
    l = X @ th[:-1]; lam = th[-1]
    M = np.exp(-a * l + log_m(lam))
    t = z * np.exp(-l)
    logfa = a * (-l - 0.5 * np.log(2 * np.pi) - 0.5 * (t - lam) ** 2 - norm.logcdf(lam))
    fa = np.exp(logfa)
    ul = -1 + t * (t - lam)
    ulam = (t - lam) - np.exp(norm.logpdf(lam) - norm.logcdf(lam))
    return M, fa, ul, ulam, lam

def g_obs(th, X, z):
    M, fa, *_ = pieces(th, X, z)
    return M - (1 + 1 / a) * fa

def psi_obs(th, X, z):
    M, fa, ul, ulam, lam = pieces(th, X, z)
    gl = -a * M - (1 + a) * ul * fa
    glam = M * dlog_m(lam) - (1 + a) * ulam * fa
    return np.column_stack([X * gl[:, None], glam])

def Hn(th, X, z):
    return g_obs(th, X, z).mean()

def grad(th, X, z):
    return psi_obs(th, X, z).mean(axis=0)

def hess(th, X, z, h=1e-5):
    k = len(th); Hm = np.zeros((k, k))
    for j in range(k):
        e = np.zeros(k); e[j] = h
        Hm[:, j] = (grad(th + e, X, z) - grad(th - e, X, z)) / (2 * h)
    return (Hm + Hm.T) / 2

def fit(X, z, start):
    r = minimize(Hn, start, args=(X, z), jac=grad, method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
    return r.x, r

# ---- objetivo poblacional en forma cerrada ----
def int_fa_f0(th, X):
    """int f_eta^alpha f_0 dz para cada fila de X."""
    l = X @ th[:-1]; lam = th[-1]; l0 = X @ BETA0
    s, s0 = np.exp(l), np.exp(l0)
    A = a / (2 * s ** 2) + 1 / (2 * s0 ** 2)
    B = a * lam / s + LAM0 / s0
    C = (a * lam ** 2 + LAM0 ** 2) / 2
    logc = (-a * l - a / 2 * np.log(2 * np.pi) - a * norm.logcdf(lam)
            - l0 - 0.5 * np.log(2 * np.pi) - norm.logcdf(LAM0))
    logI = 0.5 * np.log(np.pi / A) + B ** 2 / (4 * A) - C + norm.logcdf(B / np.sqrt(2 * A))
    return np.exp(logc + logI)

def H_pop(th, X, eps, zc):
    M, *_ = pieces(th, X, np.ones(X.shape[0]))
    HF = M - (1 + 1 / a) * int_fa_f0(th, X)
    if eps == 0:
        return HF.mean()
    _, fa_c, *_ = pieces(th, X, np.full(X.shape[0], zc))
    HK = M - (1 + 1 / a) * fa_c
    return ((1 - eps) * HF + eps * HK).mean()

def sample_z(X, rng):
    s0 = np.exp(X @ BETA0)
    u = rng.random(X.shape[0])
    w = LAM0 + norm.ppf(norm.cdf(-LAM0) + u * norm.cdf(LAM0))
    return s0 * w

if __name__ == "__main__":
    rng = np.random.default_rng(1206)
    Xpop = design(40000, rng)
    names = ["int", "x", "b", "lambda"]
    scen = [("sin contaminacion", 0.0, None), ("5% en z = 0.001 (y ~ 1)", 0.05, 0.001), ("5% en z = 3 (y = 0.05)", 0.05, 3.0)]
    print(f"alpha = {a}, n = {N_OBS}, R = {R}; diseno del Estudio C, p_b = {PB}, lambda0 = {LAM0}")
    for lab, eps, zc in scen:
        rg = minimize(H_pop, TH0, args=(Xpop, eps, zc), method="Nelder-Mead",
                      options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 20000})
        thG = rg.x
        est, se, cov, fails = [], [], [], 0
        for r in range(R):
            X = design(N_OBS, rng); z = sample_z(X, rng)
            if eps > 0:
                m = rng.random(N_OBS) < eps; z[m] = zc
            th, res = fit(X, z, TH0)
            if not res.success and np.max(np.abs(grad(th, X, z))) > 1e-6:
                fails += 1; continue
            J = hess(th, X, z); P = psi_obs(th, X, z); K = P.T @ P / N_OBS
            Ji = np.linalg.inv(J); V = Ji @ K @ Ji / N_OBS
            s = np.sqrt(np.diag(V))
            est.append(th); se.append(s); cov.append(np.abs(th - thG) <= 1.96 * s)
        est, se, cov = map(np.array, (est, se, cov))
        print(f"\n{lab}: theta_G = {np.round(thG, 4)}  (fallas de convergencia: {fails})")
        print(f"{'coef':>7} {'theta_G-theta0':>14} {'media-theta_G':>13} {'DE emp':>8} {'EE sandw':>9} {'cob95':>6}")
        for j, nm in enumerate(names):
            print(f"{nm:>7} {thG[j]-TH0[j]:14.4f} {est[:, j].mean()-thG[j]:13.4f} {est[:, j].std(ddof=1):8.4f} "
                  f"{se[:, j].mean():9.4f} {cov[:, j].mean():6.3f}")
