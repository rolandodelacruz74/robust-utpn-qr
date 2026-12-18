# Monte Carlo: estimadores truncados en c frente a MLE y MDPDE completos, regresion UTPN log-log.
# Diseno del Estudio C (x ~ N(0,1), b ~ Bernoulli(0.5)), beta0 = (-1, 0.4, -0.3), lambda0 = 0.75, n = 500.
# Estimadores: MLE, MDPDE (alpha = 0.25), MLE truncado (c), MDPDE truncado (c, alpha = 0.25).
# Truncado: solo z > c; z - c | z > c ~ TPN(sigma_x, lambda - c/sigma_x).
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

BETA0 = np.array([-1.0, 0.4, -0.3]); LAM0 = 0.75; TH0 = np.append(BETA0, LAM0)
N_OBS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
R = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
C = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
L2PI = np.log(2 * np.pi)

def design(n, rng):
    x = rng.standard_normal(n); b = (rng.random(n) < 0.5).astype(float)
    return np.column_stack([np.ones(n), x, b])

def sample_z(X, rng):
    s0 = np.exp(X @ BETA0); u = rng.random(X.shape[0])
    return s0 * (LAM0 + norm.ppf(norm.cdf(-LAM0) + u * norm.cdf(LAM0)))

def loss(th, X, z, alpha, c):
    """Perdida por observacion (vector). Observaciones con z <= c aportan 0 si c > 0."""
    l = X @ th[:-1]; lam = th[-1]; s = np.exp(l)
    lamc = lam - c / s
    zz = z - c
    logf = -l - 0.5 * L2PI - 0.5 * (zz / s - lamc) ** 2 - norm.logcdf(lamc)
    if alpha == 0:
        out = -logf
    else:
        logm = (-alpha * l - alpha / 2 * L2PI - 0.5 * np.log(1 + alpha)
                + norm.logcdf(lamc * np.sqrt(1 + alpha)) - (1 + alpha) * norm.logcdf(lamc))
        out = np.exp(logm) - (1 + 1 / alpha) * np.exp(alpha * logf)
    out = np.where(z > c, out, 0.0)
    return out

def objective(th, X, z, alpha, c):
    return loss(th, X, z, alpha, c).mean()

def num_grad_obs(th, X, z, alpha, c, h=1e-6):
    G = np.zeros((X.shape[0], len(th)))
    for j in range(len(th)):
        e = np.zeros(len(th)); e[j] = h
        G[:, j] = (loss(th + e, X, z, alpha, c) - loss(th - e, X, z, alpha, c)) / (2 * h)
    return G

def num_hess(th, X, z, alpha, c, h=1e-4):
    k = len(th); H = np.zeros((k, k)); f = lambda t: objective(t, X, z, alpha, c)
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ej = np.zeros(k); ei[i] = h; ej[j] = h
            H[i, j] = H[j, i] = (f(th+ei+ej) - f(th+ei-ej) - f(th-ei+ej) + f(th-ei-ej)) / (4*h*h)
    return H

def start_value(X, z):
    # inicio robusto simple: regresion por minimos cuadrados de log z en las observaciones con z por
    # sobre su cuantil 0.1, lambda = 0.5. No usa theta0.
    keep = z > np.quantile(z, 0.1)
    g = np.linalg.lstsq(X[keep], np.log(z[keep]), rcond=None)[0]
    g[0] -= 0.1
    return np.append(g, 0.5)

def fit(X, z, alpha, c):
    th0 = start_value(X, z)
    r = minimize(objective, th0, args=(X, z, alpha, c), method="BFGS", options={"gtol": 1e-9, "maxiter": 3000})
    return r.x

def q_med(th, x):  # mediana de y en x: y = exp(-sigma w), w cuantil 0.5 de TPN
    s = np.exp(x @ th[:-1]); lam = th[-1]
    w = lam + norm.ppf(norm.cdf(-lam) + 0.5 * norm.cdf(lam))
    return np.exp(-s * w)

ESTS = [("MLE", 0.0, 0.0), ("MDPDE .25", 0.25, 0.0), (f"MLE-T c={C}", 0.0, C), (f"MDPDE-T .25", 0.25, C)]
SCEN = [("sin contaminacion", []),
        ("5% en z=0.001 (y~0.999)", [(0.05, "pt", 0.001)]),
        ("5% U(0,0.02) (y en 0.98-1)", [(0.05, "unif", 0.02)]),
        ("5% en z=3 (y=0.05)", [(0.05, "pt", 3.0)]),
        ("5% y~1 + 5% z=3", [(0.05, "pt", 0.001), (0.05, "pt", 3.0)])]
x_ref = np.array([1.0, 0.0, 0.0])
if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    print(f"n = {N_OBS}, R = {R}, c = {C}; lambda0 = {LAM0}. Sesgo y RMSE respecto de theta0; mediana de y en x=0, b=0.")
    print("cara: numero de ajustes (de R) con lambda < -15 (cara exponencial). Sesgo, RMSE de theta y cobertura: solo ajustes fuera de la cara.")
    print("RMSE de la mediana: 'todos' incluye los ajustes en la cara (cada uno aporta un error de -0.683); 'int' solo ajustes fuera de la cara.")
    for lab, cont in SCEN:
        res = {e[0]: [] for e in ESTS}; covs = {e[0]: [] for e in ESTS}
        for r in range(R):
            X = design(N_OBS, rng); z = sample_z(X, rng)
            free = np.ones(N_OBS, bool)
            for eps, kind, val in cont:
                m = free & (rng.random(N_OBS) < eps / free.mean())
                z[m] = val if kind == "pt" else rng.random(m.sum()) * val
                free &= ~m
            for nm, al, c in ESTS:
                th = fit(X, z, al, c)
                res[nm].append(th)
                if th[-1] > -15:
                    try:
                        G = num_grad_obs(th, X, z, al, c); Hm = num_hess(th, X, z, al, c)
                        Hi = np.linalg.inv(Hm); V = Hi @ (G.T @ G / N_OBS) @ Hi / N_OBS
                        covs[nm].append(np.abs(th - TH0) <= 1.96 * np.sqrt(np.diag(V)))
                    except np.linalg.LinAlgError:
                        print("  aviso: Hessiano singular en", nm)
        print(f"\n== {lab}")
        print(f"{'estimador':>14} {'cara':>5} | " + " ".join(f"{'sesgo '+n:>12}" for n in ["int", "x", "b", "lam"])
              + " | " + " ".join(f"{'rmse '+n:>10}" for n in ["int", "x", "b", "lam"]) + f" | {'sesgo med':>9} {'rmse todos':>10} {'rmse int':>8} | cob(int,x,b,lam)")
        for nm, al, c in ESTS:
            T = np.array(res[nm]); face = T[:, -1] < -15
            Ti = T[~face] if (~face).any() else np.full((1, 4), np.nan)
            bias = Ti.mean(axis=0) - TH0; rm = np.sqrt(((Ti - TH0) ** 2).mean(axis=0))
            qm = np.array([q_med(t, x_ref) for t in T]); q0 = q_med(TH0, x_ref)
            cv = np.array(covs[nm]).mean(axis=0) if covs[nm] else np.full(4, np.nan)
            print(f"{nm:>14} {face.sum():5d} | " + " ".join(f"{v:12.4f}" for v in bias) + " | "
                  + " ".join(f"{v:10.4f}" for v in rm) + f" | {qm.mean()-q0:9.4f} {np.sqrt(((qm-q0)**2).mean()):10.4f} {np.sqrt(((qm[~face]-q0)**2).mean()) if (~face).any() else np.nan:8.4f} | "
                  + " ".join(f"{v:.3f}" for v in cv))
