# Monte Carlo del estimador practico (Qtau -> 1TML) frente a MLE, MDPDE y MDPDE-T.
# Diseno del Estudio C, lambda0 = 0.75, n = 500. Mismos escenarios que mc_trunc.py.
# Inicios: MLE con el inicio basado en datos de mc_trunc.py; MDPDE y MDPDE-T desde Qtau (inicio robusto).
import sys
import numpy as np
from scipy.optimize import minimize
import mc_trunc as m
import tml as T

N_OBS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
R = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
WHICH = sys.argv[3] if len(sys.argv) > 3 else "01234"
C = 0.01
FACE_CUT = -15.0

def sandwich(loss, th, n):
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
    return np.sqrt(np.diag(Hi @ (G.T @ G / n) @ Hi / n))

def fit_from(X, z, alpha, c, th0):
    r = minimize(m.objective, th0, args=(X, z, alpha, c), method="BFGS", options={"gtol": 1e-9, "maxiter": 3000})
    return r.x

ESTS = ["MLE", "MDPDE", "MDPDE-T", "Qtau", "TML", "TML-T"]

def run_rep(X, z):
    out = {}
    out["MLE"] = (m.fit(X, z, 0.0, 0.0), lambda t: m.loss(t, X, z, 0.0, 0.0))
    b, l = T.qtau(X, z)
    lq = -30.0 if l == T.FACE else l
    bq = b.copy()
    if l == T.FACE:
        bq[0] += np.log(30.0)
    thq = np.append(bq, lq)
    out["Qtau"] = (np.append(b, l if l != T.FACE else -np.inf), None)
    out["MDPDE"] = (fit_from(X, z, 0.25, 0.0, thq), lambda t: m.loss(t, X, z, 0.25, 0.0))
    out["MDPDE-T"] = (fit_from(X, z, 0.25, C, thq), lambda t: m.loss(t, X, z, 0.25, C))
    th, L, U, k, kp = T.tml(X, z, b, l)
    out["TML"] = (th, lambda t, L=L, U=U, kp=kp: T.tml_loss(t, X, z, L, U, kp))
    out["_k"] = k
    th, L, U, k, kp = T.tml(X, z, b, l, c=C)
    out["TML-T"] = (th, lambda t, L=L, U=U, kp=kp: T.tml_loss(t, X, z, L, U, kp))
    return out

if __name__ == "__main__":
    xref = m.x_ref; q0 = m.q_med(m.TH0, xref)
    print(f"n = {N_OBS}, R = {R}, c = {C}, alpha = 0.25; lambda0 = {m.LAM0}. Cara: lambda < {FACE_CUT} (Qtau: lambda = -inf).")
    print("Sesgo, RMSE de theta y cobertura (Wald 95% sandwich para theta0; TML con cotas fijas): solo ajustes fuera de la cara.")
    for si in [int(ch) for ch in WHICH]:
        lab, cont = m.SCEN[si]
        rng = np.random.default_rng(4242 + si)          # semilla propia por escenario
        res = {e: [] for e in ESTS}; cov = {e: [] for e in ESTS}; ks = []; ncov = {e: 0 for e in ESTS}
        for r in range(R):
            X = m.design(N_OBS, rng); z = m.sample_z(X, rng)
            free = np.ones(N_OBS, bool)
            for eps, kind, val in cont:
                msk = free & (rng.random(N_OBS) < eps / free.mean())
                z[msk] = val if kind == "pt" else rng.random(msk.sum()) * val
                free &= ~msk
            out = run_rep(X, z); ks.append(out["_k"])
            for e in ESTS:
                th, loss = out[e]; res[e].append(th)
                if loss is not None and th[-1] > FACE_CUT:
                    try:
                        se = sandwich(loss, th, N_OBS)
                        if np.all(np.isfinite(se)):
                            cov[e].append(np.abs(th - m.TH0) <= 1.96 * se)
                        else:
                            ncov[e] += 1
                    except np.linalg.LinAlgError:
                        ncov[e] += 1
        ks = np.array(ks)
        print(f"\n== {lab}   [TML: corte activo en {np.mean(ks > 0):.3f} de las replicas; rechazos k: media {ks.mean():.2f}, max {ks.max()}]")
        print(f"{'estimador':>9} {'cara':>5} | " + " ".join(f"{'sesgo '+n:>11}" for n in ["int", "x", "b", "lam"]) + " | "
              + " ".join(f"{'rmse '+n:>9}" for n in ["int", "x", "b", "lam"]) + f" | {'rmse med todos':>14} {'interior':>8} | cob(int,x,b,lam)")
        for e in ESTS:
            Tm = np.array(res[e]); face = Tm[:, -1] < FACE_CUT
            Ti = Tm[~face] if (~face).any() else np.full((1, 4), np.nan)
            bias = Ti.mean(axis=0) - m.TH0; rm = np.sqrt(((Ti - m.TH0) ** 2).mean(axis=0))
            qm = np.array([m.q_med(np.where(np.isinf(t), -1e3, t), xref) if t[-1] > FACE_CUT else 0.0 for t in Tm])
            cv = np.array(cov[e]).mean(axis=0) if cov[e] else np.full(4, np.nan)
            print(f"{e:>9} {face.sum():5d} | " + " ".join(f"{v:11.4f}" for v in bias) + " | " + " ".join(f"{v:9.4f}" for v in rm)
                  + f" | {np.sqrt(((qm-q0)**2).mean()):14.4f} {np.sqrt(((qm[~face]-q0)**2).mean()) if (~face).any() else np.nan:8.4f} | "
                  + " ".join(f"{v:.3f}" for v in cv) + f"  (n_cob = {len(cov[e])}, sin EE = {ncov[e]})", flush=True)
