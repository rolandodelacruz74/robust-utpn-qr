# Aplicacion principal del paper 2: MockJurors (betareg; Smithson y Verkuilen 2006), n = 104, diseno 2x2.
# Modelo: z = -log(confidence), log sigma = b0 + b1*three + b2*conflict + b3*three*conflict (codificacion 0/1).
# Salidas: results/mj_*.json y tablas LaTeX en tables/.
import sys, json, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, "../sims")
import core as C, tml1 as A
from explore import design, band_table

os.makedirs("results", exist_ok=True); os.makedirs("tables", exist_ok=True)
X, z, lab = design("mockjurors"); n = len(z); y = np.exp(-z)
d = pd.read_csv("mockjurors.csv")
cell = d.verdict.str[:3] + "/" + d.conflict
out = {"n": n, "cells": cell.value_counts().to_dict(), "R": float(np.mean(z**2) / np.mean(z)**2),
       "n_ceiling": int(np.sum(np.isclose(y, 0.995))), "n_floor": int(np.sum(np.isclose(y, 0.005))),
       "zmax": float(z.max())}

# MLE: interior (busqueda local) frente a la cara (regresion exponencial)
def nll_exp(g):
    mu = np.exp(X @ g); return np.sum(np.log(mu) + z / mu)
ge = minimize(nll_exp, np.zeros(X.shape[1]), method="BFGS").x
ll_face = -nll_exp(ge)
rob = A.start(X, np.log(z)); st = C.starts(X, z, rob)
th_mle = C.fit(X, z, 0.0, 0.0, st)
ll_int = -C.loss_grad(th_mle, X, z, 0.0, 0.0)[0].sum()
out["mle"] = {"theta": th_mle.tolist(), "loglik": float(ll_int), "face_gamma": ge.tolist(), "loglik_face": float(ll_face)}
# perfil de la verosimilitud en lambda (maximo sobre beta), para mostrar que crece hacia la cara
prof = {}
for lam in [-20, -10, -5, -3, -1, 0, 1, 2]:
    f = lambda b: C.loss_grad(np.append(b, lam), X, z, 0.0, 0.0)[0].sum()
    best = min((minimize(f, s, method="BFGS") for s in [th_mle[:-1], np.append(ge[0] + np.log(abs(lam) + 1), ge[1:])]), key=lambda r: r.fun)
    prof[lam] = float(-best.fun)
out["mle_profile"] = prof

def fitse(al, c):
    th = C.fit(X, z, al, c, st)
    se = C.sandwich_se(X, z, al, c, th)[0] if th[-1] > C.FACE_LAM else np.full(len(th), np.nan)
    return th, se

ests = {}
for nm, al, c in [("MDPDE 0.25", 0.25, 0.0), ("MDPDE 0.5", 0.5, 0.0)]:
    th, se = fitse(al, c); ests[nm] = (th, se)
bands = {}
for al in (0.25, 0.5):
    bands[al] = band_table(X, z, al, st)
    ch, th, se = C.select_c(X, z, al, st); ests[f"MDPDE-T {al} c_hat"] = (th, se); out[f"c_hat_{al}"] = ch
b, l, o = A.tml1_fs(X, z, steps=2, start_val=rob)
ests["2TML-FS"] = (np.append(b, l), A.sandwich_fs(X, z, b, l, o["wts"], o["h"], o["phistar"]))
out["tml_rejected"] = int(np.sum(o["wts"] < 1e-12)); out["tml_rejected_z"] = sorted(np.round(z[o["wts"] < 1e-12], 4).tolist())
out["estimates"] = {k: {"theta": v[0].tolist(), "se": v[1].tolist()} for k, v in ests.items()}
out["bands"] = {str(a): [list(map(float, r[:5])) + [bool(r[5])] for r in rows] for a, rows in bands.items()}

# sensibilidad: alpha en una grilla, con c = c_hat de cada alpha y con c fijo = 0.01
sens = []
for al in [0.1, 0.25, 0.5, 0.75, 1.0]:
    ch, th, se = C.select_c(X, z, al, st)
    sens.append({"alpha": al, "c_hat": ch, "theta": th.tolist(), "se": se.tolist()})
out["sensitivity"] = sens

# bootstrap no parametrico de todo el procedimiento (seleccion de c incluida), por celdas del diseno
B = int(sys.argv[1]) if len(sys.argv) > 1 else 999
rng = np.random.default_rng(104)
cells = [np.where(cell == u)[0] for u in sorted(cell.unique())]
boot = {0.25: [], 0.5: []}; chb = {0.25: [], 0.5: []}
for bb in range(B):
    idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in cells])
    Xb, zb = X[idx], z[idx]
    try:
        stb = C.starts(Xb, zb, A.start(Xb, np.log(zb)))
        for al in (0.25, 0.5):
            ch, th, _ = C.select_c(Xb, zb, al, stb); boot[al].append(th); chb[al].append(ch)
    except Exception:
        pass
np.savez("results/mj_boot.npz", b025=np.array(boot[0.25]), b05=np.array(boot[0.5]), c025=np.array(chb[0.25]), c05=np.array(chb[0.5]))
out["bootstrap"] = {str(al): {"B": len(boot[al]), "sd": np.std(np.array(boot[al]), axis=0, ddof=1).tolist(),
                              "iqr_sd": (np.subtract(*np.percentile(np.array(boot[al]), [75, 25], axis=0)) / 1.349).tolist(),
                              "pct_2.5": np.percentile(np.array(boot[al]), 2.5, axis=0).tolist(),
                              "pct_97.5": np.percentile(np.array(boot[al]), 97.5, axis=0).tolist(),
                              "face": int(np.sum(np.array(boot[al])[:, -1] < C.FACE_LAM)),
                              "c_hat_freq": {str(k): int(v) for k, v in zip(*np.unique(chb[al], return_counts=True))}}
                    for al in (0.25, 0.5)}

# cuantiles condicionales por celda (tau = 0.1, 0.5, 0.9) y cuantiles empiricos
Xc = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], float)
names = ["two/no", "two/yes", "thr/no", "thr/yes"]
qt = {}
for k in ["MDPDE-T 0.25 c_hat", "MDPDE-T 0.5 c_hat", "MDPDE 0.25", "2TML-FS"]:
    qt[k] = C.q_y(np.array(ests[k][0]), Xc).T.tolist()
mu = np.exp(Xc @ ge)
qt["MLE (face)"] = [[float(np.exp(-(-m * np.log(t)))) for t in C.TAUS] for m in mu]   # y_tau = exp(-Q_z(1-tau)), Q_z(p) = -mu log(1-p)
emp = []
for nm, xc in zip(names, Xc):
    m = np.all(X == xc, axis=1); emp.append(np.quantile(y[m], C.TAUS).tolist())
qt["empirical"] = emp
qt["empirical_without_ceiling"] = [np.quantile(y[np.all(X == xc, axis=1) & ~np.isclose(y, 0.995)], C.TAUS).tolist() for xc in Xc]
out["quantiles"] = qt; out["cell_names"] = names
json.dump(out, open("results/mockjurors.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ["n", "cells", "R", "n_ceiling", "n_floor", "c_hat_0.25", "c_hat_0.5", "tml_rejected", "tml_rejected_z"]}, indent=0))
print("MLE interior:", np.round(th_mle, 3), "loglik", round(ll_int, 3), "| face loglik", round(ll_face, 3), "gamma", np.round(ge, 3))
print("perfil:", {k: round(v, 3) for k, v in prof.items()})
for k, (th, se) in ests.items():
    print(f"{k:20s}", " ".join(f"{v:7.3f}({s:.3f})" for v, s in zip(th, se)))
for s in sens:
    print("alpha", s["alpha"], "c_hat", s["c_hat"], np.round(s["theta"], 3))
for al in ("0.25", "0.5"):
    bo = out["bootstrap"][al]; print("bootstrap", al, bo["B"], "sd", np.round(bo["sd"], 3), "iqr_sd", np.round(bo["iqr_sd"], 3), "face", bo["face"], bo["c_hat_freq"])
    print("   pct 2.5", np.round(bo["pct_2.5"], 3), " pct 97.5", np.round(bo["pct_97.5"], 3))
for k, v in qt.items():
    print(f"{k:28s}", np.round(np.array(v), 3).tolist())
