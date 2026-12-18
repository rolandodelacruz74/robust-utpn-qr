# Segunda aplicacion: water (unitquantreg), n = 3457; especificacion del paper 1 (mhdi, region, log pop estandarizadas).
# Salida: results/water.json (MLE en la cara frente a regresion exponencial, MDPDE, pruebas de banda, MDPDE-T, 2TML-FS).
import sys, json, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, "../sims")
import core as C, tml1 as A
from explore import design, band_table
X, z, lab = design("water"); rob = A.start(X, np.log(z)); st = C.starts(X, z, rob); out = {}
ll = lambda th: float(-C.loss_grad(th, X, z, 0.0, 0.0)[0].sum())
def nll_exp(g): mu = np.exp(X @ g); return np.sum(np.log(mu) + z / mu)
ge = minimize(nll_exp, np.zeros(X.shape[1]), method="BFGS").x
th = C.fit(X, z, 0, 0, st); out["mle"] = dict(theta=th.tolist(), ll=ll(th), ll_face=float(-nll_exp(ge)), gamma=ge.tolist())
E = {}
for nm, al in [("MDPDE 0.25", .25), ("MDPDE 0.5", .5)]:
    t = C.fit(X, z, al, 0, st); E[nm] = (t, C.sandwich_se(X, z, al, 0, t)[0])
for al in (.25, .5):
    ch, t, s = C.select_c(X, z, al, st); E[f"MDPDE-T {al} c_hat"] = (t, s); out[f"c_hat_{al}"] = ch
    out[f"bands_{al}"] = [list(map(float, r[:5])) + [bool(r[5])] for r in band_table(X, z, al, st)]
b, l, o = A.tml1_fs(X, z, steps=2, start_val=rob)
E["2TML-FS"] = (np.append(b, l), A.sandwich_fs(X, z, b, l, o["wts"], o["h"], o["phistar"])); out["tml_rejected"] = int(np.sum(o["wts"] < 1e-12))
out["estimates"] = {k: {"theta": v[0].tolist(), "se": v[1].tolist()} for k, v in E.items()}
out["n"] = len(z); out["R"] = float(np.mean(z**2) / np.mean(z)**2)
out["n_y_below_0.01"] = int(np.sum(z > -np.log(0.01))); out["n_y_above_0.99"] = int(np.sum(z < -np.log(0.99)))
json.dump(out, open("results/water.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ["n", "R", "n_y_below_0.01", "n_y_above_0.99", "c_hat_0.25", "c_hat_0.5", "tml_rejected"]}))
