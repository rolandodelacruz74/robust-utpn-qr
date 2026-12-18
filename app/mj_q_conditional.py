# Cuantiles de la Tabla tab:mjq para los estimadores truncados: ley ajustada de y dado z > c_hat (evaluacion del EJS, 2026-12-17).
import json, numpy as np
from scipy.stats import norm
mj = json.load(open("results/mockjurors.json"))
Xc = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], float)
def qcond(th, c, taus=(0.1, 0.5, 0.9)):
    b, lam = np.array(th[:-1]), th[-1]; out = []
    for x in Xc:
        s = np.exp(x @ b); a = c / s
        out.append([float(np.exp(-s * (lam + norm.ppf(norm.cdf(a - lam) + (1 - t) * norm.cdf(lam - a))))) for t in taus])
    return out
res = {k: qcond(mj["estimates"][k]["theta"], float(mj[ck])) for k, ck in
       [("MDPDE-T 0.25 c_hat", "c_hat_0.25"), ("MDPDE-T 0.5 c_hat", "c_hat_0.5")]}
json.dump(res, open("results/mj_q_conditional.json", "w"), indent=1)
for k, v in res.items(): print(k, np.round(v, 2).tolist())
# Exponential (face) fit of the MLE: quantiles of y given z > c_hat; for the exponential law, z - c | z > c has the same law,
# so the conditional tau-quantile of y is exp(-c) * tau^mu (results/mj_q_exp_conditional.json; row of the quantile table).
g = np.array(mj["mle"]["face_gamma"]); c = float(mj["c_hat_0.25"])
mu = np.exp(Xc @ g)
cond = [[float(np.exp(-c) * t ** m) for t in (0.1, 0.5, 0.9)] for m in mu]
json.dump({"MLE face given z>c": cond}, open("results/mj_q_exp_conditional.json", "w"), indent=1)
print("MLE (exponential fit) given z > c_hat", np.round(cond, 2).tolist())
