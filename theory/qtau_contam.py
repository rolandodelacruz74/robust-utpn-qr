# Funcional Qtau (inicio de 1TML/2TML-FS) bajo contaminacion puntual en la respuesta, caso homogeneo:
# cuantiles exactos de G = (1-eps) G_lam0 + eps delta_{y_c} en u_j = (j-1/2)/n, n = 4000; se reporta lambda_tilde.
import sys, numpy as np
import tml as T, tml1 as T1
n = 4000; u = (np.arange(1, n + 1) - 0.5) / n
def qG(lam0, eps, yc):
    Gc = T.G_cdf(yc, lam0); a = (1 - eps) * Gc
    q = np.empty(n)
    m1 = u < a; m3 = u > a + eps; m2 = ~(m1 | m3)
    q[m1] = T.v_quant(u[m1] / (1 - eps), lam0); q[m2] = yc; q[m3] = T.v_quant((u[m3] - eps) / (1 - eps), lam0)
    return q
lam0 = float(sys.argv[1])
ycs = np.concatenate([np.linspace(-15, -3, 7), np.linspace(-2.5, 2.5, 11)])
for eps in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
    res = []
    for yc in (ycs if eps > 0 else [0.0]):
        mu, lam = T1.qtau_almy(qG(lam0, eps, yc)); res.append((lam, yc, mu))
    res = np.array(res); i = np.argmin(res[:, 0]); j = np.argmax(res[:, 0])
    print(f"lam0={lam0} eps={eps}: min lam~ = {res[i,0]:.3f} (y_c={res[i,1]:.2f}), max lam~ = {res[j,0]:.3f} (y_c={res[j,1]:.2f})", flush=True)
