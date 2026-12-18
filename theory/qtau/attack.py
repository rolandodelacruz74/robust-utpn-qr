# Ataque explicito: Q_G = Q_F o h, con h la proyeccion voraz (monotona, pendiente <= 1/(1-eps), dentro de la banda)
# de la curva objetivo F(c(u)), c = mu' + Q_{lam'}; luego se calcula el funcional Qtau sobre los cuantiles de G.
import sys, numpy as np
sys.path.insert(0, '..')
import tml as T, tml1 as T1
n = 4000; u = (np.arange(1, n + 1) - 0.5) / n
def attack(lam0, eps, lp, mu, n=n):
    tgt = np.array([T.G_cdf(x, lam0) for x in mu + T.v_quant(u, lp)])
    lo = np.maximum((u - eps) / (1 - eps), 0); hi = np.minimum(u / (1 - eps), 1)
    h = np.empty(n); prev = 0.0; du = 1.0 / n
    for i in range(n):
        x = min(max(tgt[i], lo[i], prev), hi[i], prev + du / (1 - eps) if i else hi[i])
        x = max(x, lo[i]); h[i] = x; prev = x
    h = np.clip(h, 1e-300, 1 - 1e-16)
    return T.v_quant(h, lam0)
if __name__ == "__main__":
    lam0 = float(sys.argv[1])
    for eps in [0.01, 0.02, 0.03, 0.05, 0.08]:
        res = []
        for lp in [-2.3, -5, -25]:
            for mu in np.linspace(0.2, 3.6, 18):
                q = attack(lam0, eps, lp, mu); m, l = T1.qtau_almy(q); res.append((l, lp, mu))
        res.sort()
        print(f"lam0={lam0} eps={eps}: min lam~={res[0][0]:.3f} (objetivo lam'={res[0][1]}, mu'={res[0][2]:.2f})", flush=True)
