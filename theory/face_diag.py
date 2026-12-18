# Diagnostico de los ajustes con alpha = 0.1 y 5% en z = 3 (escenario en la cara): distribucion de lambda-hat.
import numpy as np, sys
sys.argv = [sys.argv[0], "0.1"]
import mc_sandwich as m
m.a = 0.1
rng = np.random.default_rng(99)
lam, ok = [], []
for r in range(300):
    X = m.design(500, rng); z = m.sample_z(X, rng)
    msk = rng.random(500) < 0.05; z[msk] = 3.0
    th, res = m.fit(X, z, m.TH0)
    lam.append(th[-1]); ok.append(res.success or np.max(np.abs(m.grad(th, X, z))) <= 1e-6)
lam = np.array(lam); ok = np.array(ok)
print(f"R = 300; convergidos segun criterio de gradiente: {ok.mean():.3f}")
for lo, hi in [(-np.inf, -50), (-50, -5), (-5, 0), (0, np.inf)]:
    s = (lam > lo) & (lam <= hi)
    print(f"lambda-hat en ({lo}, {hi}]: {s.mean():.3f} (convergidos: {(s & ok).mean():.3f})")
