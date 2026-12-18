# Frecuencia de ajustes en la cara del MDPDE-T (alpha = 0.25, c = 0.02) segun n, con contaminacion en z = 3.
import numpy as np, mc_trunc as m
rng = np.random.default_rng(612)
R = 1000
print("MDPDE-T, alpha = 0.25, c = 0.02, contaminacion en z = 3; numero de ajustes con lambda < -15 en R = 1000")
for eps in [0.05, 0.07]:
    row = []
    for n in [250, 500, 1000, 2000]:
        k = 0
        for r in range(R):
            X = m.design(n, rng); z = m.sample_z(X, rng)
            msk = rng.random(n) < eps; z[msk] = 3.0
            th = m.fit(X, z, 0.25, 0.02)
            k += th[-1] < -15
        row.append(f"n={n}: {k}")
    print(f"eps = {eps}: " + "; ".join(row), flush=True)
