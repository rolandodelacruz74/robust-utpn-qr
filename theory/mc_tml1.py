# Monte Carlo del 1TML/2TML de ALMY (2017) adaptado a UTPN (tml1.py), con las mismas muestras que mc_tml.py
# (semilla 4242 + escenario) para comparar con cTML y MLE. Uso: python3 mc_tml1.py R escenarios
import sys
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
import mc_trunc as m
import tml as T
import tml1 as A
from mc_tml import sandwich

R = int(ARGS[0]); WHICH = ARGS[1]; N = 500
ESTS = ["MLE", "cTML", "1TML", "1TML-FS", "2TML-FS"]

def fits(X, z):
    out = {}
    th = m.fit(X, z, 0.0, 0.0); out["MLE"] = (th, sandwich(lambda t: m.loss(t, X, z, 0.0, 0.0), th, N))
    b, l = T.qtau(X, z)
    th, L, U, k, kp = T.tml(X, z, b, l)
    out["cTML"] = (th, sandwich(lambda t: T.tml_loss(t, X, z, L, U, kp), th, N))
    st = A.start(X, np.log(z))
    bh, lh, o = A.tml1(X, z, steps=1, start_val=st)
    out["1TML"] = (np.append(bh, lh), A.sandwich_1tml(X, z, bh, lh, o["wts"], o["h"]))
    for s, nm in [(1, "1TML-FS"), (2, "2TML-FS")]:
        bh, lh, o = A.tml1_fs(X, z, steps=s, start_val=st)
        out[nm] = (np.append(bh, lh), A.sandwich_fs(X, z, bh, lh, o["wts"], o["h"], o["phistar"]))
    return out

if __name__ == "__main__":
    print(f"n = {N}, R = {R}; pesos bicuadrados suaves (c = 2), inicio LAD-Qtau de ALMY. 1TML: Jacobiano observado (ALMY); 1TML-FS/2TML-FS: Jacobiano esperado. Sandwich con el Jacobiano respectivo.")
    for si in [int(ch) for ch in WHICH]:
        lab, cont = m.SCEN[si]
        rng = np.random.default_rng(4242 + si)
        est = {e: [] for e in ESTS}; cov = {e: [] for e in ESTS}; fails = {e: 0 for e in ESTS}
        for r in range(R):
            X = m.design(N, rng); z = m.sample_z(X, rng)
            free = np.ones(N, bool)
            for eps, kind, val in cont:
                msk = free & (rng.random(N) < eps / free.mean())
                z[msk] = val if kind == "pt" else rng.random(msk.sum()) * val
                free &= ~msk
            try:
                out = fits(X, z)
            except np.linalg.LinAlgError:
                fails["1TML"] += 1          # J singular u otro sistema lineal singular
                continue
            for e in ESTS:
                th, se = out[e]; est[e].append(th)
                if np.all(np.isfinite(se)) and th[-1] > -15:
                    cov[e].append(np.abs(th - m.TH0) <= 1.96 * se)
        print(f"\n== {lab}   [replicas con sistema lineal singular: {fails['1TML']}]")
        for e in ESTS:
            Tm = np.array(est[e]); face = Tm[:, -1] < -15; Ti = Tm[~face] if (~face).any() else np.full((1, 4), np.nan)
            bias = Ti.mean(axis=0) - m.TH0; rm = np.sqrt(((Ti - m.TH0) ** 2).mean(axis=0))
            cv = np.array(cov[e]).mean(axis=0) if cov[e] else np.full(4, np.nan)
            print(f"{e:>5} cara {face.sum():3d} | sesgo " + " ".join(f"{v:8.4f}" for v in bias) + " | rmse " + " ".join(f"{v:7.4f}" for v in rm)
                  + " | cob " + " ".join(f"{v:.3f}" for v in cv) + f" (n={len(cov[e])})", flush=True)
