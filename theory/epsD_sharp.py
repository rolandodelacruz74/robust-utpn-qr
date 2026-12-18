# epsilon_D con kappa_U exacto (uniforme en K): tabla de kappa_U*/kappa_L en una grilla de eps y umbrales para el
# diseno del Estudio C (r_D poblacional entre grupos de b).
import sys
import numpy as np
import kappaU_sharp as k
alphas = [float(s) for s in sys.argv[1].split(",")]
for a in alphas:
    k.setA(a); top = a / (1 + a) ** 2
    grid = np.linspace(0.05, 0.95, 10) * top
    rows = []
    for e in grid:
        kL, kU = k.kappas(e); kUs = k.kappaU_sharp(e)
        rows.append((e, kUs / kL, kU / kL))
        print(f"alpha={a}: eps={e:.4f} exacto={kUs/kL:.5f} Holder={kU/kL:.5f}", flush=True)
    rows = np.array(rows)
    for pb in [0.5, 0.2, 0.05]:
        g = np.exp(0.3 * a)  # sigma0^{-alpha} lleva factor e^{0.3 a b}
        rD = min((1 - pb) / (pb * g), pb * g / (1 - pb))
        for col, nm in [(1, "exacto"), (2, "Holder")]:
            v = rows[:, col]
            if v[-1] < rD:
                thr = f"> {rows[-1,0]:.4f} (no se cruza en la grilla)"
            else:
                j = np.argmax(v >= rD)
                e0, e1, v0, v1 = rows[j-1, 0], rows[j, 0], v[j-1], v[j]
                thr = f"{e0 + (rD - v0) * (e1 - e0) / (v1 - v0):.4f}"
            print(f"alpha={a}: p_b={pb}: r_D={rD:.4f}  eps_D({nm}) = {thr}", flush=True)
