# Diagnostico fino del umbral de masa puntual: para (alpha, eps) recorre t y reporta
#   h(v) = min_r H(r, v) - min_r H(e_r)   (v = 1/(2 sigma^2), lambda = -r sigma: interior cerca de la cara)
#   g    = min interior (lambda > -20) - min cara.
# La cara gana en t si h(v) > 0 para todo v de la grilla y g > 0.
import sys
import numpy as np
from scipy.optimize import minimize_scalar
import pm_threshold as P
import interior_check as m

VS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]  # v <= 1e-8 queda bajo el piso de error numerico (~5e-8)

def hv(eps, t, v):
    s = (2 * v) ** -0.5
    f = lambda lr: float(P.Hint(np.log(s), -np.exp(lr) * s, eps, t))
    g = np.linspace(-5, 3, 801); vals = [f(q) for q in g]; i = int(np.argmin(vals))
    r = minimize_scalar(f, bounds=(g[max(i-1,0)], g[min(i+1,800)]), method="bounded", options={"xatol": 1e-12})
    return min(vals[i], r.fun)

def face_wins(eps, t):
    F = P.face_min(eps, t)
    h = [hv(eps, t, v) - F for v in VS]
    g = P.interior_min(eps, t) - F
    return (min(h) > 0 and g > 0), h, g

if __name__ == "__main__":
    a = float(sys.argv[1]); m.A = a
    for eps in [float(s) for s in sys.argv[2].split(",")]:
        ts = np.arange(float(sys.argv[3]), float(sys.argv[4]) + 1e-9, 0.1)
        wins = []
        for t in ts:
            w, h, g = face_wins(eps, t)
            wins.append(w)
            if w:
                print(f"alpha={a} eps={eps:.4f} t={t:.2f}: CARA GANA  min_v h={min(h):.2e}  g={g:.2e}", flush=True)
        if not any(wins):
            print(f"alpha={a} eps={eps:.4f}: interior gana en todo t de [{ts[0]}, {ts[-1]}]", flush=True)
