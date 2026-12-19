# Constants of Theorem 3: I_alpha, kappa_alpha = -inf q_alpha, C_alpha = I_alpha/kappa_alpha, the location t_+ of the
# interior minimum of q_alpha, and the maximizer of C_alpha in alpha (Remark 4). Floating point.
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

def consts(a):
    w = lambda z: np.exp(-(1 + a) * z)
    s1 = lambda z: 1 - z; s2 = lambda z: 2 - z * z
    b = quad(lambda z: s1(z) * s2(z) * w(z), 0, np.inf)[0] / quad(lambda z: s1(z) ** 2 * w(z), 0, np.inf)[0]
    p = lambda z: s2(z) - b * s1(z)
    I = quad(lambda z: p(z) ** 2 * w(z), 0, np.inf)[0]; m = quad(lambda z: p(z) * w(z), 0, np.inf)[0]
    q = lambda t: np.exp(-a * t) * p(t) - m
    ts = np.linspace(1e-9, 200, 200001); qv = q(ts); k = -qv.min()
    return I, k, I / k, ts[qv.argmin()], q(1e-12)

if __name__ == "__main__":
    for a in [0.1, 0.25, 0.5, 0.55, 0.5605, 0.57, 0.6, 1.0]:
        I, k, C, tm, q0 = consts(a)
        print(f"alpha={a:<7} I={I:.4f} kappa={k:.4f} C={C:.4f} argmin_t={tm:.3f} q(0+)={q0:.4f}")
    r = minimize_scalar(lambda a: -consts(a)[2], bounds=(0.4, 0.8), method="bounded", options={"xatol": 1e-4})
    print("argmax_alpha C_alpha =", round(r.x, 4), " C =", round(-r.fun, 4))
