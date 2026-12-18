# Determinante del Jacobiano esperado J_E de 1TML-FS: con x_1 = 1, E(X) = Sigma e_1 y E(X)' Sigma^-1 E(X) = 1, asi que
#   det J_E = (-A)^p det(Sigma) (B^2/A - C),  A = E[w0 s(2s-lam)], B = E[w0 s], C = E[w0] (1 + h'(lam)),
# y J_E es no singular sii A != 0 y A C != B^2, sin depender del diseno; definida negativa sii A > 0 y A C > B^2.
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import tml as T
import tml1 as T1

def zeta(lam, p=0.99):
    lo = T.neglog_g(T.v_mode(lam), lam) + 1e-9
    return brentq(lambda t: T.F_d(t, lam) - p, lo, lo + 200)

def ABC(lam, phistar, c=2.0):
    J = T1.expected_J(np.ones((1, 1)), lam, phistar, c)   # p = 1: J = [[-A, -B], [-B, -C]]
    return -J[0, 0], -J[0, 1], -J[1, 1]

if __name__ == "__main__":
    lams = np.concatenate([np.arange(-25, -5, 1.0), np.arange(-5, 3, 0.25), np.arange(3, 41, 1.0)])
    print("lam   zeta   D/(AC) en phi = zeta, zeta+0.5, zeta+1, zeta+3, zeta+10, inf ; min A")
    for lam in lams:
        z = zeta(lam)
        row = []; amin = np.inf
        for ph in [z, z + 0.5, z + 1, z + 3, z + 10, np.inf]:
            A, B, C = ABC(lam, ph); amin = min(amin, A)
            row.append((A * C - B * B) / (A * C))
        print(f"{lam:6.2f} {z:6.3f} " + " ".join(f"{r:+.2e}" for r in row) + f"  {amin:.3e}", flush=True)
