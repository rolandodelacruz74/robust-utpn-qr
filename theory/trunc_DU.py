# Condicion de diseno uniforme (D_{U,c}) del MDPDE-T (Teorema b:thm:trunc) para el diseno de referencia:
# x = (1, x1, b), x1 ~ N(0,1) truncada a [-3,3], b ~ Bernoulli(p_b), beta0 = (-1, 0.4, -0.3), lambda0 = 0.75.
#   L(x) = {(1-eps) S0(x)/alpha - eps} M'_0x,   R(x) = {(1-eps) S0(x) + eps} kappa_U(epsbar(x)) M'_0x,
#   epsbar = eps/{(1-eps) S0 + eps},  M'_0x = sigma0^-alpha m_alpha(lambda0 - c/sigma0).
# Hiperplanos de soporte con masa: {b=0}, {b=1}. Condicion: int_{b=1} L > int_{b=0} R  y  int_{b=0} L > int_{b=1} R.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.legendre import leggauss
LAM0 = 0.75; B0 = np.array([-1.0, 0.4, -0.3])
xg, wg = leggauss(200); xg = 3 * xg; wg = 3 * wg * norm.pdf(xg) / (norm.cdf(3) - norm.cdf(-3))

def m_alpha(lam, a):
    return (2 * np.pi) ** (-a / 2) / np.sqrt(1 + a) * norm.cdf(lam * np.sqrt(1 + a)) / norm.cdf(lam) ** (1 + a)

def kU_holder(e, a):
    c1 = 1 - (1 + a) ** 2 * e / a; kL = (1 - e * (1 + a)) / a
    km = (1 / (1 + a)) * (a / ((1 + a) * c1)) ** a * ((1 + 1 / a) * (1 - e)) ** (1 + a)
    return km - kL

def group(b, eps, a, c):
    s0 = np.exp(B0[0] + B0[1] * xg + B0[2] * b)
    S0 = norm.cdf(LAM0 - c / s0) / norm.cdf(LAM0)
    eb = eps / ((1 - eps) * S0 + eps)
    Mp = s0 ** (-a) * m_alpha(LAM0 - c / s0, a)
    L = ((1 - eps) * S0 / a - eps) * Mp
    R = ((1 - eps) * S0 + eps) * kU_holder(eb, a) * Mp
    return np.sum(wg * L), np.sum(wg * R), eb.max()

def holds(eps, a, c, pb):
    L1, R1, e1 = group(1, eps, a, c); L0, R0, e0 = group(0, eps, a, c)
    assert max(e0, e1) < a / (1 + a) ** 2
    return pb * L1 > (1 - pb) * R0 and (1 - pb) * L0 > pb * R1, (pb * L1, (1 - pb) * R0, (1 - pb) * L0, pb * R1)

GUAR = {0.25: {0: 0.053, 0.01: 0.046, 0.02: 0.040}, 0.5: {0: 0.075, 0.01: 0.067, 0.02: 0.059}}
if __name__ == "__main__":
    for a in [0.25, 0.5]:
        for c in [0, 0.01, 0.02]:
            g = GUAR[a][c]
            for pb in [0.5, 0.2, 0.05]:
                grid = np.linspace(1e-4, g, 400)
                ok = [holds(e, a, c, pb)[0] for e in grid]
                thr = grid[np.argmin(ok)] if not all(ok) else None
                h, v = holds(g, a, c, pb)
                print(f"alpha={a} c={c} p_b={pb}: guar={g}  (D_U,c) en eps=guar: {h}  "
                      f"[{v[0]:.3f}>{v[1]:.3f}, {v[2]:.3f}>{v[3]:.3f}]  primer fallo: {thr}")
