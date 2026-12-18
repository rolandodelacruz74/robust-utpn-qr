# Constantes rigurosas (Arb) para la certificacion: alpha = 1/4, lambda0 = 3/4, eps = 7/100, t = 8.
from flint import arb, ctx
ctx.prec = 200
ALPHA = arb(1) / 4; LAM0 = arb(3) / 4; EPS = arb(7) / 100; T = arb(8)
PHI0 = 1 / (2 * arb.pi()).sqrt()

def K0(a, u):
    """int_0^inf exp(-a z - u z^2) dz, u >= 0 (u = 0 requiere a > 0)."""
    a = arb(a); u = arb(u)
    if u == 0:
        return 1 / a
    x = a / (2 * u.sqrt())
    return (arb.pi() / u).sqrt() / 2 * x.erfc() * (x * x).exp()

def Hval(a, u):
    al = ALPHA
    k0 = K0(a, u)
    M = K0((1 + al) * a, (1 + al) * u) / k0 ** (1 + al)
    K00 = K0(-LAM0, arb(1) / 2)
    I = K0(al * a - LAM0, al * u + arb(1) / 2) / (k0 ** al * K00)
    P = (-al * (a * T + u * T * T)).exp() / k0 ** al
    return M - (1 + 1 / al) * ((1 - EPS) * I + EPS * P), M, I, P

if __name__ == "__main__":
    import numpy as np
    from scipy.optimize import minimize_scalar
    f = lambda a: float(Hval(arb(a), 0)[0].mid())
    r = minimize_scalar(f, bounds=(0.1, 3), method="bounded", options={"xatol": 1e-12})
    rhat = arb(r.x)
    F_up = Hval(rhat, 0)[0]
    print("r_hat =", r.x, " F (upper ball) =", F_up)
    al = ALPHA
    M0 = K0((1 + al) * (-LAM0), (1 + al) / 2) / K0(-LAM0, arb(1) / 2) ** (1 + al)
    c1 = 1 - (1 + al) ** 2 * EPS / al
    cI = (1 + 1 / al) * (1 - EPS)
    c2 = cI * M0 ** (1 / (1 + al))
    beta = al / (1 + al)
    print("M0 =", M0, " c1 =", c1, " c2 =", c2)
    psi = lambda M: c1 * M - c2 * M ** beta
    Fu = F_up.upper()
    # M_minus: psi(M) > F_up en (0, M_minus]; M_plus: psi > F_up en [M_plus, inf)
    import mpmath
    def root(lo, hi):
        for _ in range(200):
            mid = (lo + hi) / 2
            if (psi(arb(mid)) - Fu).lower() > 0: hi_ok = True
            else: hi_ok = False
            yield mid
    Mmin = float(((beta * c2 / c1) ** (1 + al)).mid())
    lo, hi = 1e-12, Mmin
    for _ in range(100):
        mid = (lo + hi) / 2
        if (psi(arb(mid)) - Fu).lower() > 0: lo = mid
        else: hi = mid
    M_minus = lo
    lo, hi = Mmin, 1e8
    for _ in range(200):
        mid = (lo + hi) / 2
        if (psi(arb(mid)) - Fu).lower() > 0: hi = mid
        else: lo = mid
    M_plus = hi
    k = (1 + 1 / al) - 1 / (1 + al)
    s_spread = float(((-Fu) / k) ** (1 / al))
    s_big = float(((1 + al) * M_plus) ** (1 / al))
    print("M_- =", M_minus, " M_+ =", M_plus, " s_spread =", s_spread, " s_big =", s_big)
    print("u_max (s >= phi0 sqrt(2u) > s_big) =", (s_big / float(PHI0.mid())) ** 2 / 2)
