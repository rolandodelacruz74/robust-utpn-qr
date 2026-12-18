# Certificacion (Arb) de eps_E(alpha; lambda0) > eps: se demuestra g(r) = (1-eps) a(r) - eps b(r) > 0 para todo r > 0,
# lo que implica rho(r) > eps para todo r (si b <= 0, rho = 1). Notacion de la Seccion h (sigma0 = 1):
#   a = alpha/(1+alpha) d,  d = r^a/(1+a) - (1+1/a) I + M0/a,  I = int f0 e_r^a,
#   b = S + a/(1+a) (M0 - r^a/(1+a)),  S = sup_z (e_r(z)^a - f0(z)^a).
# lambda0 puede ser una bola (intervalo); la cota vale para todo lambda0 en ella.
import sys
from flint import arb, ctx
ctx.prec = 128
def Phi(x): return (-x / arb(2).sqrt()).erfc() / 2
PI2 = 2 * arb.pi()
ZMIN = 1e-5

def setup(alpha, lam0, eps):
    A, L, E = arb(alpha), lam0, arb(eps)
    M0 = PI2 ** (-A / 2) / (1 + A).sqrt() * Phi(L * (1 + A).sqrt()) / Phi(L) ** (1 + A)
    return A, L, E, M0

def I_of(r, A, L):   # int_0^inf f0(z) r^a e^{-a r z} dz, forma cerrada
    t = A * r
    return r ** A * (t * t / 2 - t * L).exp() * Phi(L - t) / Phi(L)

def S_up(r, A, L, tol=arb("1e-7")):
    """cota superior rigurosa de sup_z (r^a e^{-a r z} - f0(z)^a) para todo r en la bola r, por ramificacion y acotacion en z.
    En cada celda [za, zb]: e_r^a es decreciente en z (cota en za) y f0^a es unimodal (minimo en un extremo).
    LB = max de cotas inferiores en puntos (valida para todo r de la bola); una celda con cota superior <= LB + slack
    se acepta, y el resultado es el maximo de las cotas superiores aceptadas (y de la cola)."""
    f0a = lambda z: ((-(z - L) ** 2 / 2).exp() / (PI2.sqrt() * Phi(L))) ** A
    val = lambda z: r ** A * (-A * r * z).exp() - f0a(z)
    Z = arb(40)
    res = (r ** A * (-A * r * Z).exp()).upper()          # cola z >= Z (f0^a >= 0)
    N = 400
    grid = [Z * k / N for k in range(N + 1)]
    pv = [val(z) for z in grid]
    LB = max(p.lower() for p in pv)
    spread = max(float(p.rad()) for p in pv)
    slack = max(float(tol.mid()), 4 * spread)
    cells = [(grid[k], grid[k + 1]) for k in range(N)]
    while cells:
        za, zb = cells.pop()
        v = (r ** A * (-A * r * za).exp() - f0a(za).min(f0a(zb))).upper()
        if v <= res or v <= LB:
            res = max(res, v) if v > res else res
            continue
        if float((v - LB).mid()) <= slack or float((zb - za).mid()) <= ZMIN:
            res = max(res, v); continue
        zm = (za + zb) / 2
        LB = max(LB, val(zm).lower())
        cells += [(za, zm), (zm, zb)]
    return arb(res)

def g_lower(rb, A, L, E, M0):
    I = I_of(rb, A, L)
    d = rb ** A / (1 + A) - (1 + 1 / A) * I + M0 / A
    a = A / (1 + A) * d
    S = S_up(rb, A, L)
    b = arb(S) + A / (1 + A) * (M0 - rb ** A / (1 + A))
    # b es una cota superior (S superior); g = (1-E) a - E b  -> cota inferior
    return (1 - E) * a - E * b

def certify(alpha, lam0, eps, verbose=True):
    A, L, E, M0 = setup(alpha, lam0, eps)
    # r pequeno: g >= M0 (1 - eps(1+a))/(1+a) - r^a  > 0  si r^a < M0(1-eps(1+a))/(1+a)
    rlo_pow = M0 * (1 - E * (1 + A)) / (1 + A)
    assert rlo_pow > 0
    r_lo = (rlo_pow.lower() * arb("0.99")) ** (1 / A)
    # r grande: g >= r^a [a/(1+a)^2 - eps - (1-eps) C/(a r - lam0)] - eps a M0/(1+a),  C = e^{-lam0^2/2}/(Phi(lam0) sqrt(2 pi))
    C = (-(L * L) / 2).exp() / (Phi(L) * PI2.sqrt())
    k0 = A / (1 + A) ** 2 - E
    assert k0 > 0
    r_hi = arb(2)
    while True:
        if A * r_hi > L:
            br = k0 - (1 - E) * C / (A * r_hi - L)
            if br > 0 and r_hi ** A * br - E * A * M0 / (1 + A) > 0: break
        r_hi *= 2
    # el corchete y r^a son crecientes en r para a r > lam0, asi que la cota vale para todo r >= r_hi
    # tramo medio en log r con subdivision adaptativa
    import math
    stack = [(float(r_lo.lower().log().mid()) if False else math.log(float(r_lo.mid())), math.log(float(r_hi.mid())))]
    # para cubrir exactamente [r_lo, r_hi] usamos bolas que contengan los extremos
    lo_f, hi_f = float(r_lo.lower().mid()), float(r_hi.upper().mid())
    stack = [(math.log(lo_f) - 1e-9, math.log(hi_f) + 1e-9)]
    nbox = 0; worst = None
    while stack:
        u1, u2 = stack.pop(); nbox += 1
        rb = arb(u1).exp().union(arb(u2).exp())
        g = g_lower(rb, A, L, E, M0)
        if g > 0:
            m = g.lower()
            worst = m if worst is None or m < worst else worst
            continue
        if u2 - u1 < 1e-7:
            if verbose: print("  falla en r =", math.exp(u1)); return False, nbox
        um = (u1 + u2) / 2; stack += [(u1, um), (um, u2)]
    if verbose:
        print(f"  alpha={alpha} lam0={lam0} eps={eps}: r_lo={float(r_lo.mid()):.3e}, r_hi={float(r_hi.mid()):.1f}, cajas={nbox}, min g >= {float(worst.mid()):.3e}")
    return True, nbox

if __name__ == "__main__":
    for alpha, eps in [(0.1, "0.019"), (0.25, "0.053"), (0.5, "0.074"), (1.0, "0.058")]:
        ok, n = certify(alpha, arb(3) / 4, eps)
        print(f"alpha={alpha}: eps_E(alpha; 0.75) > {eps}: {'CERTIFICADO' if ok else 'NO'}", flush=True)
