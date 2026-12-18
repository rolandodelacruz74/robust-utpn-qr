# Certificacion (aritmetica de bolas, Arb) de una cota superior para kappa_U^*(alpha, lambda0, eps).
#   kappa_U^* M0 = sup_{eta, z} G(eta, z),
#   G = -kappa_L M0 - M(eta) + CI I(eta) + CE (f_eta^a(z) - f0^a(z)),  CI = (1+1/a)(1-eps), CE = (1+1/a) eps.
# Modelo homogeneo sigma0 = 1, lambda0 = 3/4. Coordenadas (a, u) = (-eta1, -eta2), u >= 0; cara u = 0, a > 0.
# Se certifica G <= kbar M0 en todo el dominio:
#   (i)  exclusion por M (Holder + Lema h:lem:Mlower): G <= psi(M) = -kL M0 - c1 M + CI M0^(1-b) M^b < kbar M0
#        si M <= M_- o M >= M_+; con M <= s^a y s^a <= (1+a) M esto excluye s < s_spread y s > s_big;
#   (ii) cola a <= -A (lambda >= 0, densidad normal truncada trasladada): G <= -kL M0 + CI I, con I acotada
#        analiticamente;
#   (iii) region compacta restante: ramificacion y acotacion en (a, u) con supremo en z por subdivision.
# Uso: python3 cert_kappa.py alpha eps kbar [A]
import sys, time
from flint import arb, ctx

ctx.prec = 128
ALPHA = arb(sys.argv[1]); EPS = arb(sys.argv[2]); KBAR = arb(sys.argv[3])
A_TAIL = float(sys.argv[4]) if len(sys.argv) > 4 else 40.0
import os
LAM0 = arb(3) / 4; HALF = arb(1) / 2
if "LAM0_LO" in os.environ:   # lambda0 en un intervalo: la cota vale para todo lambda0 en el
    LAM0 = arb(os.environ["LAM0_LO"]).union(arb(os.environ["LAM0_HI"]))   # intervalo (bolas)
AL1 = 1 + ALPHA; C = 1 + 1 / ALPHA
CI = C * (1 - EPS); CE = C * EPS
KL = (1 - EPS * AL1) / ALPHA
C1 = 1 - CE * AL1
BETA = ALPHA / AL1
PHI0 = 1 / (2 * arb.pi()).sqrt()

def K0(a, u):
    """int_0^inf exp(-a z - u z^2) dz (u >= 0; u = 0 exige a > 0)."""
    if u.is_zero():
        return 1 / a
    if a > 0 and u < a * a * arb("1e-6"):
        return Ksmall(a, u, 0)
    x = a / (2 * u.sqrt())
    return (arb.pi() / u).sqrt() / 2 * x.erfc() * (x * x).exp()

def Ksmall(a, u, k):
    """u pequeno frente a a^2: 1 - u z^2 <= exp(-u z^2) <= 1 da
       k!/a^(k+1) - u (k+2)!/a^(k+3) <= K_k <= k!/a^(k+1)."""
    hi = arb.fac_ui(k) / a ** (k + 1)
    lo = hi - u * arb.fac_ui(k + 2) / a ** (k + 3)
    return lo.union(hi)

K00 = K0(-LAM0, HALF)
M0 = K0(-AL1 * LAM0, AL1 * HALF) / K00 ** AL1
TGT = KBAR * M0
assert C1 > 0, "eps >= alpha/(1+alpha)^2"

# ---------- (i) exclusion por M ----------
def psi(M):
    return -KL * M0 - C1 * M + CI * M0 ** (1 - BETA) * M ** BETA

Mstar = float(((BETA * CI * M0 ** (1 - BETA) / C1) ** AL1).mid())  # maximizador de psi (concava)

def bisect(lo, hi, left):
    """Encuentra M lejos de Mstar con psi(M) < TGT (certificado)."""
    for _ in range(400):
        mid = (lo * hi) ** 0.5
        ok = (psi(arb(mid)) < TGT)
        if left:
            lo, hi = (mid, hi) if ok else (lo, mid)
        else:
            lo, hi = (lo, mid) if ok else (mid, hi)
    return lo if left else hi

# valor exacto del maximo de psi: en M* = (b CI M0^(1-b)/c1)^(1+a), psi(M*) = -kL M0 + c1 M* (1/b - 1)
Mst = (BETA * CI * M0 ** (1 - BETA) / C1) ** AL1
psi_max = -KL * M0 + C1 * Mst * (1 / BETA - 1)
print(f"alpha={sys.argv[1]} eps={sys.argv[2]} kbar={sys.argv[3]} lambda0={LAM0}: M0={float(M0.mid()):.6f} kL={float(KL.mid()):.5f} "
      f"kU(Holder)={float((psi_max / M0).mid()):.5f}", flush=True)
if psi_max < TGT:
    print("CERTIFICADO por Holder: sup psi < kbar M0"); sys.exit(0)

M_minus = bisect(1e-300, Mstar, left=True)
M_plus = bisect(Mstar, 1e300, left=False)
assert psi(arb(M_minus)) < TGT and psi(arb(M_plus)) < TGT and M_minus < Mstar < M_plus
S_SPREAD = arb(M_minus) ** (1 / ALPHA)            # s < s_spread  => M <= s^a < M_-
S_BIG = (AL1 * arb(M_plus)) ** (1 / ALPHA)       # s > s_big     => M >= s^a/(1+a) > M_+
U_HI = (S_BIG / PHI0) ** 2 / 2                   # s >= phi0 sqrt(2u)
U_LO = (S_SPREAD / (2 * PHI0)) ** 2 / 2          # a <= 0: s <= 2 phi0 sqrt(2u)
print(f"M_-={M_minus:.4e} M_+={M_plus:.4e} s_spread={float(S_SPREAD.mid()):.4e} s_big={float(S_BIG.mid()):.4f} "
      f"u in [{float(U_LO.mid()):.3e}, {float(U_HI.mid()):.3f}] (a<=0)", flush=True)

def s_bounds(a1, a2, u1, u2):
    s_up = (a2 if a2 > 0 else arb(0)) + 2 * PHI0 * (2 * u2).sqrt()
    s_lo = PHI0 * (2 * u1).sqrt()
    if a1 > 0:
        s_lo = s_lo.max(a1)
    return s_lo, s_up

# ---------- (ii) cola a <= -A ----------
def Phi(x): return (-x / arb(2).sqrt()).erfc() / 2

def tail_ok(A):
    """Para a <= -A, u in [U_LO, U_HI]: moda m = -a/(2u) >= A/(2 U_HI);
       I <= s^a [exp(-a u m^2/4) + S0(m/2)], s <= 2 phi0 sqrt(2u)."""
    A = arb(A)
    m_lo = A / (2 * U_HI)
    s_hi = 2 * PHI0 * (2 * U_HI).sqrt()
    S0 = Phi(LAM0 - m_lo / 2) / Phi(LAM0)
    Iub = s_hi ** ALPHA * ((-ALPHA * U_LO * m_lo ** 2 / 4).exp() + S0)
    return (-KL * M0 + CI * Iub) < TGT

A = A_TAIL
while not tail_ok(A):
    A *= 1.5
print(f"cola certificada para a <= -{A:.2f}", flush=True)

# ---------- (iii) region compacta ----------
def f0a(z):  # f0^a(z) como bola (z bola)
    return (ALPHA * (LAM0 * z - z * z / 2)).exp() / K00 ** ALPHA

def qmax(a1, u1, z1, z2):
    """max de -a1 z - u1 z^2 sobre z in [z1, z2] (z2 = None: infinito); devuelve bola superior."""
    if u1.is_zero():
        if not (a1 > 0) and z2 is None:
            return None
        zz = z1 if a1 >= 0 else z2
        return -a1 * zz
    zs = -a1 / (2 * u1)
    if zs < z1:
        zz = z1
    elif z2 is not None and zs > z2:
        zz = z2
    else:
        return a1 * a1 / (4 * u1)
    return -a1 * zz - u1 * zz * zz

def f0a_min(z1, z2):
    if z2 is None:
        return arb(0)
    return f0a(z1).min(f0a(z2))

stats = {"noz": 0, "tail": 0, "spread": 0, "big": 0, "ok": 0, "split": 0, "zcells": 0, "fail": 0}
failures = []

def sup_z_ok(a1, u1, Kx_lo, Dneed, zmax_depth=40):
    """Verifica f^a(z) - f0^a(z) <= Dneed para todo z >= 0, con f^a <= exp(a qmax)/Kx_lo^a."""
    den = Kx_lo ** ALPHA
    stack = [(0.0, 1.0, 0), (1.0, None, 0)]
    while stack:
        z1, z2, d = stack.pop(); stats["zcells"] += 1
        Z1 = arb(z1); Z2 = None if z2 is None else arb(z2)
        q = qmax(a1, u1, Z1, Z2)
        if q is None:
            return False
        up = (ALPHA * q).exp() / den - f0a_min(Z1, Z2)
        if up < Dneed:
            continue
        if d >= zmax_depth:
            return False
        if z2 is None:
            stack += [(z1, 2 * z1, d + 1), (2 * z1, None, d + 1)]
        else:
            zm = (z1 + z2) / 2
            stack += [(z1, zm, d + 1), (zm, z2, d + 1)]
    return True

def Kvec3(a, u):
    """[K0, K1, K2](a, u); None si no es finito."""
    if u.is_zero():
        if not (a > 0):
            return None
        return [1 / a, 1 / a ** 2, 2 / a ** 3]
    if a > 0 and u < a * a * arb("1e-6"):
        return [Ksmall(a, u, k) for k in range(3)]
    x = a / (2 * u.sqrt())
    k0 = (arb.pi() / u).sqrt() / 2 * x.erfc() * (x * x).exp()
    k1 = (1 - a * k0) / (2 * u)
    k2 = (k0 - a * k1) / (2 * u)
    return [k0, k1, k2]

def mom_box(f, a1, a2, u1, u2):
    """Enclosure de (m1, m2) = (E z, E z^2) bajo exp(-<f(x), (z, z^2)>)/K0 sobre la caja: ambos son
       no crecientes en cada coordenada (derivadas = -Var, -Cov(z, z^2) <= 0 en z >= 0) y f es creciente."""
    lo = Kvec3(*f(a2, u2)); hi = Kvec3(*f(a1, u1))
    if lo is None or hi is None:
        return None
    return [(lo[k] / lo[0]).union(hi[k] / hi[0]) for k in (1, 2)]

P1 = lambda a, u: (AL1 * a, AL1 * u)
P2 = lambda a, u: (ALPHA * a - LAM0, ALPHA * u + HALF)
ID = lambda a, u: (a, u)

def sup_z_ok(ca, cu, Lc, da, du, m1x, m2x, a1, u1, Lx_lo, Dneed, zmax_depth=30):
    """f_eta^a(z) - f0^a(z) <= Dneed para todo z >= 0 y eta en la caja (forma centrada en eta)."""
    stack = [(0.0, 1.0, 0), (1.0, None, 0)]; nz = 0
    while stack:
        z1, z2, d = stack.pop(); stats["zcells"] += 1; nz += 1
        if nz > 4000:
            return False
        if z2 is None:
            q = qmax(a1, u1, arb(z1), None)
            if q is None:
                return False
            up = (ALPHA * (q - Lx_lo)).exp()
        else:
            Z = arb(z1).union(arb(z2))
            lf = ALPHA * (-ca * Z - cu * Z * Z - Lc + (m1x - Z) * da + (m2x - Z * Z) * du)
            up = lf.exp() - f0a(arb(z1)).min(f0a(arb(z2)))
        if up < Dneed:
            continue
        if d >= zmax_depth:
            return False
        if z2 is None:
            stack += [(z1, 2 * z1, d + 1), (2 * z1, None, d + 1)]
        else:
            zm = (z1 + z2) / 2
            stack += [(z1, zm, d + 1), (zm, z2, d + 1)]
    return True

def test_box(a1, a2, u1, u2):
    A1, A2, U1, U2 = arb(a1), arb(a2), arb(u1), arb(u2)
    s_lo, s_up = s_bounds(A1, A2, U1, U2)
    if s_up < S_SPREAD:
        stats["spread"] += 1; return True
    if s_lo > S_BIG:
        stats["big"] += 1; return True
    if A2 <= 0 and U1 > 0:
        # lambda >= 0: G <= -kL M0 + CI I, I <= s^a [exp(-a u m^2/4) + S0(m/2)], m = -a/(2u) >= m_lo
        m_lo = -A2 / (2 * U2)
        Iub = s_up ** ALPHA * ((-ALPHA * U1 * m_lo ** 2 / 4).exp() + Phi(LAM0 - m_lo / 2) / Phi(LAM0))
        if -KL * M0 + CI * Iub < TGT:
            stats["tail"] += 1; return True
    if U1.is_zero() and not (A1 > 0):
        return False
    mx = mom_box(ID, A1, A2, U1, U2); m1b = mom_box(P1, A1, A2, U1, U2); m2b = mom_box(P2, A1, A2, U1, U2)
    if mx is None or m1b is None or m2b is None:
        return False
    ca = arb((a1 + a2) / 2); cu = arb((u1 + u2) / 2)
    da = arb(0, (a2 - a1) / 2 * (1 + 1e-9) + 1e-14 * max(abs(a1), abs(a2), 1.0))
    du = arb(0, (u2 - u1) / 2 * (1 + 1e-9) + 1e-14 * max(abs(u2), 1.0))
    # el radio de da, du cubre la caja (los extremos son numeros de punto flotante exactos)
    Lc = K0(ca, cu).log()
    logM = K0(*P1(ca, cu)).log() - AL1 * Lc + AL1 * ((mx[0] - m1b[0]) * da + (mx[1] - m1b[1]) * du)
    logI = K0(*P2(ca, cu)).log() - ALPHA * Lc - K00.log() + ALPHA * ((mx[0] - m2b[0]) * da + (mx[1] - m2b[1]) * du)
    M_lo = logM.exp(); I_up = logI.exp()
    rest = -KL * M0 - M_lo + CI * I_up
    Dneed = (TGT - rest.upper()) / CE
    if not (Dneed > 0):
        return False
    if rest + CE * s_up ** ALPHA < TGT:   # sin z: f^a(z) - f0^a(z) <= s^a
        stats["noz"] += 1; return True
    Lx_lo = (Lc - mx[0] * da - mx[1] * du)  # L(x) = Lc + grad.(x - c), grad = -(m1, m2)
    return sup_z_ok(ca, cu, Lc, da, du, mx[0], mx[1], A1, U1, Lx_lo, Dneed)

def certify(boxes, max_boxes=20_000_000, min_w=1e-9):
    stack = list(boxes); n = 0; t0 = time.time()
    while stack:
        a1, a2, u1, u2 = stack.pop(); n += 1
        if n > max_boxes:
            print("limite de cajas"); return False
        if test_box(a1, a2, u1, u2):
            stats["ok"] += 1; continue
        stats["split"] += 1
        wa = a2 - a1
        if u1 == 0.0:
            if u2 > 1e-14 and (u2 > 1e-3 * max(wa, 1e-9) or wa < min_w):
                stack += [(a1, a2, 0.0, u2 / 8), (a1, a2, u2 / 8, u2)]; continue
        elif u2 / u1 > 1.5:
            um = (u1 * u2) ** 0.5
            if (um - u1) > wa * 0.5 or wa < min_w:
                stack += [(a1, a2, u1, um), (a1, a2, um, u2)]; continue
        if wa < min_w and (u2 - u1) < min_w:
            stats["fail"] += 1; failures.append((a1, a2, u1, u2)); continue
        if wa >= (u2 - u1) or u1 == 0.0:
            am = (a1 + a2) / 2; stack += [(a1, am, u1, u2), (am, a2, u1, u2)]
        else:
            um = (u1 + u2) / 2; stack += [(a1, a2, u1, um), (a1, a2, um, u2)]
        if n % 20000 == 0:
            print(f"  cajas {n}, pila {len(stack)}, {stats}, {time.time()-t0:.0f}s", flush=True)
    print(f"  total cajas {n}, {stats}, {time.time()-t0:.0f}s", flush=True)
    return stats["fail"] == 0

if __name__ == "__main__":
    a_hi = float(S_BIG.upper()) * 1.0001
    u_hi = float(U_HI.upper()) * 1.0001
    import numpy as np
    ag = np.unique(np.concatenate([-np.geomspace(A, 1e-3, 80), [0.0], np.geomspace(1e-3, a_hi, 60)]))
    ug = np.concatenate([[0.0], np.geomspace(1e-8, u_hi, 60)])
    boxes = [(ag[i], ag[i + 1], ug[j], ug[j + 1]) for i in range(len(ag) - 1) for j in range(len(ug) - 1)]
    # u > u_hi excluido (s > s_big); a > a_hi excluido (s >= a > s_big); a < -A: cola.
    ok = certify(boxes)
    print("CERTIFICADO" if ok else f"FALLA ({len(failures)} cajas)", flush=True)
