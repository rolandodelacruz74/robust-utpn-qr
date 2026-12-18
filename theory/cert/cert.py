# Certificacion asistida por computador (aritmetica de bolas, Arb) de que, para alpha = 1/4, lambda0 = 3/4,
# eps = 7/100 y contaminacion puntual en t = 8 (modelo homogeneo con sigma0 = 1), todo punto interior de la
# familia natural tiene H > F, con F = min de H sobre la cara exponencial. Coordenadas (a, u) = (-eta1, -eta2),
# u >= 0; la cara es u = 0, a > 0. Ver cert_notes.md para el argumento.
import sys, time
from flint import arb, ctx

ctx.prec = 512
ALPHA = arb(1) / 4; LAM0 = arb(3) / 4; EPS = arb(7) / 100; T = arb(8)
if len(sys.argv) > 2:
    EPS = arb(sys.argv[1]); T = arb(sys.argv[2])
if len(sys.argv) > 3:
    ALPHA = arb(sys.argv[3])
AL1 = 1 + ALPHA
CI = (1 + 1 / ALPHA) * (1 - EPS)
CP = (1 + 1 / ALPHA) * EPS
PHI0 = 1 / (2 * arb.pi()).sqrt()
HALF = arb(1) / 2

def Kvec(a, u):
    """[K_0..K_4](a,u), K_k = int_0^inf z^k exp(-a z - u z^2) dz, como bolas."""
    if u.is_zero():
        if not (a > 0):
            return None
        return [arb.fac_ui(k) / a ** (k + 1) for k in range(5)]
    x = a / (2 * u.sqrt())
    K = [(arb.pi() / u).sqrt() / 2 * x.erfc() * (x * x).exp()]
    K.append((1 - a * K[0]) / (2 * u))
    for m in range(0, 3):
        K.append(((m + 1) * K[m] - a * K[m + 1]) / (2 * u))
    return K

def P1(a, u): return AL1 * a, AL1 * u
def P2(a, u): return ALPHA * a - LAM0, ALPHA * u + HALF

K00 = Kvec(-LAM0, HALF)[0]
M0 = Kvec(*P1(-LAM0, HALF))[0] / K00 ** AL1

def mom(K):
    return [K[k] / K[0] for k in range(5)]

def hess_l(m):
    """Hessiano de l = log K0 en (a,u): [[m2-m1^2, m3-m1 m2],[., m4-m2^2]]."""
    return [[m[2] - m[1] ** 2, m[3] - m[1] * m[2]], [m[3] - m[1] * m[2], m[4] - m[2] ** 2]]

def terms(K0x, K1x, K2x):
    """M, I, P a partir de los vectores K en x, P1(x), P2(x); requiere (a,u) para P."""
    M = K1x[0] / K0x[0] ** AL1
    I = K2x[0] / (K0x[0] ** ALPHA * K00)
    return M, I

def point_eval(a, u):
    """H, grad H en un punto (bolas)."""
    Kx = Kvec(a, u); K1 = Kvec(*P1(a, u)); K2 = Kvec(*P2(a, u))
    M, I = terms(Kx, K1, K2)
    P = (-ALPHA * (a * T + u * T * T)).exp() / Kx[0] ** ALPHA
    H = M - CI * I - CP * P
    m0 = mom(Kx); m1 = mom(K1); m2 = mom(K2)
    gM = [M * AL1 * (m0[1] - m1[1]), M * AL1 * (m0[2] - m1[2])]
    gI = [I * ALPHA * (m0[1] - m2[1]), I * ALPHA * (m0[2] - m2[2])]
    gP = [P * ALPHA * (m0[1] - T), P * ALPHA * (m0[2] - T * T)]
    g = [gM[i] - CI * gI[i] - CP * gP[i] for i in range(2)]
    return H, g

def box_K(f, a1, a2, u1, u2):
    lo = Kvec(*f(a1, u1)); hi = Kvec(*f(a2, u2))
    if lo is None or hi is None:
        return None
    return [lo[k].union(hi[k]) for k in range(5)]

ident = lambda a, u: (a, u)

def box_terms_hess(a1, a2, u1, u2):
    """Enclosures de M, I, P y del Hessiano de H sobre la caja."""
    Kx = box_K(ident, a1, a2, u1, u2); K1 = box_K(P1, a1, a2, u1, u2); K2 = box_K(P2, a1, a2, u1, u2)
    if Kx is None or K1 is None or K2 is None:
        return None
    M, I = terms(Kx, K1, K2)
    A = a1.union(a2); U = u1.union(u2)
    # P: numerador decreciente en (a,u), denominador K0^alpha decreciente
    Pn_hi = (-ALPHA * (a1 * T + u1 * T * T)).exp(); Pn_lo = (-ALPHA * (a2 * T + u2 * T * T)).exp()
    P = Pn_lo.union(Pn_hi) / Kx[0] ** ALPHA
    m0 = mom(Kx); m1 = mom(K1); m2 = mom(K2)
    H0 = hess_l(m0); H1 = hess_l(m1); H2 = hess_l(m2)
    gM = [AL1 * (m0[1] - m1[1]), AL1 * (m0[2] - m1[2])]
    gI = [ALPHA * (m0[1] - m2[1]), ALPHA * (m0[2] - m2[2])]
    gP = [ALPHA * (m0[1] - T), ALPHA * (m0[2] - T * T)]
    B = [[None, None], [None, None]]
    for i in range(2):
        for j in range(2):
            hM = AL1 ** 2 * H1[i][j] - AL1 * H0[i][j] + gM[i] * gM[j]
            hI = ALPHA ** 2 * H2[i][j] - ALPHA * H0[i][j] + gI[i] * gI[j]
            hP = -ALPHA * H0[i][j] + gP[i] * gP[j]
            B[i][j] = (M * hM - CI * I * hI - CP * P * hP).abs_upper()
    return M, I, P, B

def s_bounds(a1, a2, u1, u2):
    s_up = (a2 if a2 > 0 else arb(0)) + 2 * PHI0 * (2 * u2).sqrt()
    s_lo = PHI0 * (2 * u1).sqrt()
    if a1 > 0:
        s_lo = s_lo.max(a1)
    return s_lo, s_up

def lambda_lower(x):  # cota inferior exacta de una bola
    return x.lower()

stats = {"spread": 0, "big": 0, "face": 0, "zero": 0, "taylor": 0, "split": 0, "fail": 0}
failures = []

def test_box(a1, a2, u1, u2, F_up, consts):
    s_spread, s_big, C0, Mplus = consts
    s_lo, s_up = s_bounds(a1, a2, u1, u2)
    if s_up < s_spread:
        stats["spread"] += 1; return True
    if s_lo > s_big:
        stats["big"] += 1; return True
    if u1.is_zero() and not (a1 > 0):
        return False
    bt = box_terms_hess(a1, a2, u1, u2)
    if bt is None:
        return False
    M, I, P, B = bt
    # (0) cota de orden cero con monotonia en las esquinas; I <= C0 (Holder)
    Iu = I.upper() if I.upper() < C0 else C0
    LB0 = M.lower() - CI * Iu - CP * P.upper()
    if LB0 > F_up:
        stats["zero"] += 1; return True
    ra = (a2 - a1) / 2; ca = (a1 + a2) / 2
    # (1) cota anclada en la cara: H(a,u) - F >= max(0, H(a,0) - F_up) + u dH/du(a,0) - B22 u^2 / 2,
    #     con el Hessiano acotado sobre [a1,a2] x [0,u2]
    if a1 > 0 and u2 <= arb("0.05"):
        bt0 = bt if u1.is_zero() else box_terms_hess(a1, a2, arb(0), u2)
        if bt0 is not None:
            B0 = bt0[3]
            Hc, gc = point_eval(ca, arb(0))
            faceLB = Hc - F_up - gc[0].abs_upper() * ra - B0[0][0] * ra * ra / 2
            s = gc[1] - B0[0][1] * ra
            q = lambda uu: uu * s - B0[1][1] * uu * uu / 2
            qmin = q(u2) if u1.is_zero() else q(u1).min(q(u2))
            if u1.is_zero():
                ok = (faceLB > 0 and faceLB + qmin.min(arb(0)) > 0) or \
                     (s > 0 and u2 * B0[1][1] < 2 * s)
            else:
                ok = (faceLB > 0 and faceLB + qmin > 0) or (qmin > 0)
            if ok:
                stats["face"] += 1; return True
    # (2) Taylor de segundo orden en el centro
    if not u1.is_zero():
        ru = (u2 - u1) / 2; cu = (u1 + u2) / 2
        Hc, gc = point_eval(ca, cu)
        LB2 = Hc - gc[0].abs_upper() * ra - gc[1].abs_upper() * ru - (B[0][0] * ra * ra + 2 * B[0][1] * ra * ru + B[1][1] * ru * ru) / 2
        if LB2 > F_up:
            stats["taylor"] += 1; return True
    return False

def certify(boxes, F_up, consts, max_boxes=3_000_000, min_width=1e-12):
    stack = list(boxes); n = 0; t0 = time.time()
    while stack:
        a1, a2, u1, u2 = stack.pop()
        n += 1
        if n > max_boxes:
            print("limite de cajas alcanzado"); return False
        A1, A2, U1, U2 = arb(a1), arb(a2), arb(u1), arb(u2)
        if test_box(A1, A2, U1, U2, F_up, consts):
            continue
        # dividir: en u geometricamente si u1 > 0 y u2/u1 > 1.5; si no, la dimension relativa mayor
        stats["split"] += 1
        wa = a2 - a1
        if u1 == 0.0:
            if u2 > 1e-14 and (u2 > 1e-3 * max(wa, 1e-9) or wa < min_width):
                stack += [(a1, a2, 0.0, u2 / 8), (a1, a2, u2 / 8, u2)]; continue
        elif u2 / u1 > 1.5:
            um = (u1 * u2) ** 0.5
            if (um - u1) > wa * 0.5 or wa < min_width:
                stack += [(a1, a2, u1, um), (a1, a2, um, u2)]; continue
        if wa < min_width and (u2 - u1) < min_width:
            stats["fail"] += 1; failures.append((a1, a2, u1, u2)); continue
        if wa >= (u2 - u1) or u1 == 0.0:
            am = (a1 + a2) / 2; stack += [(a1, am, u1, u2), (am, a2, u1, u2)]
        else:
            um = (u1 + u2) / 2; stack += [(a1, a2, u1, um), (a1, a2, um, u2)]
        if n % 20000 == 0:
            print(f"  cajas {n}, pila {len(stack)}, {stats}, {time.time()-t0:.0f}s", flush=True)
    return stats["fail"] == 0
