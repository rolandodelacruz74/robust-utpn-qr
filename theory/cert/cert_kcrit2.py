# Certificacion en aritmetica de bolas (Arb) de la condicion (iii) de la Proposicion t:prop:Kcrit en el diseno de referencia:
# alpha = 1/4, lambda0 = 3/4, c = 0, eps = 7/100, K_x = delta_3, x = (1, x1, x2), x1 ~ N(0,1) truncada a [-3,3], x2 ~ Bernoulli(1/2),
# beta0 = (-1, 0.4, -0.3). Se prueba H(theta_bar) < Gamma_K con un competidor interior explicito theta_bar.
#  * Cota superior de H(theta_bar) = E_X H_{G_X}(eta_X(theta_bar)): celdas en x1 con masas exactas de la normal truncada y evaluacion
#    en bolas del integrando en forma cerrada.
#  * Cota inferior de Gamma_K = E_X min{inf_r H_{G_X}(e_r), 0}: con rho = r sigma0(x) y tau = 3/sigma0(x),
#    inf_r H_{G_x}(e_r) = sigma0(x)^{-alpha} psi(tau), psi(tau) = inf_rho rho^alpha B(rho, tau),
#    B(rho, tau) = 1/(1+alpha) - (1+1/alpha){(1-eps) e^{-lambda0^2/2} R(alpha rho - lambda0)/Phi(lambda0) + eps e^{-alpha rho tau}},
#    R(x) = e^{x^2/2} Phi(-x) decreciente. B es creciente en rho y en tau, luego psi es creciente en tau. Se certifican cotas inferiores
#    de psi en una grilla de tau (ramificacion y acotacion en log rho, colas en rho excluidas analiticamente) y se usan por monotonia.
# Uso: python3 cert_kcrit2.py [celdas x1] [puntos tau] [eps]
import sys, time, math, bisect
from flint import arb, ctx
ctx.prec = 128
NC = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
AL = arb(1) / 4; LAM0 = arb(3) / 4; EPS = arb(sys.argv[3]) if len(sys.argv) > 3 else arb(7) / 100; T = arb(3)
B0 = (arb(-1), arb(2) / 5, arb(-3) / 10)
TH = (arb("-0.9022"), arb("0.4272"), arb("-0.3203"), arb("0.6234"))
PI = arb.pi(); SQ2 = arb(2).sqrt(); K1 = 1 + 1 / AL
def Phi(x): return (-x / SQ2).erfc() / 2
def mal(l): return (2 * PI) ** (-AL / 2) * (1 + AL) ** (-arb(1) / 2) * Phi(l * (1 + AL).sqrt()) / Phi(l) ** (1 + AL)
def H_int(s, l, s0):
    M = s ** (-AL) * mal(l)
    A = AL / s ** 2 + 1 / s0 ** 2; B = AL * l / s + LAM0 / s0; Cc = (AL * l * l + LAM0 ** 2) / 2
    C = (2 * PI) ** (-(1 + AL) / 2) * s ** (-AL) / s0 / Phi(l) ** AL / Phi(LAM0)
    I = C * (-Cc + B * B / (2 * A)).exp() * (2 * PI / A).sqrt() * Phi(B / A.sqrt())
    P = s ** (-AL) * (2 * PI) ** (-AL / 2) * Phi(l) ** (-AL) * (-AL / 2 * (T / s - l) ** 2).exp()
    return M - K1 * ((1 - EPS) * I + EPS * P)
CF = (-LAM0 ** 2 / 2).exp() / Phi(LAM0)
def Rm(x): return (x * x / 2).exp() * Phi(-x)
def Bk(rho, tau): return 1 / (1 + AL) - K1 * ((1 - EPS) * CF * Rm(AL * rho - LAM0) + EPS * (-AL * rho * tau).exp())
RHO_LO = arb("1e-10"); RHO_HI = arb(20)
def check(c, m):
    if not c: raise RuntimeError(m)
def psi_lower(tau, tol=1e-7, wmin=1e-7):
    """cota inferior rigurosa de min{psi(tau), 0} en un punto exacto tau"""
    a0, b0 = math.log(1e-10), math.log(20.0); n0 = 300; w = (b0 - a0) / n0
    # colas: para todo rho, H >= rho^alpha (1/(1+alpha) - K1) >= -K1 rho^alpha; rho <= e^{a0}
    lo_t = (-K1 * arb(a0).exp().upper() ** AL).lower()
    # rho >= e^{b0}: B creciente en rho y B(e^{b0}) > 0, luego H >= 0
    check(Bk(arb(b0).exp().lower(), tau).lower() > 0, "cola rho >= RHO_HI")
    boxes = [(a0 + i * w, a0 + (i + 1) * w) for i in range(n0)]
    U = min(float((arb((a + b) / 2).exp() ** AL * Bk(arb((a + b) / 2).exp(), tau)).upper().mid()) for a, b in boxes)
    lb = arb(0)
    while boxes:
        nxt = []
        for a, b in boxes:
            rl = arb(a).exp().lower(); ru = arb(b).exp().upper()
            bb = Bk(rl, tau)
            lo = min((rl ** AL * bb).lower(), (ru ** AL * bb).lower())
            if float(lo.mid()) >= U - tol or b - a < wmin:
                if lo < lb: lb = lo
                continue
            m = (a + b) / 2; rm = arb(m).exp()
            U = min(U, float((rm ** AL * Bk(rm, tau)).upper().mid()))
            nxt += [(a, m), (m, b)]
        boxes = nxt
    return lb if lb < lo_t else lo_t
def conditions():
    # (i): ess sup eps_c(x) = eps < alpha (1+alpha)^{-2}
    check(EPS < AL / (1 + AL) ** 2, "condicion (i)")
    # (ii): condicion explicita del Lema r:lem:D con c = 0; solo {x2=0} y {x2=1} tienen masa positiva;
    # E[sigma0^{-alpha}; x2=1] / E[sigma0^{-alpha}; x2=0] = e^{0.3 alpha} (p_b = 1/2), luego basta kU/kL < e^{-0.3 alpha}
    c1 = 1 - (1 + AL) ** 2 * EPS / AL; kL = (1 - EPS * (1 + AL)) / AL
    km = (AL / ((1 + AL) * c1)) ** AL * ((1 + 1 / AL) * (1 - EPS)) ** (1 + AL) / (1 + AL)
    ratio = (km - kL) / kL
    check(c1 > 0 and ratio < (-(arb(3) / 10) * AL).exp(), "condicion (ii)")
    print(f"(i) eps < alpha/(1+alpha)^2; (ii) kU/kL = {float(ratio.mid()):.5f} < e^(-0.3 alpha) = {float((-(arb(3)/10)*AL).exp().mid()):.5f}", flush=True)
def run():
    t0 = time.time()
    conditions()
    # grilla geometrica en tau que cubre [3/sigma0_max, 3/sigma0_min]
    s0max = (B0[0] + B0[1] * 3).exp(); s0min = (B0[0] - B0[1] * 3 + B0[2]).exp()
    tlo = float((T / s0max).lower().mid()) * 0.999; thi = float((T / s0min).upper().mid()) * 1.001
    taus = [tlo * (thi / tlo) ** (j / (NT - 1)) for j in range(NT)]
    PL = [psi_lower(arb(t)) for t in taus]
    print(f"psi certificada en {NT} puntos de tau en [{tlo:.4f}, {thi:.4f}] ({time.time()-t0:.0f} s); psi_lower min {min(float(p.mid()) for p in PL):.6f}", flush=True)
    Z = Phi(arb(3)) - Phi(arb(-3))
    Hup = arb(0); Glo = arb(0)
    for x2 in (0, 1):
        for i in range(NC):
            a = arb(-3) + arb(6) * i / NC; b = arb(-3) + arb(6) * (i + 1) / NC
            mass = (Phi(b) - Phi(a)) / Z / 2
            X1 = arb((a + b) / 2, (b - a) / 2)
            s0 = (B0[0] + B0[1] * X1 + B0[2] * x2).exp()
            s = (TH[0] + TH[1] * X1 + TH[2] * x2).exp()
            Hup += mass * arb(H_int(s, TH[3], s0).upper())
            # Gamma: sigma0 crece con x1; tau en la celda >= 3/sigma0(b) >= taus[j] con j el mayor indice tal que taus[j] <= 3/sigma0(b)
            s0b = (B0[0] + B0[1] * b + B0[2] * x2).exp(); s0a = (B0[0] + B0[1] * a + B0[2] * x2).exp()
            tb = float((T / s0b).lower().mid())
            j = bisect.bisect_right(taus, tb) - 1
            check(arb(taus[j]) <= (T / s0b).lower(), "indice de tau")
            pl = PL[j]                                   # cota inferior de min{psi, 0} en la celda (psi creciente en tau), <= 0
            Glo += mass * (s0a.lower() ** (-AL) * pl).lower()   # sigma0^{-alpha} psi >= sigma0(a)^{-alpha} pl (pl <= 0)
        print(f"x2={x2}: H_up={Hup.upper()}, Gamma_lo={Glo.lower()} ({time.time()-t0:.0f} s)", flush=True)
    margin = Glo.lower() - Hup.upper()
    print(f"eps={EPS.mid()} celdas={NC} tau={NT}: H(theta_bar) <= {Hup.upper()}, Gamma_K >= {Glo.lower()}, margen certificado >= {margin}")
    print("CERTIFICADO" if margin > 0 else "NO CERTIFICADO", flush=True)
if __name__ == "__main__":
    run()
