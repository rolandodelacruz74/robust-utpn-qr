# Region lambda >= 0 (a <= 0) en coordenadas (lambda, s = log sigma), con formas cerradas estables.
#   M = sigma^-a m_a(lambda),  m_a = (2pi)^(-a/2) (1+a)^(-1/2) Phi(lambda sqrt(1+a)) / Phi(lambda)^(1+a)
#   I = sigma^-a (2pi)^(-(1+a)/2) Phi(lambda)^-a / Phi(l0) * exp(-(sigma lambda - l0)^2 / (2 (1 + sigma^2/a)))
#       * sqrt(pi/Aq) Phi(mu sqrt(2 Aq)),  Aq = a/(2 sigma^2) + 1/2,  mu = (a lambda/sigma + l0)/(a/sigma^2 + 1)
#   P = (2pi)^(-a/2) sigma^-a Phi(lambda)^-a exp(-a (t/sigma - lambda)^2 / 2)
from flint import arb
import cert as C

al = C.ALPHA; l0 = C.LAM0; T = C.T
TWO_PI = 2 * arb.pi()
SQ2 = arb(2).sqrt()

def Phi(x): return (-x / SQ2).erfc() / 2
def phi(x): return (-(x * x) / 2).exp() / TWO_PI.sqrt()

def H_interval(lam, ls):
    sig = ls.exp()
    PhiL = Phi(lam)
    M = sig ** (-al) * TWO_PI ** (-al / 2) / (1 + al).sqrt() * Phi(lam * (1 + al).sqrt()) / PhiL ** (1 + al)
    Aq = al / (2 * sig * sig) + arb(1) / 2
    mu = (al * lam / sig + l0) / (al / (sig * sig) + 1)
    I = (sig ** (-al) * TWO_PI ** (-(1 + al) / 2) * PhiL ** (-al) / Phi(l0)
         * (-(sig * lam - l0) ** 2 / (2 * (1 + sig * sig / al))).exp() * (arb.pi() / Aq).sqrt() * Phi(mu * (2 * Aq).sqrt()))
    P = TWO_PI ** (-al / 2) * sig ** (-al) * PhiL ** (-al) * (-al * (T / sig - lam) ** 2 / 2).exp()
    return M - C.CI * I - C.CP * P, M, I, P

def tail_bound(lam_lo, sig_lo, L=arb(10)):
    """Cota de -CI*I - CP*P valida para lambda >= lam_lo, sigma >= sig_lo, si t <= sigma (lambda - L)."""
    zc = sig_lo * (lam_lo - L)
    if not (T <= zc):
        return None
    tail = Phi(l0 - zc) / Phi(l0)
    Iub = (2 / sig_lo) ** al * (phi(L) ** al + phi(arb(0)) ** al * tail)
    Pub = (2 * phi(L) / sig_lo) ** al
    return C.CI * Iub + C.CP * Pub

stats = {"tail": 0, "interval": 0, "split": 0, "fail": 0}
failures = []

def certify_lam(boxes, F_up, max_boxes=8_000_000, min_w=1e-10):
    stack = list(boxes); n = 0
    while stack:
        l1, l2, s1, s2 = stack.pop(); n += 1
        if n > max_boxes:
            print("limite"); return False
        L1, L2, S1, S2 = arb(l1), arb(l2), arb(s1), arb(s2)
        tb = tail_bound(L1, S1.exp())
        if tb is not None and tb < -F_up:
            stats["tail"] += 1; continue
        lam = L1.union(L2); ls = S1.union(S2)
        H = H_interval(lam, ls)[0]
        if H > F_up:
            stats["interval"] += 1; continue
        stats["split"] += 1
        if (l2 - l1) < min_w and (s2 - s1) < min_w:
            stats["fail"] += 1; failures.append((l1, l2, s1, s2)); continue
        # dividir la dimension con mayor contribucion aproximada
        if (l2 - l1) >= (s2 - s1):
            m = (l1 + l2) / 2; stack += [(l1, m, s1, s2), (m, l2, s1, s2)]
        else:
            m = (s1 + s2) / 2; stack += [(l1, l2, s1, m), (l1, l2, m, s2)]
        if n % 50000 == 0:
            print(f"  [lambda>=0] cajas {n}, pila {len(stack)}, {stats}", flush=True)
    return stats["fail"] == 0
