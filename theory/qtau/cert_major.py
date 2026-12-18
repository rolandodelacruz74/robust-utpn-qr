# Certificacion (Arb) de la cota superior por ajuste exacto para el inicio Qtau.
# Ley contaminada: G = C en (-inf, b], G = C(b) + (1-eps)(F - F(b)) en (b, inf) mas un atomo lejano,
# con C(v) = F_{lam'}(v - mu'). Es admisible (G - (1-eps)F >= 0) si
#   (i)  c(v) >= (1-eps) f(v) en (-inf, b]   <=>  sup_{0<w<=e^b} D(w) <= -log(1-eps),
#        D(w) = log f - log c = mu' - log Phi(lam0) + log Phi(lam') + (kappa^2-1) w^2/2 + (lam0 - kappa lam') w
#               + (lam'^2 - lam0^2)/2,  kappa = e^{-mu'}  (cuadratica en w = e^v: supremo exacto);
#   (ii) 1 - C(b) >= (1-eps)(1 - F(b));
# y Qtau devuelve (mu', lam') si ademas (iii) C(b) > 1/2 (ajuste exacto en mas de la mitad de los niveles).
import sys, numpy as np
from flint import arb, ctx
from scipy.stats import norm
ctx.prec = 128
def Phi(x): return (-x / arb(2).sqrt()).erfc() / 2
def check(lam0, lp, mu, b, eps):
    L0, LP, MU, Bv, E = arb(lam0), arb(lp), arb(mu), arb(b), arb(eps)
    k = (-MU).exp(); W = Bv.exp()
    const = MU - Phi(L0).log() + Phi(LP).log() + (LP * LP - L0 * L0) / 2
    a2 = (k * k - 1) / 2; a1 = L0 - k * LP
    cands = [arb(0), W]
    if not (a2 >= 0):                  # posible concavidad: se agrega el vertice si puede caer en [0, W]
        wv = -a1 / (2 * a2)
        if not (wv <= 0 or wv >= W): cands.append(wv)
    vals = [const + a2 * w * w + a1 * w for w in cands]
    Dmax = vals[0]
    for z in vals[1:]: Dmax = Dmax.max(z)      # cota superior rigurosa (bolas)
    ok1 = Dmax < -(1 - E).log()
    Cb = (Phi(LP) - Phi(LP - (Bv - MU).exp())) / Phi(LP); SC = 1 - Cb
    SF = Phi(L0 - W) / Phi(L0)
    ok2 = SC >= (1 - E) * SF
    ok3 = Cb > arb(1) / 2
    return ok1 and ok2 and ok3, float(Dmax.upper()), float((-(1 - E).log()).mid()), float(Cb.mid()), float(SC.mid()), float(((1 - E) * SF).mid())

def best_b(lam0, lp, mu, eps):
    for b in np.linspace(-1.5, 1.5, 3001):
        r = check(lam0, lp, mu, b, eps)
        if r[0]: return b, r
    return None, None

if __name__ == "__main__":
    for lam0, lp, mu, eps in [(0.75, -2.3, 1.208, 0.166), (-1.0, -2.3, 0.441, 0.0345), (3.0, -2.3, 2.137, 0.3825)]:
        b, r = best_b(lam0, lp, mu, eps)
        print(f"lam0={lam0} lam'={lp} mu'={mu} eps={eps}: b={b}, certificado={r[0] if r else False}; "
              f"sup log(f/c)={r[1]:.5f} <= {r[2]:.5f}; C(b)={r[3]:.4f}; 1-C(b)={r[4]:.4f} >= {r[5]:.4f}" if r else f"lam0={lam0}: sin b factible")
