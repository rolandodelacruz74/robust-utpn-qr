# Cota inferior acoplada (prototipo en punto flotante) para el tau-escala de curvas malas,
# uniforme en las G = (1-eps)F + eps K admisibles. Caso homogeneo (Delta = 0).
#  m_t(c) = sup_G |{u : |Q_G(u) - c(u)| <= t}|  <=  programa dinamico sobre celdas de F:
#   celda tocada: existe v con G(v) en [L_t(v), U_t(v)];  G crece al menos (1-eps) dF;  masa en el tubo
#   <= 1 - (1-eps) F(celdas no tocadas).
import sys, numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
sys.path.insert(0, '..')
import tml as T
C1, C2, B = 1.548, 6.08, 0.5
def rhoT(t): t = np.minimum(np.abs(t), 1.0); return 1 - (1 - t * t) ** 3
def cdfV(v, lam): return T.G_cdf(v, lam) if np.isscalar(v) else np.array([T.G_cdf(x, lam) for x in v])

class Setup:
    def __init__(self, lam0, eps, N=400, K=800):
        self.lam0, self.eps, self.N, self.K = lam0, eps, N, K
        self.vk = T.v_quant(np.arange(1, N) / N, lam0)            # bordes interiores de celdas
    def tube_m(self, Clo, Chi, t):
        """cota de m_t; Clo, Chi: funciones CDF de las curvas c_lo <= c_hi (Chi <= Clo)."""
        N, K, eps = self.N, self.K, self.eps
        lo = np.concatenate([[-np.inf], self.vk]); hi = np.concatenate([self.vk, [np.inf]])
        Lc = np.array([0.0 if not np.isfinite(a) else Chi(a - t) for a in lo])     # L en el borde inferior
        Uc = np.array([1.0 if not np.isfinite(b) else Clo(b + t) for b in hi])     # U en el borde superior
        INF = 1e9
        cost = np.full(K + 1, INF); cost[0] = 0.0                                  # nivel j/K
        step = (1 - eps) / N
        lev = np.arange(K + 1) / K
        for k in range(N):
            new = np.full(K + 1, INF)
            nl = lev + step
            # no tocada
            j = np.floor(nl * K + 1e-12).astype(int); ok = j <= K
            np.minimum.at(new, j[ok], cost[ok] + 1.0 / N)
            # tocada
            okt = ok & (lev <= Uc[k] + 1e-15)
            nl2 = np.maximum(nl, Lc[k]); j2 = np.floor(nl2 * K + 1e-12).astype(int); ok2 = okt & (j2 <= K)
            np.minimum.at(new, j2[ok2], cost[ok2])
            cost = new
        return 1 - (1 - eps) * cost.min()
    def tau_lo(self, Clo, Chi, tgrid):
        m = np.array([self.tube_m(Clo, Chi, t) for t in tgrid])                    # creciente en t
        m = np.maximum.accumulate(np.minimum(m, 1.0))
        def Erho(sig, c):   # cota inferior de E rho(|r|/(c sig)) = int P(|r|>t) d rho
            r = rhoT(tgrid / (c * sig)); d = np.diff(r)
            return np.sum((1 - m[1:]) * d)   # P(|r|>t) >= 1 - m(t_{k+1}) en [t_k, t_{k+1})
        f = lambda s: Erho(s, C1) - B
        if f(1e-8) < 0: return 0.0, m
        hi = tgrid[-1] / C1
        if f(hi) > 0: return np.inf, m
        s = brentq(f, 1e-8, hi)
        return s * np.sqrt(max(Erho(s, C2), 0)), m

def tau_up_truth(lam0, eps, N=4000):
    ub = np.linspace(eps, 1 - eps, N + 1); w = np.diff(ub)
    a = (ub - eps) / (1 - eps); bq = ub / (1 - eps)
    with np.errstate(divide='ignore'):
        L = np.where(a > 0, T.v_quant(np.clip(a, 1e-300, 1), lam0), -np.inf)
        U = np.where(bq < 1, T.v_quant(np.clip(bq, 0, 1 - 1e-16), lam0), np.inf)
    Q0 = T.v_quant(ub, lam0)
    D = np.maximum(U[1:] - Q0[:-1], Q0[1:] - L[:-1])
    d = np.concatenate([D, [np.inf]]); ww = np.concatenate([w, [2 * eps]])
    f = lambda s: np.sum(ww * rhoT(d / (C1 * s))) - B
    s = brentq(f, 1e-12, 1e6)
    return s * np.sqrt(np.sum(ww * rhoT(d / (C2 * s))))

if __name__ == "__main__":
    lam0 = float(sys.argv[1]); eps = float(sys.argv[2])
    S = Setup(lam0, eps, N=300, K=600)
    tu = tau_up_truth(lam0, eps)
    tgrid = np.concatenate([[0], np.geomspace(1e-3, 20, 40)])
    best = (np.inf,)
    for lp in [-2.3, -3, -5, -10, -25]:
        for mu in np.linspace(-1, 5, 25):
            C = lambda v, lp=lp, mu=mu: T.G_cdf(v - mu, lp)
            tl, m = S.tau_lo(C, C, tgrid)
            if tl < best[0]: best = (tl, lp, mu)
    print(f"lam0={lam0} eps={eps}: tau_up(verdad)={tu:.4f}, min tau_lo(malas, puntos)={best[0]:.4f} en lam={best[1]}, mu={best[2]:.2f}", flush=True)
