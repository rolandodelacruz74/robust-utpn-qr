# 50-digit check of the near-face profile h(v) = inf_r H(r, v) - m_E (Lemma C.2) for the point-mass thresholds of Section C.4 of the Supplementary Material
# and Supplement E, homogeneous model with sigma0 = 1, lambda0 = 0.75. Uses mpmath.
import mpmath as mp
mp.mp.dps = 50
L0 = mp.mpf("0.75")
def logPhi(x): return mp.log(mp.ncdf(x))
def mk(A):
    def mal(l): return mp.e ** (-A / 2 * mp.log(2 * mp.pi) - mp.log(1 + A) / 2 + logPhi(l * mp.sqrt(1 + A)) - (1 + A) * logPhi(l))
    def Hint(ls, lam, e, t):
        s = mp.e ** ls; Aq = A / (2 * s * s) + mp.mpf(1) / 2; B = A * lam / s + L0; C = (A * lam * lam + L0 * L0) / 2
        logc = -A * ls - A / 2 * mp.log(2 * mp.pi) - A * logPhi(lam) - mp.log(2 * mp.pi) / 2 - logPhi(L0)
        I = mp.e ** (logc + mp.log(mp.pi / Aq) / 2 + B * B / (4 * Aq) - C + logPhi(B / mp.sqrt(2 * Aq)))
        fat = mp.e ** (A * (-ls - mp.log(2 * mp.pi) / 2 - (t / s - lam) ** 2 / 2 - logPhi(lam)))
        return mp.e ** (-A * ls) * mal(lam) - (1 + 1 / A) * ((1 - e) * I + e * fat)
    def Hface(r, e, t):
        I = mp.e ** (A * mp.log(r) - A * r * L0 + A * A * r * r / 2 + logPhi(L0 - A * r) - logPhi(L0))
        return r ** A / (1 + A) - (1 + 1 / A) * ((1 - e) * I + e * mp.e ** (A * (mp.log(r) - r * t)))
    return Hint, Hface
def golden(f, a, b, it=120):
    g = (mp.sqrt(5) - 1) / 2; c = b - g * (b - a); d = a + g * (b - a); fc = f(c); fd = f(d)
    for _ in range(it):
        if fc < fd: b, d, fd = d, c, fc; c = b - g * (b - a); fc = f(c)
        else: a, c, fc = c, d, fd; d = a + g * (b - a); fd = f(d)
    return min(fc, fd), (c + d) / 2
def check(A, e, t, vs=("1e-8", "1e-6", "1e-4", "1e-2")):
    Hint, Hface = mk(mp.mpf(A)); e = mp.mpf(e); t = mp.mpf(t)
    F, rf = golden(lambda r: Hface(r, e, t), mp.mpf("0.05"), mp.mpf("2"))
    out = []
    for v in vs:
        v = mp.mpf(v); s = (2 * v) ** mp.mpf(-0.5); ls = mp.log(s)
        h, _ = golden(lambda r: Hint(ls, -r * s, e, t), max(rf - mp.mpf("0.3"), mp.mpf("0.01")), rf + mp.mpf("0.3"), it=100)
        out.append(mp.nstr(h - F, 3))
    return mp.nstr(rf, 6), out
if __name__ == "__main__":
    for A, e, t in [("0.1", "0.0209", "10.42"), ("0.1", "0.0211", "10.42"), ("0.25", "0.0638", "7.57"), ("0.25", "0.064", "7.5"),
                    ("0.25", "0.065", "7.5"), ("0.5", "0.1331", "6.25"), ("0.5", "0.1335", "6.25"), ("1", "0.1115", "0.000001"), ("1", "0.112", "0.000001")]:
        print(f"alpha={A} eps={e} t={t}: r_face={check(A, e, t)[0]}, h(v) for v=1e-8,1e-6,1e-4,1e-2: {check(A, e, t)[1]}")
