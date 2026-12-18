# Genera las tablas LaTeX del estudio de simulacion desde results/*.npz (salida en tables/).
import os, glob
import numpy as np
from summarize import summ, classify
from run_sim import S2_SCEN

os.makedirs("tables", exist_ok=True)
LAB = {"MLE": "MLE", "MDPDE 0.1": "MDPDE$_{0.1}$", "MDPDE 0.25": "MDPDE$_{0.25}$", "MDPDE 0.5": "MDPDE$_{0.5}$",
       "MDPDE-T 0.01": "MDPDE-T$_{0.01}$", "MDPDE-T c_hat": "MDPDE-T$_{\\hat c}$", "2TML-FS": "2TML-FS",
       "MDPDE-T 0.5 c_hat": "MDPDE-T$_{\\hat c}^{(0.5)}$"}
SC_TEX = {"0": "No contamination", "1": "2\\% at $z=0.001$", "2": "5\\% at $z=0.001$", "3": "10\\% at $z=0.001$",
          "4": "5\\% $\\sim U(0,0.02)$", "5": "2\\% at $z=3$", "6": "5\\% at $z=3$", "7": "10\\% at $z=3$",
          "8": "5\\% at $z=0.001$ + 5\\% at $z=3$"}

def f(v, d=3):
    return "--" if not np.isfinite(v) else f"{v:.{d}f}"

def s2_table(scens, ests, fname, caption, label, prefix="S2"):
    L = ["\\begin{table}[ht]\\centering\\small", f"\\caption{{{caption}}}\\label{{{label}}}",
         "\\begin{tabular}{lrrrrrrrrr}\\toprule",
         " & Face & \\multicolumn{2}{c}{$\\lambda$} & slope $x_1$ & \\multicolumn{2}{c}{Coverage} & \\multicolumn{3}{c}{RMSE $Q_\\tau$ ($\\times100$)}\\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}",
         "Estimator & fits & Bias & RMSE & RMSE & $\\lambda$ & $x_1$ & $\\tau=0.1$ & $0.5$ & $0.9$\\\\\\midrule"]
    for k, sc in enumerate(scens):
        d, rows, CH = summ(f"results/{prefix}_sc{sc}.npz")
        xf = f"results/X_{prefix}_sc{sc}.npz"
        if os.path.exists(xf) and "MDPDE-T 0.5 c_hat" in ests:
            rows = rows + summ(xf)[1]
        if k: L.append("\\midrule")
        L.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{SC_TEX[sc]}}}}}\\\\")
        Rd = {r["est"]: r for r in rows}
        for e in ests:
            if e not in Rd: continue
            r = Rd[e]
            if r['face'] + r['fail'] >= 0.1 * int(d['R']):   # cara + divergentes (2TML-FS)
                st = "-- & -- & -- & -- & --"
            else:
                st = f"{f(r['bias'][3])} & {f(r['rmse'][3])} & {f(r['rmse'][1])} & {f(r['cov'][3],2)} & {f(r['cov'][1],2)}"
            L.append(f"{LAB[r['est']]} & {r['face']} & " + st + f" & {f(r['q'][0],2)} & {f(r['q'][1],2)} & {f(r['q'][2],2)}\\\\")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    open(f"tables/{fname}", "w").write("\n".join(L) + "\n")

def chat_table_m1(fname):
    grid = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04]
    L = ["\\begin{table}[ht]\\centering\\small",
         "\\caption{Selected truncation point $\\hat c$ with $\\lambda_0=-1$ (number of replicates out of 1000), $n=500$, $\\alpha=0.25$; first row: uncontaminated model (S1).}\\label{tab:chatm1}",
         "\\begin{tabular}{l" + "r" * len(grid) + "}\\toprule",
         "Scenario & " + " & ".join(("$0$" if g == 0 else f"${g:g}$") for g in grid) + "\\\\\\midrule"]
    files = [("0", "results/S1_lam-1_n500.npz")] + [(sc, f"results/S2m_sc{sc}.npz") for sc in list(S2_SCEN)[1:]]
    for sc, p in files:
        CH = np.load(p)["CH"]
        L.append(SC_TEX[sc] + " & " + " & ".join(str(int(np.sum(np.isclose(CH, g)))) for g in grid) + "\\\\")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    open(f"tables/{fname}", "w").write("\n".join(L) + "\n")

def chat_table(fname):
    grid = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04]
    L = ["\\begin{table}[ht]\\centering\\small",
         "\\caption{Selected truncation point $\\hat c$ (number of replicates out of 1000), $n=500$, $\\lambda_0=0.75$, $\\alpha=0.25$, Bonferroni level $0.05$ over five bands.}\\label{tab:chat}",
         "\\begin{tabular}{l" + "r" * len(grid) + "}\\toprule",
         "Scenario & " + " & ".join(("$0$" if g == 0 else f"${g:g}$") for g in grid) + "\\\\\\midrule"]
    for sc in S2_SCEN:
        CH = np.load(f"results/S2_sc{sc}.npz")["CH"]
        L.append(SC_TEX[sc] + " & " + " & ".join(str(int(np.sum(np.isclose(CH, g)))) for g in grid) + "\\\\")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    open(f"tables/{fname}", "w").write("\n".join(L) + "\n")

def s1_table(fname):
    """Bajo el modelo: ajustes en la cara, eficiencia relativa al MLE (MSE_MLE/MSE) de la pendiente de x y de lambda,
    y cobertura sandwich de x y lambda."""
    ests = ["MLE", "MDPDE 0.1", "MDPDE 0.25", "MDPDE 0.5", "MDPDE-T c_hat", "2TML-FS"]
    L = ["\\begin{table}[ht]\\centering\\small",
         "\\caption{Uncontaminated model. Efficiency relative to the MLE, $\\mathrm{MSE}_{\\rm MLE}/\\mathrm{MSE}$, for the slope of $x_1$ and for $\\lambda$, computed over the replicates in which both the MLE and the estimator are off the face and not divergent, and coverage of nominal 95\\% sandwich intervals; 1000 replicates. Face: number of fits with $-60\\le\\hat\\lambda<-15$ (MLE / MDPDE$_{0.25}$ / 2TML-FS); Div.: 2TML-FS fits that failed numerically or gave $\\hat\\lambda$ outside $[-60,10]$, excluded from its efficiencies and coverage.}\\label{tab:model}",
         "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{rrrr" + "rr" * 5 + "rr}\\toprule",
         " & & & & \\multicolumn{10}{c}{Efficiency, slope $x_1$ / $\\lambda$} & \\multicolumn{2}{c}{Coverage $x_1$ / $\\lambda$}\\\\",
         "\\cmidrule(lr){5-14}\\cmidrule(lr){15-16}",
         "$\\lambda_0$ & $n$ & Face & Div. & \\multicolumn{2}{c}{MDPDE$_{0.1}$} & \\multicolumn{2}{c}{MDPDE$_{0.25}$} & \\multicolumn{2}{c}{MDPDE$_{0.5}$} & \\multicolumn{2}{c}{MDPDE-T$_{\\hat c}$} & \\multicolumn{2}{c}{2TML-FS} & MLE & 2TML-FS\\\\\\midrule"]
    for lam in [-1, 0.75, 3]:
        for n in [100, 250, 500, 1000]:
            p = f"results/S1_lam{lam:g}_n{n}.npz"
            if not os.path.exists(p): continue
            d, rows, CH = summ(p); R = {r["est"]: r for r in rows}
            TH, th0 = d["TH"], d["th0"]; names = list(d["ests"]); im = names.index("MLE")
            _, _, inn_m = classify(TH[:, im]); cells = []
            for e in ests[1:]:
                ie = names.index(e); _, _, inn_e = classify(TH[:, ie]); cm = inn_m & inn_e   # replicas comunes
                for j in (1, 3):
                    mse_m = np.mean((TH[cm, im, j] - th0[j]) ** 2); mse_e = np.mean((TH[cm, ie, j] - th0[j]) ** 2)
                    cells.append(f(mse_m / mse_e, 2))
            cov = [f"{f(R['MLE']['cov'][1],2)}/{f(R['MLE']['cov'][3],2)}", f"{f(R['2TML-FS']['cov'][1],2)}/{f(R['2TML-FS']['cov'][3],2)}"]
            div = int(np.sum(~classify(d["TH"][:, 6])[0]))
            L.append(f"{lam:g} & {n} & {R['MLE']['face']}/{R['MDPDE 0.25']['face']}/{R['2TML-FS']['face']} & {div} & " + " & ".join(cells) + " & " + " & ".join(cov) + "\\\\")
        if lam != 3: L.append("\\midrule")
    L += ["\\bottomrule\\end{tabular}}", "\\end{table}"]
    open(f"tables/{fname}", "w").write("\n".join(L).replace("\\midrule\n\\bottomrule", "\\bottomrule") + "\n")

def s3_table(fname):
    from run_breakdown import FRAC, EPS_U, EPS_L
    L = ["\\begin{table}[ht]\\centering\\small",
         "\\caption{Fraction of fits at the exponential face ($\\hat\\lambda<-15$) under scale-equivariant point-mass contamination $z=t^*\\sigma_0(x)$ at the worst location $t^*$, with $\\lceil f\\,\\varepsilon_U(\\alpha)\\,n\\rceil$ contaminated observations, so that the realized fraction is at least $f\\,\\varepsilon_U$; $\\lambda_0=0.75$; $(\\varepsilon_U,t^*)$ are the certified pairs. MDPDE$_\\alpha$ / MLE / 2TML-FS. Replicates: 200 ($n=500$), 100 ($n=2000$). For 2TML-FS the fraction includes numerical failures and steps that diverge below $-60$.}\\label{tab:bd}",
         "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lrrr" + "r" * len(FRAC) + "}\\toprule",
         "$\\alpha$ & $\\varepsilon_L$ & $\\varepsilon_U$ & $n$ & " + " & ".join(f"$f={v:g}$" for v in FRAC) + "\\\\\\midrule"]
    for al in [0.1, 0.25, 0.5, 1.0]:
        for n in [500, 2000]:
            p = f"results/S3_a{al:g}_n{n}.npz"
            if not os.path.exists(p): continue
            d = np.load(p); cells = []
            for v in FRAC:
                LAM = d[f"f{v}"]; fr = ((LAM < -15) | ~np.isfinite(LAM)).mean(axis=0)
                cells.append(f"{fr[0]:.2f}/{fr[1]:.2f}/{fr[2]:.2f}")
            L.append(f"{al:g} & {EPS_L[al]:g} & {EPS_U[al]:g} & {n} & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule\\end{tabular}}", "\\end{table}"]
    open(f"tables/{fname}", "w").write("\n".join(L) + "\n")

def s2_alpha_table(fname):
    ests = ["MDPDE 0.1", "MDPDE 0.5"]
    s2_table(list(S2_SCEN)[1:], ests, fname,
             "Contamination scenarios ($n=500$, $\\lambda_0=0.75$, 1000 replicates): MDPDE with $\\alpha=0.1$ and $\\alpha=0.5$. Columns as in Table~\\ref{tab:near1}.",
             "tab:alpha")

if __name__ == "__main__":
    main = ["MLE", "MDPDE 0.25", "MDPDE-T 0.01", "MDPDE-T c_hat", "MDPDE-T 0.5 c_hat", "2TML-FS"]
    cap = ("Contamination {what} ($n=500$, $\\lambda_0=0.75$, 1000 replicates). Face: fits with $\\hat\\lambda<-15$. "
           "Bias, RMSE and coverage (nominal 95\\%, sandwich) over fits off the face, shown only when fewer than 10\\% of the fits are on the face or divergent; "
           "RMSE of the conditional quantiles of $y$ averaged over 42 reference covariate values, over all fits including those on the face.")
    s2_table(["1", "2", "3", "4"], main, "tab_near1.tex", cap.format(what="near $y=1$"), "tab:near1")
    s2_table(["5", "6", "7", "8"], main, "tab_tail.tex", cap.format(what="in the lower tail of $y$ and combined"), "tab:tail")
    chat_table("tab_chat.tex")
    if len(glob.glob("results/S2m_sc*.npz")) == 8:
        capm = ("Contamination with $\\lambda_0=-1$ ($n=500$, 1000 replicates), {what}. Columns and rules as in Table~\\ref{{tab:near1}}; "
                "for 2TML-FS, divergent fits are excluded from all columns (counts in the text) and count towards the 10\\% suppression rule.")
        s2_table(["1", "2", "3", "4"], main, "tab_m1_near1.tex", capm.format(what="near $y=1$"), "tab:m1near1", prefix="S2m")
        s2_table(["5", "6", "7", "8"], main, "tab_m1_tail.tex", capm.format(what="in the lower tail of $y$ and combined"), "tab:m1tail", prefix="S2m")
        chat_table_m1("tab_chat_m1.tex")
    s2_alpha_table("tab_alpha.tex")
    s1_table("tab_model.tex")
    if glob.glob("results/S3_*.npz"):
        s3_table("tab_bd.tex")
