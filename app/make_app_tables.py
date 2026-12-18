# Tablas LaTeX de la aplicacion desde results/mockjurors.json y results/water.json.
import json, numpy as np
mj = json.load(open("results/mockjurors.json")); wa = json.load(open("results/water.json"))
f = lambda v, d=3: "--" if v is None or not np.isfinite(v) else f"{v:.{d}f}"

def est_table(res, labels, fname, caption, label, order):
    L = ["\\begin{table}[ht]\\centering\\small", f"\\caption{{{caption}}}\\label{{{label}}}",
         "\\begin{tabular}{l" + "r" * len(labels) + "}\\toprule", "Estimator & " + " & ".join(labels) + "\\\\\\midrule"]
    g = res["mle"]["face_gamma"] if "face_gamma" in res["mle"] else res["mle"]["gamma"]
    L.append("MLE (face) & -- & " + " & ".join(f(v) for v in g[1:]) + " & $-\\infty$\\\\")
    for nm, tex in order:
        e = res["estimates"][nm]
        L.append(tex + " & " + " & ".join(f(v) for v in e["theta"]) + "\\\\")
        L.append(" & " + " & ".join("(" + f(s) + ")" for s in e["se"]) + "\\\\")
    L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
    open("tables/" + fname, "w").write("\n".join(L) + "\n")

order = [("MDPDE 0.25", "MDPDE$_{0.25}$"), ("MDPDE-T 0.25 c_hat", "MDPDE-T$_{\\hat c}$"),
         ("MDPDE-T 0.5 c_hat", "MDPDE-T$^{(0.5)}_{\\hat c}$"), ("2TML-FS", "2TML-FS")]
est_table(mj, ["Intercept", "Three-option", "Conflict", "Three $\\times$ conflict", "$\\lambda$"], "tab_mj_est.tex",
          "Mock jurors data: estimates of $\\beta$ (scale model for $z=-\\log y$) and $\\lambda$, with sandwich standard errors in parentheses. The MLE lies on the exponential face; its slopes are those of the exponential regression fit. $\\hat c=0.01$ for both truncated estimators.",
          "tab:mjest", order)
est_table(wa, ["Intercept", "mhdi", "region", "log pop", "$\\lambda$"], "tab_water_est.tex",
          "Water data ($n=3457$): estimates and sandwich standard errors (covariates standardized). The MLE lies on the exponential face. $\\hat c=0.01$ with $\\alpha=0.25$ and $\\hat c=0$ with $\\alpha=0.5$, so that MDPDE-T$^{(0.5)}_{\\hat c}$ is MDPDE$_{0.5}$. Standard errors ignore spatial dependence.",
          "tab:waterest", [("MDPDE 0.25", "MDPDE$_{0.25}$"), ("MDPDE-T 0.25 c_hat", "MDPDE-T$_{\\hat c}$"),
                           ("MDPDE 0.5", "MDPDE$_{0.5}$"), ("2TML-FS", "2TML-FS")])
# prueba de banda
L = ["\\begin{table}[ht]\\centering\\small",
     "\\caption{Mock jurors data: band tests for excess mass near $y=1$ ($N$ observed, $\\mathcal E$ expected under the truncated fit at the upper end of the band, $T$ standardized statistic). The Bonferroni-corrected critical value is $z_{0.99}=2.33$ before the continuity and skewness corrections; $^*$: significant after the corrections.}\\label{tab:mjband}",
     "\\begin{tabular}{lrrrrrr}\\toprule", " & \\multicolumn{3}{c}{$\\alpha=0.25$} & \\multicolumn{3}{c}{$\\alpha=0.5$}\\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Band in $z$ & $N$ & $\\mathcal E$ & $T$ & $N$ & $\\mathcal E$ & $T$\\\\\\midrule"]
for r1, r2 in zip(mj["bands"]["0.25"], mj["bands"]["0.5"]):
    L.append(f"$({r1[0]:g},{r1[1]:g}]$ & {int(r1[2])} & {r1[3]:.2f} & {r1[4]:.2f}{'$^*$' if r1[5] else ''} & {int(r2[2])} & {r2[3]:.2f} & {r2[4]:.2f}{'$^*$' if r2[5] else ''}\\\\")
L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
open("tables/tab_mj_band.tex", "w").write("\n".join(L) + "\n")
# cuantiles por celda
q = mj["quantiles"]; cells = ["Two-option, no conflict", "Two-option, conflict", "Three-option, no conflict", "Three-option, conflict"]
rows = [("Empirical", "empirical"), ("Empirical, without $y=0.995$", "empirical_without_ceiling"), ("MLE (face)", "MLE (face)"),
        ("MDPDE-T$_{\\hat c}$", "MDPDE-T 0.25 c_hat"), ("MDPDE-T$^{(0.5)}_{\\hat c}$", "MDPDE-T 0.5 c_hat")]
L = ["\\begin{table}[ht]\\centering\\small",
     "\\caption{Mock jurors data: conditional quantiles of confidence $y$ at $\\tau=0.1,0.5,0.9$ in each cell of the design (cell sizes 26, 26, 27, 25).}\\label{tab:mjq}",
     "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{l" + "ccc" * 4 + "}\\toprule",
     " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{c}}}" for c in cells) + "\\\\",
     "".join(f"\\cmidrule(lr){{{2+3*k}-{4+3*k}}}" for k in range(4)),
     " & " + " & ".join(["0.1 & 0.5 & 0.9"] * 4) + "\\\\\\midrule"]
for tex, key in rows:
    L.append(tex + " & " + " & ".join(f"{v:.2f}" for cq in q[key] for v in cq) + "\\\\")
L += ["\\bottomrule\\end{tabular}}", "\\end{table}"]
open("tables/tab_mj_q.tex", "w").write("\n".join(L) + "\n")
# sensibilidad a alpha
L = ["\\begin{table}[ht]\\centering\\small",
     "\\caption{Mock jurors data: MDPDE-T$_{\\hat c}$ for several values of $\\alpha$ ($\\hat c=0.01$ in every case).}\\label{tab:mjsens}",
     "\\begin{tabular}{lrrrrr}\\toprule", "$\\alpha$ & Intercept & Three-option & Conflict & Three $\\times$ conflict & $\\lambda$\\\\\\midrule"]
for s in mj["sensitivity"]:
    th = s["theta"]
    if th[-1] < -15:
        L.append(f"{s['alpha']:g} & \\multicolumn{{5}}{{c}}{{exponential face}}\\\\")
    else:
        L.append(f"{s['alpha']:g} & " + " & ".join(f(v) for v in th) + "\\\\")
L += ["\\bottomrule\\end{tabular}", "\\end{table}"]
open("tables/tab_mj_sens.tex", "w").write("\n".join(L) + "\n")
print("ok")
