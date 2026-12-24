"""Builds the figures, tables and 34 number macros from corrected Version 10 runs.

Adapted from v8/make_figures.py: every quantity that used the Version 8 design (beta_cf, G_cf, the second-order
prediction, opt_plan) now uses the Version 9 design (design_v9, guarded PI-calibrated surrogate, policy_term=False) and its
prediction. Grid simulations, static references, demand-limited and perfect-information values are the stored
Version 8 test values, rerun with the corrected engine on the same seeds.

Usage: python3 make_figures_v9.py   (paths are fixed below)
Inputs : v8/results_v8/results.json, v8/supplementary_v8.json, v9eval/main_v9.json, v9eval/supp_v9.json,
         v9eval/curves_v9.json
Outputs: v9eval/figures_v9.tex (blocks %%BLOCK name), v9eval/claim_macros_v9.tex, v9eval/summary_v9.json
The proposed policy is 'util' (expected-success allocation); 'bayes' at beta = 0 is the proportional no-sensing reference.
"""
import json
import math
import os
import sys

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
RES = os.environ.get('ISAC_RES', os.path.join(ROOT, 'results'))
GEN = os.environ.get('ISAC_GEN', os.path.join(ROOT, 'generated'))
sys.path.insert(0, SRC)
from isac_ra_sim import closed_form_homog, lr_alloc, vp_exact, budget  # noqa: E402

R = json.load(open(os.path.join(RES, 'results_v8', 'results.json')))
SUP8 = json.load(open(os.path.join(RES, 'supplementary_v8.json')))['results']
M9 = json.load(open(os.path.join(RES, 'main_v9.json')))
SUP9 = json.load(open(os.path.join(RES, 'supp_v9.json')))['results']
CURVES = json.load(open(os.path.join(RES, 'curves_v9.json')))['results']
OUT_TEX = os.path.join(GEN, 'figures_v9.tex')
OUT_SUM = os.path.join(GEN, 'summary_v9.json')
OUT_MAC = os.path.join(GEN, 'claim_macros_v9.tex')
P = R["params"]
C, NT, KAPPA0 = P["C"], P["n_test"], P["kappa0"]
GRID = P["beta_grid"]
cases = R["cases"]
R9 = {(r['sid'], r['cid']): r for r in M9['cases']}
assert len(R9) == len(cases) == 98
assert R.get("version") == M9.get("version") == 10, "Regenerate corrected Version 10 results first"
summary = {"numerical_revision": 10, "source_provenance": M9["provenance"]}
PR = "util"  # proposed allocation
macros = {}


def get(sweep, **kw):
    out = []
    for c in cases:
        if c["sweep"] != sweep:
            continue
        ok = True
        for k, v in kw.items():
            if k == "Lam":
                ok &= abs(c["Lam"] - v) < 1e-6
            elif k == "J":
                ok &= c["J"] == v
            else:
                ok &= abs(c.get(k, 0) - v) < 1e-9
        if ok:
            out.append(c)
    return sorted(out, key=lambda c: c["J"])


def T(c, s, b):
    """Stored Version 8 test mean (grid fractions, static references, oracles)."""
    return c["test"].get(f"{s}|{float(b)}")


def Tr(c, s, b):
    return c["train"].get(f"{s}|{float(b)}")


def betas_of(c, s, where="train"):
    return sorted(float(k.split("|")[1]) for k in c[where] if k.startswith(s + "|"))


def saa_beta(c, s=PR):
    return max(betas_of(c, s), key=lambda b: Tr(c, s, b))


def ci(c, s, b):
    sd = c["diff_sd"].get(f"{s}|{float(b)}")
    return 1.96 * sd / math.sqrt(NT)


def S0(c):
    return T(c, "bayes", 0.0)


def r9(c):
    return R9[(c["sid"], c["cid"])]


def b9(c):
    """Version 9 common-band probe fraction as simulated, J*K/kappa0 (0 = skip)."""
    return r9(c)["beta_v9"]


def T9(c, s, b=None):
    """Version 9 run test mean on the same frames (default: at the Version 9 design fraction)."""
    b = b9(c) if b is None else b
    return r9(c)["test"].get(f"{s}|{float(b)}")


def ci9(c, s, b=None):
    b = b9(c) if b is None else b
    return 1.96 * r9(c)["diff_sd"][f"{s}|{float(b)}"] / math.sqrt(NT)


def pred9(c):
    """Version 9 surrogate net gain of the simulated common-band plan (design's G_pred unless the data budget of
    J*K/kappa0 differs from the design budget, in which case the surrogate is evaluated at the simulated plan)."""
    d = r9(c)["design"]
    return float(d["G_pred_at_sim"]) if d["sense"] else 0.0


def hwT(c, s, b):
    """Unpaired 95% half-width of a stored Version 8 test mean."""
    return 1.96 * c["test_sd"][f"{s}|{float(b)}"] / math.sqrt(NT)


def hwT9(c, s, b=None):
    """Unpaired 95% half-width of a Version 9 test mean."""
    b = b9(c) if b is None else b
    return 1.96 * r9(c)["test_sd"][f"{s}|{float(b)}"] / math.sqrt(NT)


def pred_hw(c, which="design"):
    """Monte Carlo 95% half-width of the Version 9 prediction: the surrogate is I~ - R with R exact and
    I~ = Gamma(Q) x (plan-dependent factor), so hw = 1.96 SE(Gamma) I~/Gamma at the selected budget."""
    d = r9(c)[which]
    if not d["sense"]:
        return 0.0
    w = next(x for x in d["window"] if x["Q"] == d["Q"])
    lam = np.asarray(c["lam"], float)
    m, rn = c["model"], c.get("r_nb", 5.0)
    R_ = vp_exact(lam, C, m, rn) - vp_exact(lam, d["Q"], m, rn)
    return float(1.96 * w["Gamma_mc_se"] * (d["G_pred"] + R_) / w["Gamma_mc"])


def fmt(x, d=2):
    return f"{x:.{d}f}"


def fmt_upper(x, d=2):
    """Round a reported upper bound upward, rather than rounding it below the data."""
    scale = 10 ** d
    return f"{math.ceil(float(x) * scale - 1e-12) / scale:.{d}f}"


def coords(pairs):
    return " ".join(f"({x:.4g},{y:.4g})" for x, y in pairs)


def coords_e(triples):
    """Coordinates with explicit symmetric y error bars (95% half-widths)."""
    return " ".join(f"({x:.4g},{y:.4g}) +- (0,{e:.3g})" for x, y, e in triples)


EB = r"error bars/.cd,y dir=both,y explicit,error bar style={line width=0.5pt},error mark options={rotate=90,mark size=1.3pt,line width=0.5pt}"


def tuned_fixed(cs, s=PR):
    bs = [b for b in GRID if b > 0]
    tot = {b: sum(Tr(c, s, b) for c in cs if Tr(c, s, b) is not None) for b in bs}
    return max(tot, key=tot.get)


# sanity: the Version 9 runs reproduce the stored Version 8 values on the same frames
repro_fail = [(k, kk) for k, r in R9.items() for kk, v in r["repro"].items() if "equal" in v and not v["equal"]]
assert not repro_fail, repro_fail
summary["repro_checks"] = sum(1 for r in R9.values() for v in r["repro"].values() if "equal" in v)

tex = []
add = tex.append
cl108 = {c["J"]: c for c in get("clusters", Lam=108)}
cl216 = {c["J"]: c for c in get("clusters", Lam=216)}
curve = {r["J"]: r["rows"] for r in CURVES if r["kind"] == "fbeta"}

# ------------------------------------------------------------------ Fig: throughput and decomposition versus beta
add("%%BLOCK fbeta")
sel = [3, 12, 54, 108]
colors = {3: "cS", 12: "cH", 54: "cP", 108: "cT"}
marks = {3: "square*", 12: "triangle*", 54: "*", 108: "diamond*"}
add(r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.7cm},width=0.47\textwidth,height=6.0cm,
 xmode=log,xmin=0.001,xmax=0.5,xlabel={Probe fraction $\beta$},grid=major,grid style={gray!15},
 tick label style={font=\scriptsize},label style={font=\scriptsize},title style={font=\small}]""")
add(r"""\nextgroupplot[title={(a) Throughput},ylabel={Throughput (packets/frame)},ymin=30,ymax=92,
 legend style={font=\scriptsize,at={(0.02,0.02)},anchor=south west,draw=none,fill=white,fill opacity=0.85,text opacity=1},legend cell align=left]""")
fb_hw = []
for J in sel:
    c = cl108[J]
    pts = [(b, T(c, PR, b), hwT(c, PR, b)) for b in betas_of(c, PR, "test") if b > 0 and b in GRID]
    fb_hw += [p[2] for p in pts]
    add(rf"\addplot[{colors[J]},only marks,mark={marks[J]},mark size=1.6pt,{EB}] coordinates {{{coords_e(pts)}}};")
    add(rf"\addlegendentry{{$J={J}$, $\lambda={108/J:.3g}$}}")
fb_pred_hw = max(r["hw"] for J in sel for r in curve[J])
for J in sel:
    c = cl108[J]
    f0 = S0(c)
    add(rf"\addplot[{colors[J]},thick,forget plot] coordinates {{{coords([(r['beta'], f0 + r['G']) for r in curve[J]])}}};")
    add(rf"\addplot[{colors[J]},densely dashed,forget plot] coordinates {{(0.001,{f0:.4f}) (0.5,{f0:.4f})}};")
c = cl108[108]
lam = np.array(c["lam"])
bgrid = [b for b in betas_of(c, PR, "test") if b > 0 and b in GRID]
vpq = {b: vp_exact(lam, budget(b, C, c["delta"], c["kappa0"])) for b in bgrid}
I_u = [(b, T(c, PR, b) - vpq[b], hwT(c, PR, b)) for b in bgrid]
I_b = [(b, T(c, "bayes", b) - vpq[b], hwT(c, "bayes", b)) for b in bgrid]
fb_hw += [p[2] for p in I_u + I_b]
add(r"""\nextgroupplot[title={(b) Value and cost of sensing, $J=108$},ylabel={Packets/frame},ymin=0,ymax=42,
 legend style={font=\scriptsize,at={(0.02,0.98)},anchor=north west,draw=none,fill=white,fill opacity=0.85,text opacity=1},legend cell align=left]""")
add(rf"\addplot[cP,only marks,mark=*,mark size=1.6pt,{EB}] coordinates {{{coords_e(I_u)}}};\addlegendentry{{same-budget gain $I$, expected-success alloc.}}")
add(rf"\addplot[cP,only marks,mark=o,mark size=1.7pt,{EB}] coordinates {{{coords_e(I_b)}}};\addlegendentry{{same-budget gain $I$, proportional alloc.}}")
add(rf"\addplot[cP,thick] coordinates {{{coords([(r['beta'], r['I']) for r in curve[108]])}}};\addlegendentry{{surrogate $\widetilde I$ of \eqref{{eq:surrogate}}}}")
add(rf"\addplot[cS,thick,densely dashed] coordinates {{{coords([(r['beta'], r['R']) for r in curve[108]])}}};\addlegendentry{{overhead $R(\beta)$}}")
add(rf"\addplot[black,densely dotted] coordinates {{({b9(c):.4f},0) ({b9(c):.4f},42)}};")
add(r"""\end{groupplot}
\end{tikzpicture}
\caption{(a) Throughput versus probe fraction for total mean load $\Lambda=108$ split equally over $J$ clusters. Markers: simulation of the proposed allocation ($2\times10^4$ test frames); error bars are 95\% intervals, at most """ + fmt_upper(max(fb_hw)) + r""" packets/frame in both panels and smaller than the markers. Solid lines: no-sensing throughput plus the surrogate net gain $\widetilde G$ of \eqref{eq:surrogate} for the equal integer plan $K_j=\lfloor\kappa_0\beta/J\rfloor$, with the exact overhead $R(\beta)$; the Monte Carlo 95\% half-width of the surrogate is at most """ + fmt_upper(fb_pred_hw) + r""". Dashed lines: no sensing. (b) Decomposition \eqref{eq:decomp} for $J=108$: simulated same-budget gain for the two allocations, the surrogate same-budget gain $\widetilde I$, and the exact overhead; the dotted line marks the designed probe fraction.}
\label{fig:fbeta}
\end{figure*}""")
summary["ci_fbeta"] = dict(max_marker_hw=max(fb_hw), max_surrogate_hw=fb_pred_hw)
summary["decomposition_108"] = dict(I_util=I_u, I_prop=I_b, beta_v9=b9(c),
                                    surrogate=[(r['beta'], r['I'], r['R'], r['G']) for r in curve[108]])

# ------------------------------------------------------------------ Fig: clusters
add("%%BLOCK clusters")
cl = {L: get("clusters", Lam=L) for L in (108, 216)}
bfix = tuned_fixed(cl[108] + cl[216])
summary["tuned_fixed_beta_clusters"] = bfix
panels = []
for L in (108, 216):
    rows = []
    for c in cl[L]:
        bz = saa_beta(c, "zhao")
        rows.append(dict(J=c["J"], cf=T9(c, PR), prop=T9(c, "bayes"), saa=T(c, PR, saa_beta(c)),
                         skip=S0(c), fix=T(c, PR, bfix), half=T(c, PR, 0.5), zhao=T(c, "zhao", bz), zhao_b=bz,
                         oracle=T(c, "oracle_util", 0.0), oracle_prop=T(c, "oracle", 0.0),
                         raw=T9(c, "raw"), bcf=b9(c), bsaa=saa_beta(c), ci_cf=ci9(c, PR),
                         static_opt=c["static_exact"]["integer_prior"]["throughput"],
                         gain_vs_static_opt=r9(c)["proposed_comparisons"]["integer_prior"],
                         pred=pred9(c), pred_hw=pred_hw(c), v8_cf=T(c, PR, c["beta_cf"]), v8_bcf=c["beta_cf"],
                         gain=r9(c)["gain_v9"],
                         hw=dict(oracle=hwT(c, "oracle_util", 0.0), cf=hwT9(c, PR), prop=hwT9(c, "bayes"),
                                 fix=hwT(c, PR, bfix), skip=hwT(c, "bayes", 0.0), zhao=hwT(c, "zhao", bz),
                                 half=hwT(c, PR, 0.5), oracle_prop=hwT(c, "oracle", 0.0), saa=hwT(c, PR, saa_beta(c)))))
    panels.append((L, rows))
    summary[f"clusters_{L}"] = rows
add(r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.6cm},width=0.47\textwidth,height=6.0cm,
 xmode=log,xmin=1.8,xmax=120,xtick={2,3,6,12,27,54,108},xticklabels={2,3,6,12,27,54,108},
 xlabel={Number of clusters $J$},grid=major,grid style={gray!15},
 tick label style={font=\scriptsize},label style={font=\scriptsize},title style={font=\small}]""")
for k, (L, rows) in enumerate(panels):
    opts = r",ylabel={Throughput (packets/frame)},legend to name=clusterslegend,legend columns=3,legend style={font=\scriptsize,draw=none,/tikz/every even column/.append style={column sep=1.2em}},legend cell align=left" if k == 0 else ""
    ylim = ",ymin=30,ymax=96" if L == 108 else ",ymin=60,ymax=118"
    add(rf"\nextgroupplot[title={{Total mean load $\Lambda={L}$}}{ylim}{opts}]")

    def ser(key, style, name, leg):
        add(rf"\addplot[{style},{EB}] coordinates {{{coords_e([(r['J'], r[key], r['hw'][key]) for r in rows])}}};")
        if leg:
            add(rf"\addlegendentry{{{name}}}")
    leg = k == 0
    ser("oracle", "cO,densely dotted,thick,mark=none", "Perfect information, no overhead", leg)
    ser("cf", "cP,thick,mark=*,mark size=1.5pt", "Proposed design", leg)
    ser("prop", "cP,densely dashed,mark=o,mark size=1.5pt", "Same plan, proportional allocation", leg)
    ser("fix", "cT,mark=triangle*,mark size=1.5pt", rf"Tuned fixed $\beta={bfix:g}$", leg)
    ser("skip", "cS,densely dashed,thick,mark=square*,mark size=1.3pt", "No sensing", leg)
    ser("zhao", "cZ,mark=diamond*,mark size=1.6pt", r"Demand-limited \cite{Zhao2023ISAC}, tuned $\beta$", leg)
    ser("half", "cH,mark=x,mark size=1.8pt", r"Half-frame probing, $\beta=0.5$", leg)
add(r"""\end{groupplot}
\end{tikzpicture}
\par\smallskip
\pgfplotslegendfromname{clusterslegend}
\par
\caption{Throughput versus the number of clusters at fixed total mean load ($\kappa_0=21\,000$, $\rho=0$~dB, $\delta=0.05$). Every sensing scheme pays the probe and control time; the no-sensing allocation uses the whole frame. Half-frame probing at $\Lambda=216$ lies below the plotted range. Error bars: 95\% intervals of the throughput, at most """ + fmt_upper(max(v for _, rows in panels for r in rows for k, v in r["hw"].items() if k in ("oracle", "cf", "prop", "fix", "skip", "zhao", "half"))) + r""" packets/frame; paired 95\% intervals of the gains of the proposed design are at most """ + fmt_upper(max(r["ci_cf"] for _, rows in panels for r in rows)) + r""" packets/frame.}
\label{fig:clusters}
\end{figure*}""")

# ------------------------------------------------------------------ Table: design rule versus simulation
add("%%BLOCK theory")
SEL = {108: (3, 9, 12, 18, 27, 36, 54, 108), 216: (6, 18, 27, 36, 54, 108)}
theory_rows = []
trows = []


def theory_row(L, c):
    sk = S0(c)
    bsa = saa_beta(c)
    bv = b9(c)
    sense = bv > 0
    g = T9(c, PR) - sk
    gp = T9(c, "bayes") - sk
    gs = T(c, PR, bsa) - sk
    bcf = f"{bv:.3f}" if sense else "skip"
    bsim = f"{bsa:.3f}" if bsa > 0 else "skip"
    e_g = rf"${g:+.2f}\pm{ci9(c, PR):.2f}$" if sense else "0"
    e_p = rf"${gp:+.2f}\pm{ci9(c, 'bayes'):.2f}$" if sense else "0"
    pred = pred9(c)
    phw = pred_hw(c)
    bound = min(c["Lam"], budget(bv, C, c["delta"], c["kappa0"])) if sense else None
    dagger = bool(sense and sk + pred > bound)
    dag = r"^\dagger" if dagger else ""
    e_pr = rf"${pred:+.2f}{dag}\pm{phw:.2f}$" if sense else "skip"
    e_s = rf"${gs:+.2f}\pm{ci(c, PR, bsa):.2f}$" if bsa > 0 else "0"
    trows.append(rf"{L} & {c['J']} & {L / c['J']:.3g} & {bcf} & {bsim} & {sk:.2f} & {e_g} & {e_p} & {e_pr} & {e_s}\\")
    theory_rows.append(dict(Lam=L, J=c["J"], bv=bv, bsaa=bsa, skip=sk, skip_hw=hwT(c, "bayes", 0.0), g=g,
                            g_ci=ci9(c, PR) if sense else 0.0, gp=gp, gp_ci=ci9(c, "bayes") if sense else 0.0,
                            pred=pred, pred_hw=phw, gsaa=gs, gsaa_ci=ci(c, PR, bsa) if bsa > 0 else 0.0,
                            dagger=dagger, v8_bcf=c["beta_cf"], v8_g=T(c, PR, c["beta_cf"]) - sk,
                            K=(r9(c)["design"]["K"][0] if sense else 0), Q=r9(c)["design"]["Q_sim"]))


for L, src in ((108, cl108), (216, cl216)):
    for J in SEL[L]:
        theory_row(L, src[J])
    if L == 108:
        for c in sorted(get("sparse"), key=lambda c: c["J"]):
            theory_row(108, c)
        trows.append(r"\midrule")
any_dagger = any(r["dagger"] for r in theory_rows)
add(r"""\begin{table*}[t]
\centering
\caption{Design rule versus simulation ($\kappa_0=21\,000$, $\rho=0$~dB, $\delta=0.05$). $\beta^{\mathrm v}$: probe fraction $J\lfloor S(Q^\star)/J\rfloor/\kappa_0$ of the common-band design of Proposition~\ref{prop:design}; $\beta_{\mathrm{sim}}$: best grid fraction on training frames for the proposed allocation. Gains over no sensing in packets/frame, with paired 95\% intervals; the no-sensing throughputs have 95\% half-widths of at most """ + fmt_upper(max(r["skip_hw"] for r in theory_rows)) + r""". Predicted: surrogate net gain $\widetilde G$ of \eqref{eq:surrogate} at the design plan, with the exact overhead $R(\beta)$ and the pointwise paired Monte Carlo standard-error half-width $1.96\,\mathrm{SE}$ of the calibration ($10^4$ prior draws), evaluated at the selected budget; it excludes surrogate error and selection uncertainty.""" + (r""" $^\dagger$ marks a predicted throughput above $Q_\beta$.""" if any_dagger else "") + r"""}
\label{tab:theory}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}rrrrrrrrrr@{}}
\toprule
 & & & & & & \multicolumn{3}{c}{Gain at $\beta^{\mathrm v}$} & Gain at $\beta_{\mathrm{sim}}$\\
\cmidrule(lr){7-9}\cmidrule(lr){10-10}
$\Lambda$ & $J$ & $\lambda$ & $\beta^{\mathrm v}$ & $\beta_{\mathrm{sim}}$ & No sensing & Proposed & Proportional & Predicted & Proposed\\
\midrule""")
tex.extend(trows)
add(r"""\bottomrule
\end{tabular}
\end{table*}""")
summary["theory_rows"] = theory_rows

# ------------------------------------------------------------------ Fig: beta vs lambda for SNR
add("%%BLOCK snr")
snr = {}
for rdb in (-5.0, 0.0, 5.0):
    snr[rdb] = get("clusters", Lam=108) if rdb == 0 else get("snr", Lam=108, rho_db=rdb)
add(r"""\begin{figure}[pos=t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\columnwidth,height=5.8cm,xmode=log,xmin=0.9,xmax=60,ymin=-0.005,ymax=0.2,scaled y ticks=false,yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2},
 xtick={1,2,4,9,18,36,54},xticklabels={1,2,4,9,18,36,54},
 xlabel={Mean active devices per cluster $\lambda=108/J$},ylabel={Probe fraction},grid=major,grid style={gray!15},
 tick label style={font=\scriptsize},label style={font=\scriptsize},
 legend style={font=\scriptsize,at={(0.98,0.98)},anchor=north east,draw=none,fill=white,fill opacity=0.85,text opacity=1},legend cell align=left]""")
sc = {-5.0: ("cS", "square*"), 0.0: ("cP", "*"), 5.0: ("cT", "triangle*")}
summary["snr"] = {}
summary["snr_design_curve"] = {}
for rdb, src in snr.items():
    col, mk = sc[rdb]
    pts = [(108 / c["J"], saa_beta(c)) for c in src]
    crv = sorted((r for r in CURVES if r["kind"] == "snr" and r["rdb"] == rdb), key=lambda r: r["lam"])
    line = [(r["lam"], r["beta"]) for r in crv]
    add(rf"\addplot[{col},only marks,mark={mk},mark size=1.7pt] coordinates {{{coords(pts)}}};")
    add(rf"\addlegendentry{{simulation, $\rho={rdb:g}$~dB}}")
    add(rf"\addplot[{col},thick,forget plot] coordinates {{{coords(line)}}};")
    summary["snr"][str(rdb)] = [dict(J=c["J"], bsaa=saa_beta(c), bv=b9(c), skip=S0(c), saa=T(c, PR, saa_beta(c)),
                                     cf=T9(c, PR), gain=T9(c, PR) - S0(c), gain_ci=ci9(c, PR) if b9(c) > 0 else 0.0,
                                     v8_bcf=c["beta_cf"], v8_gain=T(c, PR, c["beta_cf"]) - S0(c), pred=pred9(c))
                                for c in src]
    summary["snr_design_curve"][str(rdb)] = [dict(J=r["J"], lam=r["lam"], beta=r["beta"], sense=r["sense"]) for r in crv]
add(r"""\end{axis}
\end{tikzpicture}
\caption{Probe fraction versus per-cluster load at total mean load 108 ($\kappa_0=21\,000$, $\delta=0.05$). Markers: best grid fraction for the proposed allocation on training frames. Lines: common-band design of Proposition~\ref{prop:design} at integer $J$ ($\lambda=108/J$), zero where it skips.}
\label{fig:snr}
\end{figure}""")

# ------------------------------------------------------------------ Fig: design chart (closed-form chart of Version 8, unchanged)
add("%%BLOCK design")
add(r"""\begin{figure}[pos=t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\columnwidth,height=5.8cm,xmode=log,ymode=log,xmin=1000,xmax=200000,ymin=0.8,ymax=110,
 xlabel={Probe samples of the full band per frame $\kappa_0$},ylabel={Mean active devices per cluster $\lambda$},grid=major,grid style={gray!15},
 tick label style={font=\scriptsize},label style={font=\scriptsize},
 legend style={font=\scriptsize,at={(0.5,-0.22)},anchor=north,draw=none},legend columns=2,legend cell align=left]""")
kap = np.logspace(3, np.log10(2e5), 30)
for (rdb, dl, style, name) in ((0.0, 0.05, "cP,thick", r"$\rho=0$~dB, $\delta=0.05$"), (0.0, 0.0, "cP,densely dashed", r"$\rho=0$~dB, $\delta=0$"),
                               (-5.0, 0.05, "cS,thick", r"$\rho=-5$~dB, $\delta=0.05$"), (5.0, 0.05, "cT,thick", r"$\rho=5$~dB, $\delta=0.05$")):
    line = []
    for k in kap:
        lam_grid = np.logspace(-0.1, 2.05, 400)
        ok = [l for l in lam_grid if (108 / l) >= 2 and closed_form_homog(l, 108 / l, C, dl, k, 10 ** (rdb / 10))["sense"]]
        if ok and max(ok) < 53:
            line.append((k, max(ok)))
    add(rf"\addplot[{style}] coordinates {{{coords(line)}}};")
    add(rf"\addlegendentry{{{name}}}")
pts_s, pts_k, chart = [], [], []
for kv, src in ((7000.0, get("kappa", kappa0=7000.0)), (KAPPA0, get("clusters", Lam=108)), (63000.0, get("kappa", kappa0=63000.0))):
    for c in src:
        b = saa_beta(c)
        win = b > 0 and T(c, PR, b) - S0(c) > ci(c, PR, b)
        (pts_s if win else pts_k).append((kv, 108 / c["J"]))
        cfh = closed_form_homog(108 / c["J"], c["J"], C, c["delta"], kv, 1.0)
        chart.append(dict(kappa0=kv, J=c["J"], win=bool(win), rule_v8=bool(c["beta_cf"] > 0), rule_v9=bool(b9(c) > 0),
                          chart_side_sense=bool(cfh["sense"])))
add(rf"\addplot[black,only marks,mark=*,mark size=1.6pt] coordinates {{{coords(pts_s)}}};\addlegendentry{{simulation: sensing pays}}")
add(rf"\addplot[black,only marks,mark=o,mark size=1.8pt] coordinates {{{coords(pts_k)}}};\addlegendentry{{simulation: skip}}")
add(r"""\end{axis}
\end{tikzpicture}
\caption{Local linear-price screening approximation at total mean load 108, using the quadratic weights in condition \eqref{eq:sense}; the curves do not certify the sign of the calibrated or true gain. Markers: simulation at $\rho=0$~dB and $\delta=0.05$, filled when the best grid fraction beats no sensing on test frames by more than the paired 95\% interval.}
\label{fig:design}
\end{figure}""")
summary["design_chart"] = chart
summary["design_chart_counts"] = dict(points=len(chart), win_eq_chart=sum(p["win"] == p["chart_side_sense"] for p in chart),
                                      win_eq_rule_v9=sum(p["win"] == p["rule_v9"] for p in chart),
                                      win_eq_rule_v8=sum(p["win"] == p["rule_v8"] for p in chart))
summary["kappa"] = {str(k): [dict(J=c["J"], bsaa=saa_beta(c), bv=b9(c), gain=T(c, PR, saa_beta(c)) - S0(c),
                                  gain_v9=T9(c, PR) - S0(c), gain_v9_ci=ci9(c, PR) if b9(c) > 0 else 0.0,
                                  v8_bcf=c["beta_cf"], v8_gain=T(c, PR, c["beta_cf"]) - S0(c), pred=pred9(c))
                             for c in get("kappa", kappa0=k)] for k in (7000.0, 63000.0)}

# ------------------------------------------------------------------ delta sweep (text only)
dsweep = {0.05: {c["J"]: c for c in get("clusters", Lam=108)}}
for dl in (0.0, 0.10, 0.15):
    dsweep[dl] = {c["J"]: c for c in get("delta", delta=dl)}
summary["delta"] = {}
for J in (3, 6, 12, 27, 54, 108):
    for dl in (0.0, 0.05, 0.10, 0.15):
        c = dsweep[dl][J]
        summary["delta"][f"{J}|{dl}"] = dict(g=T9(c, PR) - S0(c), b=b9(c), K=(r9(c)["design"]["K"][0] if b9(c) > 0 else 0),
                                            gsaa=T(c, PR, saa_beta(c)) - S0(c), bsaa=saa_beta(c),
                                            v8_g=T(c, PR, c["beta_cf"]) - S0(c), v8_b=c["beta_cf"], pred=pred9(c))

# ------------------------------------------------------------------ Fig: load sweep
add("%%BLOCK load")
ld = sorted(get("load"), key=lambda c: c["Lam"])
lrows = []
for c in ld:
    bac = saa_beta(c, "bayes_ac")
    bz = saa_beta(c, "zhao")
    lrows.append(dict(Lam=c["Lam"], cf=T9(c, PR), saa=T(c, PR, saa_beta(c)), bsaa=saa_beta(c),
                      skip=S0(c), ac=T(c, "bayes_ac", bac), bac=bac, skip_ac=T(c, "bayes_ac", 0.0),
                      zhao=T(c, "zhao", bz), oracle=T(c, "oracle_util", 0.0), oracle_ac=T(c, "oracle_ac", 0.0),
                      offered=c["offered"], bcf=b9(c), gain=T9(c, PR) - S0(c), v8_bcf=c["beta_cf"],
                      v8_gain=T(c, PR, c["beta_cf"]) - S0(c), pred=pred9(c), pred_hw=pred_hw(c), gain_ci=ci9(c, PR),
                      static_opt=c["static_exact"]["integer_prior"]["throughput"],
                      hw=dict(oracle=hwT(c, "oracle_util", 0.0), cf=hwT9(c, PR), saa=hwT(c, PR, saa_beta(c)),
                              ac=hwT(c, "bayes_ac", bac), skip=hwT(c, "bayes", 0.0), zhao=hwT(c, "zhao", bz))))
summary["load"] = lrows
skip_from = None
for i, r in enumerate(lrows):
    if all(x["bcf"] == 0 for x in lrows[i:]):
        skip_from = r["Lam"]
        break
add(r"""\begin{figure}[pos=t]
\centering
\begin{tikzpicture}
\begin{groupplot}[group style={group size=1 by 2,vertical sep=0.9cm,xticklabels at=edge bottom},width=\columnwidth,height=4.6cm,
 xmin=10,xmax=310,grid=major,grid style={gray!15},tick label style={font=\scriptsize},label style={font=\scriptsize}]
\nextgroupplot[ylabel={Throughput (packets/frame)},ymin=0,ymax=95,legend style={font=\scriptsize,at={(0.5,1.04)},anchor=south,draw=none},legend cell align=left,legend columns=2]""")


def lser(key, style, name, leg=True):
    add(rf"\addplot[{style},{EB}] coordinates {{{coords_e([(r['Lam'], r[key], r['hw'][key]) for r in lrows])}}};")
    if leg:
        add(rf"\addlegendentry{{{name}}}")


lser("oracle", "cO,densely dotted,thick", "Perfect information")
lser("cf", "cP,thick,mark=*,mark size=1.4pt", "Proposed design")
lser("saa", "cP,dashed,mark=o,mark size=1.4pt", r"Proposed alloc., tuned $\beta$")
lser("ac", "cT,mark=triangle*,mark size=1.4pt", "Proportional + access ctrl.")
lser("skip", "cS,dashed,mark=square,mark size=1.2pt", "No sensing")
lser("zhao", "cZ,mark=diamond*,mark size=1.4pt", "Demand-limited")
add(r"\nextgroupplot[xlabel={Total mean load $\Lambda$ ($J=20$)},ylabel={PLR},ymin=0,ymax=1]")
for key, style in (("cf", "cP,thick,mark=*,mark size=1.4pt"), ("saa", "cP,dashed,mark=o,mark size=1.4pt"),
                   ("ac", "cT,mark=triangle*,mark size=1.4pt"), ("skip", "cS,dashed,mark=square,mark size=1.2pt"),
                   ("zhao", "cZ,mark=diamond*,mark size=1.4pt")):
    add(rf"\addplot[{style},{EB}] coordinates {{{coords_e([(r['Lam'], 1 - r[key] / r['Lam'], r['hw'][key] / r['Lam']) for r in lrows])}}};")
skip_text = (rf"The design skips sensing from $\Lambda={skip_from:g}$ upward. " if skip_from is not None
             else "")
load_hw = max(v for r in lrows for v in r["hw"].values())
load_plr_hw = max(v / r["Lam"] for r in lrows for v in r["hw"].values())
summary["ci_load"] = dict(max_throughput_hw=load_hw, max_plr_hw=load_plr_hw)
add(r"""\end{groupplot}
\end{tikzpicture}
\caption{Throughput and packet loss ratio versus total mean load for $J=20$ Poisson clusters. """ + skip_text + r"""Access control sets the transmission probability $\min(1,N_j/\widehat M_j)$ in each cluster, with the probe fraction tuned on training frames. Error bars: 95\% intervals, at most """ + fmt_upper(load_hw) + r""" packets/frame for the throughput and """ + fmt_upper(load_plr_hw, 4) + r""" for the PLR.}
\label{fig:load}
\end{figure}""")
summary["load_skip_from"] = skip_from

# ------------------------------------------------------------------ Table: dispersion
add("%%BLOCK disp")
summary["dispersion"] = []
drows = []
for J in (3, 20):
    src = [(math.inf, cl108[3])] if J == 3 else []
    for c in sorted(get("dispersion", J=J), key=lambda c: -c["r_nb"]):
        src.append((c["r_nb"], c))
    for r_nb, c in src:
        D = 1.0 if r_nb == math.inf else 1 + (108 / J) / r_nb
        bv = b9(c)
        g = T9(c, PR) - S0(c)
        gp = T9(c, "bayes") - S0(c)
        bcf = "skip" if bv == 0 else f"{bv:.3f}"
        rs = r"$\infty$" if r_nb == math.inf else f"{r_nb:g}"
        e_g = "0" if bv == 0 else rf"${g:+.2f}\pm{ci9(c, PR):.2f}$"
        e_p = "skip" if bv == 0 else rf"${pred9(c):+.2f}$"
        drows.append(rf"{J} & {rs} & {D:.2f} & {bcf} & {S0(c):.2f} & {e_g} & {e_p}\\")
        summary["dispersion"].append(dict(J=J, r=r_nb, D=D, b=bv, skip=S0(c), skip_hw=hwT(c, "bayes", 0.0), g=g,
                                          g_ci=ci9(c, PR) if bv > 0 else 0.0, gp=gp, pred=pred9(c), pred_hw=pred_hw(c),
                                          gsaa=T(c, PR, saa_beta(c)) - S0(c), bsaa=saa_beta(c),
                                          v8_b=c["beta_cf"], v8_g=T(c, PR, c["beta_cf"]) - S0(c)))
    if J == 3:
        drows.append(r"\midrule")
add(r"""\begin{table}[t]
\centering
\caption{Bursty (negative binomial) traffic with shape $\nu$ ($\nu=\infty$: Poisson) and dispersion $D=1+\lambda/\nu$; total mean load 108. Gains over no sensing (packets/frame) at the designed fraction $\beta^{\mathrm v}$: simulated for the proposed allocation, with paired 95\% interval, and surrogate prediction $\widetilde G$ of \eqref{eq:surrogate}. The no-sensing throughputs have 95\% half-widths of at most """ + fmt_upper(max(d["skip_hw"] for d in summary["dispersion"])) + r""" and the predictions pointwise paired Monte Carlo half-widths $1.96\,\mathrm{SE}$ of at most """ + fmt_upper(max(d["pred_hw"] for d in summary["dispersion"])) + r"""; the latter exclude surrogate error and selection uncertainty.}
\label{tab:disp}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rrrrrrr@{}}
\toprule
$J$ & $\nu$ & $D$ & $\beta^{\mathrm v}$ & No sensing & Gain (sim.) & Gain (pred.)\\
\midrule""")
tex.extend(drows)
add(r"""\bottomrule
\end{tabular}
\end{table}""")

# ------------------------------------------------------------------ Table: heterogeneous loads and fairness
add("%%BLOCK hetero")
XCI = json.load(open(os.path.join(RES, 'extra_ci_v9.json')))
XH = {v["s"]: v["rows"] for k, v in XCI.items() if k.startswith("hetero/")}


def jain(u):
    u = np.asarray(u, float)
    return float(u.sum() ** 2 / (len(u) * (u ** 2).sum()))


summary["hetero"] = []
hrows = []
hmax = dict(F=0.0, plr=0.0, jain=0.0, pmin=0.0)
for c in sorted(get("hetero"), key=lambda c: c["zipf"]):
    lam = np.array(c["lam"])
    r = r9(c)
    bz = saa_beta(c, "zhao")
    has_rel = "plan_v9_beta" in r
    bp = r["plan_v9_beta"] if has_rel else b9(c)
    bc = b9(c)
    items = [("No sensing, proportional", "bayes", 0.0, "v8"), ("No sensing, integer optimum", "integer_prior", 0.0, "v8"),
             ("No sensing, one-RU floor", "min1_prior", 0.0, "v8"), ("Common sub-band", PR, bc, "v9"),
             ("Per-relay plan", "plan_v9" if has_rel else PR, bp, "v9"),
             ("Demand-limited", "zhao", bz, "v8"), ("Perfect information", "oracle_util", 0.0, "v8")]
    for k, (name, s, b, src) in enumerate(items):
        if src == "v9":
            thr = r["test"][f"{s}|{float(b)}"]
            u = np.array(r["per_cluster"][f"{s}|{float(b)}"]) / lam
        else:
            thr = T(c, s, b)
            u = np.array(c["per_cluster"][f"{s}|{float(b)}"]) / lam
        exact = name.startswith("No sensing")
        if name == "No sensing, proportional":
            slots = lr_alloc(lam[None, :], C)[0]
            positive = np.maximum(slots, 1)
            u = np.where(slots > 0, np.exp(-lam / positive), 0.0)
            thr = vp_exact(lam, C)
        if s in c["static_exact"]:
            N = np.array(c["static_exact"][s]["N"])
            u = np.where(N > 0, np.exp(-lam / np.maximum(N, 1)), 0.0)
            thr = c["static_exact"][s]["throughput"]
        J_ = jain(u)
        ci_row = None
        if not exact:
            x = XH[c["zipf"]][name]
            assert x["repro"] and abs(x["F"] - thr) < 1e-9 and abs(x["jain"] - J_) < 1e-12 and abs(x["pmin"] - u.min()) < 1e-12, (c["zipf"], name)
            ci_row = dict(F=x["F_hw"], plr=x["F_hw"] / c["Lam"], jain=x["jain_hw"], pmin=x["pmin_hw"])
            for kk in hmax:
                hmax[kk] = max(hmax[kk], ci_row[kk])
        lab = f"{c['zipf']:g}" if k == 0 else ""
        nm = name + (f" ($\\beta={b:.3f}$)" if s in (PR, "plan_v9") and b > 0 else "")
        if name == "Per-relay plan" and not has_rel:
            nm = r"Per-relay plan (= common)"
        hrows.append(rf"{lab} & {nm} & {thr:.2f} & {1 - thr / c['Lam']:.3f} & {J_:.3f} & {u.min():.3f}\\")
        cival = None
        if s == PR and b > 0:
            cival = ci9(c, PR, b)
        elif s == "plan_v9":
            cival = r["plan_v9_gain"]["ci95"]
        summary["hetero"].append(dict(s=c["zipf"], scheme=name, b=b, thr=thr, plr=1 - thr / c["Lam"], jain=J_,
                                      pmin=float(u.min()), ci=cival, hw=ci_row))
    hp = dict(s=c["zipf"], beta_common=bc, K_common=r["design"]["K"][0] if bc > 0 else 0,
              gain_common=r["gain_v9"], pred_common=pred9(c), pred_common_hw=pred_hw(c),
              v8_beta=c["beta_cf"], v8_gain=T(c, PR, c["beta_cf"]) - S0(c), v8_pred_second_order=c["G_cf"])
    if has_rel:
        K = r["design_rel"]["K"]
        hp.update(beta_rel=bp, K_rel=K, K_rel_dense=K[0], K_rel_sparse_max=max(K[1:]), K_rel_sparse_min=min(K[1:]),
                  gain_rel=r["plan_v9_gain"], rel_minus_common=r["plan_v9_minus_common"], pred_rel=r["design_rel"]["G_pred"],
                  pred_rel_hw=pred_hw(c, "design_rel"), rel_v9_minus_rel_v8=r.get("plan_v9_minus_plan_v8"))
    if "plan_v8_gain" in r:
        hp.update(v8_rel_gain=r["plan_v8_gain"], v8_rel_K=c["plan"]["K"])
    summary.setdefault("hetero_plan", []).append(hp)
    hrows.append(r"\midrule" if c["zipf"] < 1.5 else "")
summary["ci_hetero_max"] = hmax
add(r"""\begin{table}[t]
\centering
\caption{Heterogeneous loads: $J=50$, Zipf profile $\lambda_j\propto j^{-s}$ with exponent $s$, total mean load 108. No-sensing rows are exact expectations; the integer optimum and the one-RU floor are solved by dynamic programming. $p_{\min}$ is the smallest service probability $p_j$. 95\% half-widths of the simulated rows are at most """ + fmt_upper(hmax["F"]) + r""" for $F$, """ + fmt_upper(hmax["plr"], 4) + r""" for the PLR, """ + fmt_upper(hmax["jain"], 4) + r""" for Jain's index and """ + fmt_upper(hmax["pmin"], 4) + r""" for $p_{\min}$ (bootstrap over test frames for the last two).}
\label{tab:hetero}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}rlrrrr@{}}
\toprule
$s$ & Scheme & $F$ & PLR & Jain & $p_{\min}$\\
\midrule""")
tex.extend(hrows)
add(r"""\bottomrule
\end{tabular}
\end{table}""")

# ------------------------------------------------------------------ Table: heterogeneous SNR (supplementary run)
hs = sorted((r for r in SUP9 if r["kind"] == "heterosnr"), key=lambda r: -r["low_db"])
add("%%BLOCK heterosnr")
add(r"""\begin{table}[t]
\centering
\caption{Known heterogeneous probe SNR: 50 equally loaded clusters, total mean load 108, half of the relays at each listed SNR. Both plans use the proposed allocation; $\Delta$ is the per-relay plan minus the common sub-band with its paired 95\% interval ($2\times10^4$ test frames). The throughputs $F_{\mathrm{com}}$ and $F_{\mathrm{rel}}$ have 95\% half-widths of at most """ + fmt_upper(max(max(r["hw_common"], r["hw_rel"]) for r in hs)) + r""" packets/frame.}
\label{tab:heterosnr}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rrrrrr@{}}
\toprule
SNRs (dB) & $\beta_{\mathrm{com}}$ & $\beta_{\mathrm{rel}}$ & $F_{\mathrm{com}}$ & $F_{\mathrm{rel}}$ & $\Delta$\\
\midrule""")
for r in hs:
    d = r["rel_minus_common"]
    add(rf"{r['low_db']:g}, {r['high_db']:g} & {r['beta_common']:.3f} & {r['beta_rel']:.3f} & {r['throughput_common']:.2f} & {r['throughput_rel']:.2f} & ${d['gain']:+.3f}\pm{d['ci95']:.3f}$\\")
add(r"""\bottomrule
\end{tabular}
\end{table}""")
summary["heterosnr"] = [{k: v for k, v in r.items() if k not in ("design_common", "design_rel")} for r in hs]

# ------------------------------------------------------------------ Table: allocation of the sensed information
add("%%BLOCK ablation")
add(r"""\begin{table*}[t]
\centering
\caption{Use of the reports at the designed probe plan ($\kappa_0=21\,000$, $\rho=0$~dB, $\delta=0.05$). Throughput in packets/frame for three allocation rules that use the same reports and the same $Q_\beta$, and for known-count allocations without overhead.}
\label{tab:ablation}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}rrrrrrrrrrr@{}}
\toprule
 & & & & \multicolumn{3}{c}{Sensing at $\beta^{\mathrm v}$} & \multicolumn{2}{c}{Proposed minus} & \multicolumn{2}{c}{Known counts}\\
\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
$\Lambda$ & $J$ & $\lambda$ & No sensing & Proposed & Prop.\ to $\widehat M_j$ & Prop.\ to $\widetilde M_j^+$ & prop.\ to $\widehat M_j$ & prop.\ to $\widetilde M_j^+$ & Proportional & Proposed\\
\midrule""")
abl = []
for L, src, Js in ((108, cl108, (18, 27, 36, 54, 108)), (216, cl216, (108,))):
    for J in Js:
        c = src[J]
        b = b9(c)
        if b == 0:
            continue
        a = r9(c)["ablation"]
        add(rf"{L} & {J} & {L / J:.3g} & {S0(c):.2f} & {T9(c, PR):.2f} & {T9(c, 'bayes'):.2f} & {T9(c, 'raw'):.2f} & "
            rf"${a['bayes']['gain']:+.3f}\pm{a['bayes']['ci95']:.3f}$ & ${a['raw']['gain']:+.3f}\pm{a['raw']['ci95']:.3f}$ & "
            rf"{T(c, 'oracle', 0.0):.2f} & {T(c, 'oracle_util', 0.0):.2f}\\")
        abl.append(dict(Lam=L, J=J, b=b, skip=S0(c), util=T9(c, PR), bayes=T9(c, "bayes"), raw=T9(c, "raw"),
                        d_bayes=a["bayes"], d_raw=a["raw"], raw_minus_bayes=T9(c, "raw") - T9(c, "bayes"),
                        oracle=T(c, "oracle", 0.0), oracle_util=T(c, "oracle_util", 0.0),
                        hw=dict(skip=hwT(c, "bayes", 0.0), util=hwT9(c, PR), bayes=hwT9(c, "bayes"), raw=hwT9(c, "raw"),
                                oracle=hwT(c, "oracle", 0.0), oracle_util=hwT(c, "oracle_util", 0.0))))
abl_hw = max(v for a in abl for v in a["hw"].values())
summary["ci_ablation_max_throughput_hw"] = abl_hw
add(r"""\bottomrule
\end{tabular}
\par\smallskip\footnotesize The differences carry paired 95\% intervals; the throughputs have 95\% half-widths of at most """ + fmt_upper(abl_hw) + r""" packets/frame.
\end{table*}""")
summary["ablation"] = abl

# ------------------------------------------------------------------ Table: robustness
add("%%BLOCK robust")
rob = {str(J): sorted((r for r in SUP9 if r["kind"] == "robust" and r["J"] == J), key=lambda r: r["index"]) for J in (20, 54)}
nb = {k: v[0]["beta"] for k, v in rob.items()}
add(r"""\begin{table}[t]
\centering
\caption{Model mismatch at total mean load 108. The design is frozen at its nominal value ($\beta=""" + f"{nb['20']:.4f}" + r"""$ for $J=20$, $""" + f"{nb['54']:.4f}" + r"""$ for $J=54$), and the no-sensing allocation faces the same mismatch; the test frames are independent of those of Table~\ref{tab:theory}. Entries: throughput without sensing and gain of the proposed design (packets/frame); 95\% half-widths are at most """ + fmt_upper(max(r['skip_hw'] for k in rob for r in rob[k])) + r""" for the no-sensing throughputs and, paired, """ + fmt_upper(max(r['frozen_ci'] for k in rob for r in rob[k])) + r""" for the gains.}
\label{tab:robust}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.3cm}rrrr@{}}
\toprule
 & \multicolumn{2}{c}{$J=20$} & \multicolumn{2}{c}{$J=54$}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Mismatch & No sens. & Gain & No sens. & Gain\\
\midrule""")
LBL = {"Nominal model": "Nominal model",
       "Received probe power per relay ~ U[0.5, 2] (unknown)": r"Unknown probe-power factor per relay, uniform in $[0.5,2]$",
       "Log-normal per-device probe power, 4 dB spread": r"Log-normal per-device probe power, 4~dB spread",
       "Probe SNR -3 dB, estimator assumes 0 dB": r"Probe SNR $-3$~dB, assumed 0~dB",
       "20% thinning with Poisson immigration before access": r"20\% of the active set renewed before access",
       "Probe leakage 5% from each of 2 neighbours": r"Probe leakage 5\% from each of 2 neighbors",
       "Prior mean overestimated by 25%": r"Mean load overestimated by 25\%",
       "Prior mean underestimated by 25%": r"Mean load underestimated by 25\%"}
for a, b in zip(rob["20"], rob["54"]):
    add(rf"{LBL[a['case']]} & {a['skip']:.2f} & ${a['frozen_gain']:+.2f}$ & {b['skip']:.2f} & ${b['frozen_gain']:+.2f}$\\")
add(r"""\bottomrule
\end{tabular}
\end{table}""")
summary["robustness"] = rob
summary["robust_beta"] = nb
summary["robustness_v8"] = R["robustness"]
summary["event_level"] = [row for r in SUP9 if r["kind"] == "event" for row in r["rows"]]
summary["event_level_v8"] = R["event_level"]

# ------------------------------------------------------------------ aggregate decision accuracy
agreements, disagreements, regrets, regrets_all, both_sense = 0, [], [], [], []
for c in cases:
    b = saa_beta(c)
    gain = T(c, PR, b) - S0(c)
    significant = gain > ci(c, PR, b)
    bv = b9(c)
    if significant == (bv > 0):
        agreements += 1
    else:
        disagreements.append(dict(sweep=c["sweep"], J=c["J"], Lam=c["Lam"], delta=c["delta"], kappa0=c["kappa0"],
                                  rho_db=c["rho_db"], model=c["model"], r_nb=c.get("r_nb"), zipf=c.get("zipf"),
                                  bsaa=b, gain=gain, ci=ci(c, PR, b), beta_v9=bv, gain_v9=T9(c, PR) - S0(c),
                                  pred_v9=pred9(c), G_best_window=r9(c)["design"].get("G_best_window"),
                                  v8_beta=c["beta_cf"]))
    reg = T(c, PR, b) - T9(c, PR)
    regrets_all.append(dict(sweep=c["sweep"], J=c["J"], Lam=c["Lam"], regret=reg, gain_saa=gain, sense_v9=bv > 0,
                            significant=bool(significant), min_lam=min(c["lam"])))
    if min(c["lam"]) >= 1:
        regrets.append(reg)
    if significant and bv > 0:
        both_sense.append(dict(sweep=c["sweep"], J=c["J"], Lam=c["Lam"], loss=reg, pred=pred9(c), sim=T9(c, PR) - S0(c),
                               min_lam=min(c["lam"])))
sens_ge1 = [r for r in regrets_all if r["sense_v9"] and r["min_lam"] >= 1]
summary["aggregate"] = dict(
    cases=len(cases), agreements=agreements, disagreements=disagreements,
    max_regret_each_mean_ge_one=max(regrets), regrets=regrets_all,
    both_sense=dict(n=len(both_sense), max_loss=max(r["loss"] for r in both_sense),
                    median_loss=float(np.median([r["loss"] for r in both_sense])),
                    n_match_or_beat=sum(r["loss"] <= 0 for r in both_sense),
                    median_abs_pred_err=float(np.median([abs(r["pred"] - r["sim"]) for r in both_sense])),
                    max_abs_pred_err=max(abs(r["pred"] - r["sim"]) for r in both_sense), rows=both_sense),
    v9_sense_min_lam_ge1=dict(n=len(sens_ge1), max_loss=max(r["regret"] for r in sens_ge1),
                              n_match_or_beat=sum(r["regret"] <= 0 for r in sens_ge1),
                              median_loss=float(np.median([r["regret"] for r in sens_ge1]))),
    decision_definition="best training grid gain exceeds paired 95% interval on test frames; Corrected guarded design senses when design_v9 returns sense")

# ------------------------------------------------------------------ number macros used in the text
r108 = {r["J"]: r for r in summary["clusters_108"]}
r216 = {r["J"]: r for r in summary["clusters_216"]}
n108 = r108[108]
macros.update(
    NCases=str(len(cases)), NAgree=str(agreements), GridRegret=fmt(max(regrets)),
    GainNom=fmt(n108["cf"] - n108["skip"]), GainNomPct=f"{100 * (n108['cf'] - n108['skip']) / n108['skip']:.1f}",
    FNom=fmt(n108["cf"]), FNoSense=fmt(n108["skip"]), FPropNom=fmt(n108["prop"]),
    GainPropPct=f"{100 * (n108['prop'] - n108['skip']) / n108['skip']:.1f}",
    BetaNom=f"{n108['bcf']:.3f}", FOracleNom=fmt(n108["oracle"]), FOraclePropNom=fmt(n108["oracle_prop"]),
    GainNomTwo=fmt(r216[108]["cf"] - r216[108]["skip"]),
    GainNomTwoPct=f"{100 * (r216[108]['cf'] - r216[108]['skip']) / r216[108]['skip']:.1f}",
)
nomabl = next(a for a in abl if a["Lam"] == 108 and a["J"] == 108)
macros["GainAllocNom"] = fmt(nomabl["d_bayes"]["gain"])
hsd = {(r["low_db"], r["high_db"]): r for r in hs}
macros["HeteroSnrGainA"] = fmt(hsd[(-5, 5)]["rel_minus_common"]["gain"])
macros["HeteroSnrGainB"] = fmt(hsd[(-15, 5)]["rel_minus_common"]["gain"])
env = {(r["J"], r["family"]): r for r in SUP9 if r["kind"] == "environments"}
for (J, name) in ((20, "EnvPowerTwenty"), (54, "EnvPowerFiftyFour")):
    r = env[(J, "unknown_power")]
    macros[name] = rf"${r['gain_mean']:+.2f}\pm{r['environment_ci95']:.2f}$"
    macros[name + "Neg"] = str(r["negative_gain_environments"])
summary["refined"] = sorted((r for r in SUP9 if r["kind"] == "refined"), key=lambda r: (r["Lam"], r["J"]))
summary["environments"] = [{k: v for k, v in r.items() if k != "details"} for r in env.values()]
# companion macros with the 95% half-widths of the Monte Carlo claim macros (paired for gains, unpaired for throughputs,
# Student-t across environments for the environment means, which already carry their interval)
macros_hw = dict(
    GainNomHW=f"{r9(cl108[108])['gain_v9']['ci95']:.2f}",
    GainNomPctHW=f"{100 * r9(cl108[108])['gain_v9']['ci95'] / n108['skip']:.1f}",
    FNomHW=fmt(n108["hw"]["cf"]), FNoSenseHW=fmt(n108["hw"]["skip"]), FPropNomHW=fmt(n108["hw"]["prop"]),
    GainPropPctHW=f"{100 * r9(cl108[108])['gain_v9_bayes']['ci95'] / n108['skip']:.1f}",
    FOracleNomHW=fmt(n108["hw"]["oracle"]), FOraclePropNomHW=fmt(n108["hw"]["oracle_prop"]),
    GainNomTwoHW=f"{r9(cl216[108])['gain_v9']['ci95']:.2f}",
    GainNomTwoPctHW=f"{100 * r9(cl216[108])['gain_v9']['ci95'] / r216[108]['skip']:.1f}",
    GainAllocNomHW=f"{nomabl['d_bayes']['ci95']:.2f}",
    HeteroSnrGainAHW=f"{hsd[(-5, 5)]['rel_minus_common']['ci95']:.3f}",
    HeteroSnrGainBHW=f"{hsd[(-15, 5)]['rel_minus_common']['ci95']:.3f}")
with open(OUT_MAC, "w") as fh:
    fh.write("% Generated by make_figures_v9.py from corrected Version 10 results; do not edit by hand.\n")
    for name, value in macros.items():
        fh.write("\\newcommand{\\" + name + "}{" + value + "}\n")
    fh.write("% 95% half-widths of the Monte Carlo macros above (same names with suffix HW).\n")
    for name, value in macros_hw.items():
        fh.write("\\newcommand{\\" + name + "}{" + value + "}\n")
summary["macros"] = macros
summary["macros_hw"] = macros_hw
summary["nominal"] = dict(J=108, skip=n108["skip"], beta=n108["bcf"], K=r9(cl108[108])["design"]["K"][0],
                          beta_design=r9(cl108[108])["design"]["beta_design"], Q=r9(cl108[108])["design"]["Q_sim"],
                          F=n108["cf"], gain=r9(cl108[108])["gain_v9"], gain_pct=100 * (n108["cf"] - n108["skip"]) / n108["skip"],
                          plr_skip=1 - n108["skip"] / 108, plr=1 - n108["cf"] / 108, prop=n108["prop"],
                          util_minus_prop=nomabl["d_bayes"], pred=n108["pred"],
                          recovered_fraction=(n108["cf"] - n108["skip"]) / (n108["oracle"] - n108["skip"]))

with open(OUT_TEX, "w") as fh:
    fh.write("\n".join(tex).replace("Perfect information", "Known-count rule") + "\n")
# The Poisson limit is a model label, not a nonfinite numerical result. Keep the
# JSON standard-compliant while the table above continues to display nu=infinity.
for row in summary['dispersion']:
    if math.isinf(row['r']):
        row['r'] = None
        row['shape_limit'] = 'Poisson'
with open(OUT_SUM, "w") as fh:
    json.dump(summary, fh, indent=1, default=float, allow_nan=False)
print("ok: agreements", agreements, "of", len(cases), "; disagreements",
      [(d["sweep"], d["J"], d["Lam"], d["delta"]) for d in disagreements])
