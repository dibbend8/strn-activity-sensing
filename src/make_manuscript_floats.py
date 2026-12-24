"""Builds the compact figures and tables of Section 5 from generated/figures_v9.tex (written by make_figures_v9.py).

Fig. 3 combines fig:fbeta (a, b) with the total-load-108 panel of fig:clusters; Fig. 4 combines fig:snr, fig:design and
the throughput panel of fig:load. Table 3 merges the skip rows of tab:theory; Table 5 keeps four schemes of tab:hetero.
tab:disp and tab:robust are used as generated.

Usage: python3 src/make_manuscript_floats.py   -> generated/manuscript_floats.tex  (blocks %%FLOAT name)
Every block must appear verbatim in manuscript/Version12_flat.tex; check_reproduction.py verifies this.
Version 12 changes presentation only: larger legends and shorter legend labels.
"""
import os
import re

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
GEN = os.environ.get('ISAC_GEN', os.path.join(ROOT, 'generated'))


def load_blocks(path):
    F = open(path).read()
    return dict(re.findall(r'%%BLOCK (\w+)\n(.*?)(?=%%BLOCK |\Z)', F, re.S))


def _skip_options(p):
    depth, i = 1, 0
    while depth:
        c = p[i]
        depth += (c == '[') - (c == ']')
        i += 1
    return i


def panels(block):
    """Plot bodies of each axis of a generated figure block."""
    body = block[block.index(r'\begin{tikzpicture}'):block.index(r'\end{tikzpicture}')]
    if r'\nextgroupplot' in body:
        out = []
        for p in re.split(r'\\nextgroupplot\[', body)[1:]:
            out.append(p[_skip_options(p):].replace(r'\end{groupplot}', '').strip())
        return out
    p = body[body.index(r'\begin{axis}[') + len(r'\begin{axis}['):]
    i = _skip_options(p)
    return [p[i:p.index(r'\end{axis}')].strip()]


LEG = r'legend style={font=\fontsize{7}{8}\selectfont,draw=none,fill=white,fill opacity=0.88,text opacity=1,inner sep=1.5pt,row sep=0pt},legend cell align=left'
GROUP = (r"\begin{groupplot}[group style={group size=3 by 1,horizontal sep=1.0cm},width=0.36\textwidth,height=5.1cm," + "\n"
         r" grid=major,grid style={gray!15},tick label style={font=\scriptsize},label style={font=\scriptsize},title style={font=\footnotesize}]")

FIG_MAIN = r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}
GROUP
\nextgroupplot[title={(a) Throughput versus probe fraction},xmode=log,xmin=0.001,xmax=0.5,xlabel={Probe fraction $\beta$},ylabel={Throughput (packets/frame)},ymin=30,ymax=92,
 LEG,legend pos=south west]
PA
\nextgroupplot[title={(b) Decomposition for $J=108$},xmode=log,xmin=0.001,xmax=0.5,xlabel={Probe fraction $\beta$},ylabel={Packets/frame},ymin=0,ymax=42,
 LEG,legend pos=north west]
PB
\nextgroupplot[title={(c) Throughput versus $J$, $\Lambda=108$},xmode=log,xmin=1.8,xmax=120,xtick={2,3,6,12,27,54,108},xticklabels={2,3,6,12,27,54,108},
 xlabel={Number of clusters $J$},ymin=30,ymax=96,legend to name=mainlegend,legend columns=3,legend style={font=\fontsize{7}{8}\selectfont,draw=none,/tikz/every even column/.append style={column sep=0.8em}},legend cell align=left]
PC
\end{groupplot}
\end{tikzpicture}
\par\smallskip
\pgfplotslegendfromname{mainlegend}
\par
\caption{CAP}
\label{fig:main}
\end{figure*}"""
CAP_MAIN = (r"(a) Throughput versus probe fraction for total mean load $\Lambda=108$ split equally over $J$ clusters: simulation of the proposed allocation (markers), "
            r"no-sensing throughput plus the surrogate net gain $\widetilde G$ for the equal integer plan $K_j=\lfloor\kappa_0\beta/J\rfloor$ (solid lines), and no sensing (dashed lines). "
            r"(b) Decomposition \eqref{eq:decomp} for $J=108$: simulated same-budget gain for the expected-success and proportional allocations, surrogate gain $\widetilde I$, and exact overhead $R(\beta)$; "
            r"the dotted line marks the designed fraction. (c) Throughput versus the number of clusters ($\kappa_0=21\,000$, $\rho=0$~dB, $\delta=0.05$); every sensing scheme pays the probe and control time. The known-count benchmark uses the safeguarded heuristic and is not a certified optimal upper bound. "
            r"Error bars: 95\% intervals over $2\times10^4$ test frames, shown where larger than the markers. The fixed control fraction is an access-layer benchmark subject to the control-capacity requirements of Section~\ref{sec:model}.")

FIG_ACC = r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}
GROUP
\nextgroupplot[title={(a) Probe fraction versus load},xmode=log,xmin=0.9,xmax=60,ymin=-0.005,ymax=0.2,scaled y ticks=false,yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2},
 xtick={1,2,4,9,18,36,54},xticklabels={1,2,4,9,18,36,54},xlabel={Mean active devices per cluster $\lambda$},ylabel={Probe fraction},LEG,legend pos=north east]
PA
\nextgroupplot[title={(b) Local screening approximation},xmode=log,ymode=log,xmin=1000,xmax=200000,ymin=0.8,ymax=110,
 xlabel={Full-band samples per frame $\kappa_0$},ylabel={Mean active devices per cluster $\lambda$},LEG,legend to name=screenlegend,legend columns=2]
PB
\nextgroupplot[title={(c) Throughput versus load, $J=20$},xmin=10,xmax=310,ymin=0,ymax=95,xlabel={Total mean load $\Lambda$},ylabel={Throughput (packets/frame)},LEG,legend to name=loadlegend,legend columns=2]
PC
\end{groupplot}
\end{tikzpicture}
\par\smallskip
\begin{minipage}[t]{0.49\textwidth}\centering
\pgfplotslegendfromname{screenlegend}
\end{minipage}\hfill
\begin{minipage}[t]{0.49\textwidth}\centering
\pgfplotslegendfromname{loadlegend}
\end{minipage}
\par
\caption{CAP}
\label{fig:acc}
\end{figure*}"""
CAP_ACC = (r"(a) Probe fraction versus per-cluster load at total mean load 108 ($\kappa_0=21\,000$, $\delta=0.05$): best grid fraction on training frames (markers) and design of Proposition~\ref{prop:design} (lines, zero where it skips). "
           r"(b) Local linear-price screening approximation using quadratic weights at total mean load 108; the curves do not certify the sign of the calibrated or true gain; markers: simulation at $\rho=0$~dB and $\delta=0.05$, filled when the best grid fraction beats no sensing by more than the paired 95\% interval. "
           r"(c) Throughput versus total mean load for 20 Poisson clusters; error bars show 95\% intervals. The known-count benchmark uses the safeguarded heuristic.")


def theory_compact(block):
    out, skip = [], []

    def flush():
        if not skip:
            return
        L = skip[0].split('&')[0].strip()
        Js = [s.split('&')[1].strip() for s in skip]
        lams = [s.split('&')[2].strip() for s in skip]
        ns = [float(s.split('&')[5]) for s in skip]
        out.append(f"{L} & {Js[0]}--{Js[-1]} & {lams[0]}--{lams[-1]} & skip & skip & {min(ns):.2f}--{max(ns):.2f} & 0 & 0 & skip & 0\\\\")
        skip.clear()

    for ln in block.strip().split('\n'):
        cells = ln.split('&')
        if len(cells) == 10 and cells[3].strip() == 'skip' and cells[4].strip() == 'skip':
            skip.append(ln)
            continue
        flush()
        out.append(ln)
    return '\n'.join(out)


def hetero_compact(block):
    keep = ('No sensing, proportional', 'No sensing, one-RU floor', 'Common sub-band', 'Known-count rule')
    rows = []
    for ln in block.strip().split('\n'):
        if '&' in ln and any(k in ln for k in ('No sensing', 'sub-band', 'Per-relay', 'Demand', 'Known-count')):
            if not any(k in ln for k in keep):
                continue
            ln = (ln.replace('No sensing, proportional', 'No sensing').replace('No sensing, one-RU floor', 'No sensing, one RU each')
                  .replace('Common sub-band', 'Proposed'))
        rows.append(ln)
    return '\n'.join(rows).replace(
        r'No-sensing rows are exact expectations; the integer optimum and the one-RU floor are solved by dynamic programming.',
        r'No-sensing rows are exact expectations; the allocation with at least one RU per cluster is optimized by dynamic programming.')


def build(figures_tex):
    b = load_blocks(figures_tex)
    fb, cl = panels(b['fbeta']), panels(b['clusters'])
    sn, de, lo = panels(b['snr'])[0], panels(b['design'])[0], panels(b['load'])[0]
    main = (FIG_MAIN.replace('GROUP', GROUP).replace('LEG', LEG).replace('PA', fb[0]).replace('PB', fb[1])
            .replace('PC', cl[0]).replace('CAP', CAP_MAIN))
    acc = (FIG_ACC.replace('GROUP', GROUP).replace('LEG', LEG).replace('PA', sn).replace('PB', de)
           .replace('PC', lo).replace('CAP', CAP_ACC))
    labels = {
        r'same-budget gain $I$, expected-success alloc.': r'$I$: expected success',
        r'same-budget gain $I$, proportional alloc.': r'$I$: proportional',
        r'surrogate $\widetilde I$ of \eqref{eq:surrogate}': r'Surrogate $\widetilde I$',
        r'Known-count rule, no overhead': r'Known count, no overhead',
        r'Same plan, proportional allocation': r'Same plan, proportional',
        r'Half-frame probing, $\beta=0.5$': r'Half-frame probing',
        r'Proposed alloc., tuned $\beta$': r'Proposed, tuned $\beta$',
        r'Proportional + access ctrl.': r'Proportional + access control',
    }
    for old, new in labels.items():
        main, acc = main.replace(old, new), acc.replace(old, new)
    return dict(main=main, theory=theory_compact(b['theory']), acc=acc, disp=b['disp'].strip(),
                hetero=hetero_compact(b['hetero']), robust=b['robust'].strip())


if __name__ == '__main__':
    floats = build(os.path.join(GEN, 'figures_v9.tex'))
    path = os.path.join(GEN, 'manuscript_floats.tex')
    with open(path, 'w') as fh:
        for k, v in floats.items():
            fh.write(f'%%FLOAT {k}\n{v}\n')
    print('wrote', path)
