"""Builds Figures 3 and 4 and Tables 4, 6, 7 and 8 of the paper from generated/figures_v9.tex.

make_figures_v9.py writes working versions of the figures and tables, some with longer or earlier labels. This script
combines them and applies the labels and captions used in the paper. It does not change any plotted or tabulated value.
Fig. 3 combines fig:fbeta (a, b) with the total-load-108 panel of fig:clusters; Fig. 4 combines fig:snr, fig:design and
the throughput panel of fig:load. Table 6 merges the rows of tab:theory without sensing; Table 7 keeps four schemes of
tab:hetero. Tables 4 and 8 are tab:disp and tab:robust.

Usage: python3 src/make_manuscript_floats.py   -> generated/manuscript_floats.tex  (blocks %%FLOAT name)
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
\nextgroupplot[title={(a) Throughput versus $\beta$, $\Lambda=108$},xmode=log,xmin=0.001,xmax=0.5,xlabel={Sensing fraction $\beta$},ylabel={Throughput (packets/frame)},ymin=30,ymax=92,
 LEG,legend pos=south west]
PA
\nextgroupplot[title={(b) Decomposition for $J=108$},xmode=log,xmin=0.001,xmax=0.5,xlabel={Sensing fraction $\beta$},ylabel={Packets/frame},ymin=0,ymax=42,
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
CAP_MAIN = (r"Throughput for Poisson activity at $\Lambda=108$, $\kappa_0=21\,000$, $\rho=0$~dB and $\delta=0.05$. "
            r"(a) Simulated throughput (markers), approximation (solid) and fixed proportional allocation (dashed). "
            r"(b) Improvement $I$ in \eqref{eq:decomp} for the proposed and posterior-mean proportional allocations, its approximation $\widetilde I$ and the loss $R$ at $J=108$. "
            r"The vertical line indicates the selected sensing fraction. "
            r"(c) Comparison of schemes. Posterior-mean proportional allocation uses the same sensing duration as the proposed scheme. "
            r"Only the scheme with perfect information incurs no overhead. Error bars denote 95\% intervals.")

FIG_ACC = r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}
GROUP
\nextgroupplot[title={(a) Sensing fraction versus load},xmode=log,xmin=0.9,xmax=60,ymin=-0.005,ymax=0.2,scaled y ticks=false,yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2},
 xtick={1,2,4,9,18,36,54},xticklabels={1,2,4,9,18,36,54},xlabel={Mean active devices per cluster $\lambda$},ylabel={Sensing fraction},LEG,legend pos=north east]
PA
\nextgroupplot[title={(b) Approximate sensing threshold},xmode=log,ymode=log,xmin=1000,xmax=200000,ymin=0.8,ymax=110,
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
CAP_ACC = (r"(a) Sensing fractions selected from the grid by simulation (markers) and by the proposed scheme (lines) at $\Lambda=108$, $\kappa_0=21\,000$ and $\delta=0.05$. "
           r"(b) Approximate sensing thresholds from \eqref{eq:common} at $\Lambda=108$. Sensing is preferable below each curve. "
           r"Markers use $\rho=0$~dB and $\delta=0.05$. Filled markers indicate a positive lower 95\% confidence limit for the grid gain. "
           r"(c) Throughput and 95\% intervals for 20 Poisson clusters as demand rises.")

# Table captions. @1, @2, ... are filled with the numbers found by the pattern in the generated caption.
CAP_DISP = (r"Effect of burstiness at $\Lambda=108$. Shape $\nu=\infty$ gives Poisson counts. Dispersion is $D=1+\lambda/\nu$. "
            r"Throughputs and gains are in packets per frame. Simulated gains over fixed proportional allocation include paired 95\% intervals. "
            r"The fixed and predicted values have 95\% half-widths up to @1 and @2, respectively, with only calibration uncertainty included for predictions.")
CAP_THEORY = (r"Proposed and grid-selected sensing fractions $\beta^{\mathrm v}$ and $\beta_{\mathrm{sim}}$ for Poisson counts, $\kappa_0=21\,000$, $\rho=0$~dB and $\delta=0.05$. "
              r"Gains relative to fixed proportional allocation are in packets per frame with paired 95\% intervals. Half-widths without sensing are at most @1. "
              r"The column ``Proportional'' uses posterior-mean proportional allocation. Prediction intervals for \eqref{eq:surrogate} cover Monte Carlo calibration at the selected budget only.")
CAP_HETERO = (r"Zipf traffic with exponent $s$ across 50 clusters at $\Lambda=108$. The minimum service probability is $p_{\min}$. Fixed allocations are evaluated analytically. "
              r"The 95\% half-widths are at most @1 for throughput, @2 for PLR, @3 for Jain's index and @4 for $p_{\min}$, using a bootstrap over test frames for the last two.")
CAP_ROBUST = (r"Throughput of the fixed proportional allocation (Fixed) and paired gain from sensing (Gain) in packets per frame on independent test frames at $\Lambda=108$. "
              r"Both schemes face each perturbation. The proposed scheme retains $\beta=@1$ for $J=20$ and $@2$ for $J=54$. All 95\% half-widths are at most @3.")


def recaption(block, caption, pattern):
    """Replace the caption, carrying over the numbers matched by pattern in the generated caption."""
    start = block.index(r'\caption{') + len(r'\caption{')
    depth, i = 1, start
    while depth:
        depth += (block[i] == '{') - (block[i] == '}')
        i += 1
    m = re.search(pattern, block[start:i - 1])
    if m is None:
        raise ValueError(f'generated caption does not match {pattern!r}')
    for k, v in enumerate(m.groups(), 1):
        caption = caption.replace(f'@{k}', v)
    return block[:start] + caption + block[i - 1:]


def zero_skips(block):
    """The paper prints 0 where the scheme operates without sensing."""
    return re.sub(r'(?<=& )skip(?= &|\\\\)', '0', block)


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
    keep = ('No sensing, proportional', 'No sensing, one-RU floor', 'Common sub-band', 'Known-count rule')  # names in make_figures_v9.py
    rows = []
    for ln in block.strip().split('\n'):
        if '&' in ln and any(k in ln for k in ('No sensing', 'sub-band', 'Per-relay', 'Demand', 'Known-count')):
            if not any(k in ln for k in keep):
                continue
            ln = (ln.replace('No sensing, proportional', 'No sensing').replace('No sensing, one-RU floor', r'Fixed, $N_j\ge1$')
                  .replace('Common sub-band', 'Proposed').replace('Known-count rule', 'Perfect information'))
        rows.append(ln)
    return '\n'.join(rows)


def build(figures_tex):
    b = load_blocks(figures_tex)
    fb, cl = panels(b['fbeta']), panels(b['clusters'])
    sn, de, lo = panels(b['snr'])[0], panels(b['design'])[0], panels(b['load'])[0]
    main = (FIG_MAIN.replace('GROUP', GROUP).replace('LEG', LEG).replace('PA', fb[0]).replace('PB', fb[1])
            .replace('PC', cl[0]).replace('CAP', CAP_MAIN))
    acc = (FIG_ACC.replace('GROUP', GROUP).replace('LEG', LEG).replace('PA', sn).replace('PB', de)
           .replace('PC', lo).replace('CAP', CAP_ACC))
    labels = {
        r'same-budget gain $I$, expected-success alloc.': r'$I$: proposed',
        r'same-budget gain $I$, proportional alloc.': r'$I$: proportional',
        r'surrogate $\widetilde I$ of \eqref{eq:surrogate}': r'Approximation $\widetilde I$',
        r'overhead $R(\beta)$': r'Loss $R(\beta)$',
        r'{Known-count rule': r'{Perfect information',
        r'{Proposed design}': r'{Proposed scheme}',
        r'Same plan, proportional allocation': r'Posterior-mean proportional',
        r'Tuned fixed $\beta': r'Common $\beta',
        r'{Demand-limited \cite{Zhao2023ISAC}, tuned $\beta$}': r'{Adapted from \cite{Zhao2023ISAC}, tuned $\beta$}',
        r'{Demand-limited}': r'{Adapted from \cite{Zhao2023ISAC}, tuned $\beta$}',
        r'Half-frame probing, $\beta=0.5$': r'Half-frame sensing',
        r'Proposed alloc., tuned $\beta$': r'Proposed, tuned $\beta$',
        r'Proportional + access ctrl.': r'Proportional + access control',
        r'simulation: sensing pays': r'simulation: sensing',
        r'simulation: skip': r'simulation: no sensing',
    }
    for old, new in labels.items():
        main, acc = main.replace(old, new), acc.replace(old, new)
    num = r'(\d+\.\d+)'
    theory = recaption(zero_skips(theory_compact(b['theory'])), CAP_THEORY, rf'half-widths of at most {num}')
    disp = recaption(zero_skips(b['disp'].strip()), CAP_DISP, rf'half-widths of at most {num} .*? of at most {num}')
    disp = disp.replace('Gain (sim.) & Gain (pred.)', 'Simulated & Predicted')
    hetero = recaption(hetero_compact(b['hetero']), CAP_HETERO,
                       rf"at most {num} for \$F\$, {num} for the PLR, {num} for Jain's index and {num} for")
    robust = b['robust'].strip()
    fixed_hw, gain_hw = re.search(rf'at most {num} for the no-sensing throughputs and, paired, {num} for the gains', robust).groups()
    robust = recaption(robust, CAP_ROBUST.replace('@3', max(fixed_hw, gain_hw, key=float)),
                       rf'\\beta={num}\$ for \$J=20\$, \${num}\$ for \$J=54\$')
    robust = robust.replace('No sens. & Gain & No sens. & Gain', 'Fixed & Gain & Fixed & Gain').replace('neighbors', 'neighbours')
    return dict(main=main, theory=theory, acc=acc, disp=disp, hetero=hetero, robust=robust)


if __name__ == '__main__':
    floats = build(os.path.join(GEN, 'figures_v9.tex'))
    path = os.path.join(GEN, 'manuscript_floats.tex')
    with open(path, 'w') as fh:
        for k, v in floats.items():
            fh.write(f'%%FLOAT {k}\n{v}\n')
    print('wrote', path)
