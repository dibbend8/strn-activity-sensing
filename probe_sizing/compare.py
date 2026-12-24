"""Reproduce the count-accuracy comparison from the packaged results.
Run: python3 compare.py
Or: python3 compare.py path/to/code/results
Optional: python3 compare.py path/to/code/results --export
This calculation reads summaries only. It never imports or runs the simulator.
The Gaussian midpoint proxy follows Rech et al. (2023), arXiv:2304.12057,
Eq. (11). The 95th percentile, training, fallback, and common grid are
adaptations for unbounded Poisson counts and a finite probe budget.
"""
from fractions import Fraction
from pathlib import Path
import sys, json, math, csv
from statistics import fmean

js = (2,3,4,6,9,12,18,27,36,54,108)
summary=Path(__file__).with_name('probe_summary.csv')

def extract(records):
    rows = {c['J']:c for c in records['cases'] if c['sweep']=='clusters' and abs(c['Lam']-108)<1e-8}
    assert set(rows)==set(js)
    for j,c in rows.items():
        assert c['rho_db']==0 and c['kappa0']==21000 and c['delta']==.05
        assert c['model']=='poisson' and all(abs(v-108/j)<1e-8 for v in c['lam'])
    return rows

def qpois(lam, q):
    n = 0
    term = cdf = math.exp(-lam)
    while cdf < q:
        n += 1
        term *= lam/n
        cdf += term
    return n

def rule(j, quantile):
    load = qpois(108/j,quantile)
    def proxy(b):
        k = int(Fraction(str(b))*21000/j)
        return math.erfc(math.sqrt(k)/(2*math.sqrt(2)*(load+1)))
    return [(b,proxy(b)) for b in grid['params']['beta_grid'] if b>0 and f'util|{b}' in g[j]['train']]

def val(j,b,s='train'):
    return g[j][s][f'util|{b}']

def plan(rules,t):
    out = []
    for j in js:
        b = next((b for b,e in rules[j] if e<=t),0.)
        if val(j,b)<=val(j,0.): b=0.
        out.append(b)
    return out

def score(seq, data='train'):
    return fmean(val(j,b,data) for j,b in zip(js,seq))

def proposed(j):
    b=d[j]['beta_v9']
    return d[j]['test'][f'util|{b}']

if len(sys.argv)>1:
    root=Path(sys.argv[1])
    grid = json.loads((root/'results_v8'/'results.json').read_text())
    design = json.loads((root/'main_v9.json').read_text())
    g,d=extract(grid),extract(design)
    assert grid['params']['n_train']==10000 and grid['params']['n_test']==20000
    if '--export' in sys.argv:
        with summary.open('w',newline='') as fp:
            out=csv.writer(fp)
            out.writerow(('J','beta_grid','train_grid','test_grid','sd_grid','beta_plan','test_plan','sd_plan','exact_static'))
            for j in js:
                bb=d[j]['beta_v9']
                for b in grid['params']['beta_grid']:
                    if f'util|{b}' in g[j]['train']:
                        out.writerow((j,b,val(j,b,'train'),val(j,b,'test'),g[j]['test_sd'][f'util|{b}'],bb,proposed(j),d[j]['test_sd'][f'util|{bb}'],g[j]['static_exact']['integer_prior']['throughput']))
else:
    grid={'params':{}}
    g,d,bs={},{},set()
    with summary.open() as fp:
        for row in csv.DictReader(fp):
            j=int(row['J'])
            b=float(row['beta_grid'])
            bs.add(b)
            k=f'util|{b}'
            c=g.setdefault(j,{'train':{},'test':{},'test_sd':{},'static_exact':{'integer_prior':{'throughput':float(row['exact_static'])}}})
            c['train'][k]=float(row['train_grid'])
            c['test'][k]=float(row['test_grid'])
            c['test_sd'][k]=float(row['sd_grid'])
            bb=float(row['beta_plan'])
            d[j]={'beta_v9':bb,'test':{'util|0.0':c['test']['util|0.0'],f'util|{bb}':float(row['test_plan'])},'test_sd':{f'util|{bb}':float(row['sd_plan'])}}
    grid['params']['beta_grid']=sorted(bs)
    assert set(g)==set(js)
for j in js:
    assert abs(val(j,0.,'test')-d[j]['test']['util|0.0'])<1e-8
for q in (.95,.90,.99):
    rules = {j:rule(j,q) for j in js}
    # Every distinct plan occurs either at threshold 0 (all skip)
    # or at a positive error breakpoint. Ties favor the smaller target.
    thresholds = sorted({0.}|{e for r in rules.values() for b,e in r})
    t = max(thresholds,key=lambda t:score(plan(rules,t)))
    seq = plan(rules,t)
    print(f'quantile={q:.2f}  target={t:.8f}  mean train={score(seq):.5f}  mean test={score(seq,"test"):.5f}')
    if q==.95:
        print('J   q   beta_acc  Facc    hw_acc  beta_new Fnew    hw_new  Fstatic_exact')
        for j,b in zip(js,seq):
            fac = 1.96/math.sqrt(20000)
            oldhw = fac*g[j]['test_sd'][f'util|{b}']
            newhw = fac*d[j]['test_sd'][f'util|{d[j]["beta_v9"]}']
            print(f'{j:3} {qpois(108/j,q):3}  {b:8.4f} {val(j,b,"test"):7.3f} {oldhw:7.4f}  {d[j]["beta_v9"]:7.4f} {proposed(j):7.3f} {newhw:7.4f} {g[j]["static_exact"]["integer_prior"]["throughput"]:10.3f}')
        print('Common target .10 feasible J:',[j for j,r in rules.items() if min(e for b,e in r)<=.1])
print(f'Mean proposed={fmean(proposed(j) for j in js):.5f}  exact static={fmean(g[j]["static_exact"]["integer_prior"]["throughput"] for j in js):.5f}')

# Same grid and allocation objective with a freely selected fraction per case.
best=[max((b for b in grid['params']['beta_grid'] if f'util|{b}' in g[j]['train']),key=lambda b:val(j,b)) for j in js]
print(f'Per-case training-selected grid, mean test={score(best,"test"):.5f}')
print('J  best_beta  test_mean  95%_halfwidth')
for j,b in zip(js,best):
    print(f'{j:3} {b:.4f} {val(j,b,"test"):.5f} {1.96*g[j]["test_sd"][f"util|{b}"]/math.sqrt(20000):.5f}')
