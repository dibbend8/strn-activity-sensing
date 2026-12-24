"""Reproduction check for the stored results.

1. Reports the Python, NumPy, SciPy and Numba versions against requirements.txt.
2. Runs the unit tests of the simulator (src/test_simulator.py).
3. Reruns a sample of configurations from scratch with their fixed seeds and compares every stored number:
   Version 10 main sweep (src/run_main_v9.py, results/main_v9.json) and Version 8 grid simulations
   (src/run_experiments.py, results/results_v8/results.json).
4. Regenerates the figure and table blocks and the number macros from the stored raw results
   (src/make_figures_v9.py) and compares them byte for byte with generated/.
5. Rebuilds the compact Section 5 floats (src/make_manuscript_floats.py) and compares them with
   generated/manuscript_floats.tex. With --manuscript FILE, also looks for them in that TeX source.

Usage: python3 check_reproduction.py [--cases sid:cid,sid:cid,...] [--skip-v8]
Nothing in results/ or generated/ is modified; reruns write to a temporary directory.
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, 'src')
RES = os.path.join(ROOT, 'results')
GEN = os.path.join(ROOT, 'generated')
MS = None
TMP = tempfile.mkdtemp(prefix='isac_v10_check_')
os.environ['ISAC_OUT'] = TMP            # runners write here, never into results/
sys.path.insert(0, SRC)

# default sample: nominal J=108, J=27, bursty J=3 nu=1, skewed Zipf s=1.5 (per-relay plan), -5 dB J=108, delta=0 J=3
DEFAULT_V9 = '1:10,1:7,4:3,5:3,2:10,8:0'
DEFAULT_V8 = '1:0'
IGNORE = {'secs', 'runtime_s', 'wall_seconds', 'repro'}
ATOL, RTOL = 1e-10, 1e-10
failures = []


def report(ok, msg):
    print(('PASS  ' if ok else 'FAIL  ') + msg, flush=True)
    if not ok:
        failures.append(msg)


def compare(a, b, path=''):
    """List of mismatches between two JSON-like objects (strict structure/discrete values; atol=rtol=1e-10 for floating-point results)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                out.append(f'{path}/{k}: missing')
            else:
                out += compare(a[k], b[k], f'{path}/{k}')
    elif isinstance(a, list) and isinstance(b, list):
        # Task completion order depends on multiprocessing; identities do not.
        if a and b and all(isinstance(v, dict) and 'kind' in v for v in a + b):
            fields = ('kind', 'J', 'Lam', 'family', 'low_db', 'high_db', 'index', 'task', 'rdb')
            key = lambda v: tuple(str(v.get(k, '')) for k in fields)
            a, b = sorted(a, key=key), sorted(b, key=key)
        if len(a) != len(b):
            out.append(f'{path}: length {len(a)} vs {len(b)}')
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += compare(x, y, f'{path}[{i}]')
    elif isinstance(a, bool) or isinstance(b, bool):
        if type(a) is not type(b) or a != b:
            out.append(f'{path}: {a!r} vs {b!r}')
    elif isinstance(a, int) or isinstance(b, int):
        if type(a) is not type(b) or a != b:
            out.append(f'{path}: {a!r} vs {b!r}')
    elif isinstance(a, float) or isinstance(b, float):
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or not (
                math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)):
            out.append(f'{path}: {a!r} vs {b!r}')
    elif a != b:
        out.append(f'{path}: {a!r} vs {b!r}')
    return out


def versions():
    import numpy, scipy
    try:
        import numba
        nb = numba.__version__
    except ImportError:
        nb = 'not installed'
    have = dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, numba=nb)
    want = {}
    for ln in open(os.path.join(ROOT, 'requirements.txt')):
        ln = ln.split('#')[0].strip()
        if '==' in ln:
            k, v = ln.split('==')
            want[k.strip().lower()] = v.strip()
    print('environment:', have)
    for k in ('numpy', 'scipy', 'numba'):
        if k in want and have[k] != want[k]:
            print(f'WARN  {k} {have[k]} differs from the pinned {want[k]}; random streams or rounding may differ', flush=True)


def unit_tests():
    t0 = time.time()
    r = subprocess.run([sys.executable, '-m', 'unittest', 'test_simulator'], cwd=SRC, capture_output=True, text=True)
    report(r.returncode == 0, f'unit tests of the simulator ({time.time() - t0:.0f} s)')
    if r.returncode:
        print(r.stderr[-2000:])


def rerun_v9(spec):
    import run_main_v9 as M
    from run_experiments import case_list
    stored = {(c['sid'], c['cid']): c for c in json.load(open(os.path.join(RES, 'main_v9.json')))['cases']}
    cases = {(c['sid'], c['cid']): c for c in case_list()}
    for item in spec.split(','):
        sid, cid = map(int, item.split(':'))
        t0 = time.time()
        rec = json.loads(json.dumps(M.run_case(cases[(sid, cid)]), default=float))
        diff = compare(rec, stored[(sid, cid)])
        c = stored[(sid, cid)]
        report(not diff, f"Version 10 rerun {c['sweep']} J={c['J']} load={c['Lam']:g} (sid={sid}, cid={cid}): "
                         f"{'all stored numbers agree within numerical tolerance' if not diff else str(len(diff)) + ' mismatches, e.g. ' + diff[0]}"
                         f" ({time.time() - t0:.0f} s)")


def rerun_v8(spec):
    import run_experiments as E
    stored = {(c['sid'], c['cid']): c for c in json.load(open(os.path.join(RES, 'results_v8', 'results.json')))['cases']}
    cases = {(c['sid'], c['cid']): c for c in E.case_list()}
    for item in spec.split(','):
        sid, cid = map(int, item.split(':'))
        t0 = time.time()
        rec = json.loads(json.dumps(E.run_case(cases[(sid, cid)]), default=float))
        diff = compare(rec, stored[(sid, cid)])
        c = stored[(sid, cid)]
        report(not diff, f"Version 8 grid rerun {c['sweep']} J={c['J']} (sid={sid}, cid={cid}): "
                         f"{'all stored numbers agree within numerical tolerance' if not diff else str(len(diff)) + ' mismatches, e.g. ' + diff[0]}"
                         f" ({time.time() - t0:.0f} s)")


def regenerate():
    gen = os.path.join(TMP, 'generated')
    os.makedirs(gen)
    env = dict(os.environ, ISAC_GEN=gen, ISAC_RES=RES)
    r = subprocess.run([sys.executable, os.path.join(SRC, 'make_figures_v9.py')], env=env, capture_output=True, text=True)
    report(r.returncode == 0, 'make_figures_v9.py runs on the stored raw results')
    if r.returncode:
        print(r.stderr[-2000:])
        return
    for f in ('figures_v9.tex', 'claim_macros_v9.tex', 'summary_v9.json'):
        same = (not compare(json.load(open(os.path.join(gen, f))), json.load(open(os.path.join(GEN, f))))) if f.endswith('.json') else (open(os.path.join(gen, f), 'rb').read() == open(os.path.join(GEN, f), 'rb').read())
        report(same, f'regenerated generated/{f} agrees')
    import make_manuscript_floats as MF
    floats = MF.build(os.path.join(gen, 'figures_v9.tex'))
    stored = open(os.path.join(GEN, 'manuscript_floats.tex')).read()
    for k, v in floats.items():
        report(v in stored, f'float "{k}" agrees with generated/manuscript_floats.tex')
    if MS is None:
        return
    if not os.path.exists(MS):
        report(False, f'manuscript not found at {MS}')
        return
    ms = open(MS).read()
    for k, v in floats.items():
        report(v in ms, f'Section 5 float "{k}" appears verbatim in the manuscript')
    macros = [ln.strip() for ln in open(os.path.join(gen, 'claim_macros_v9.tex')) if ln.startswith('\\newcommand')]
    missing = [m for m in macros if m not in ms]
    report(not missing, f'all {len(macros)} result macros used by the manuscript match the regenerated values'
                        + (f' (missing: {missing[:3]})' if missing else ''))


def compare_dir(d):
    """Compare a full rerun (reproduce_all.sh OUT) with the stored results and generated files."""
    pairs = [(os.path.join(d, 'results_v8', 'results.json'), os.path.join(RES, 'results_v8', 'results.json'))]
    pairs += [(os.path.join(d, f), os.path.join(RES, f)) for f in ('supplementary_v8.json', 'allocator_validation.json', 'main_v9.json',
              'supp_v9.json', 'curves_v9.json', 'extra_ci_v9.json', 'grid_surrogate_v9.json', 'section4_numbers.json',
              'report_quantization_v10.json')]
    for new, old in pairs:
        if not os.path.exists(new):
            report(False, f'{new} missing')
            continue
        if not os.path.exists(old):
            report(False, f'{old} missing')
            continue
        diff = compare(json.load(open(new)), json.load(open(old)))
        report(not diff, f'{os.path.relpath(old, ROOT)} reproduced' + ('' if not diff else f': {len(diff)} mismatches, e.g. {diff[0]}'))
    for f in ('figures_v9.tex', 'claim_macros_v9.tex', 'summary_v9.json'):
        new = os.path.join(d, 'generated', f)
        same = os.path.exists(new) and ((not compare(json.load(open(new)), json.load(open(os.path.join(GEN, f))))) if f.endswith('.json') else (open(new, 'rb').read() == open(os.path.join(GEN, f), 'rb').read()))
        report(same, f'generated/{f} reproduced')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cases', default=DEFAULT_V9, help='Version 10 configurations to rerun, as sid:cid pairs')
    ap.add_argument('--v8-cases', default=DEFAULT_V8, help='Version 8 grid configurations to rerun')
    ap.add_argument('--skip-v8', action='store_true')
    ap.add_argument('--skip-reruns', action='store_true', help='check tests and generated artifacts without rerunning simulations')
    ap.add_argument('--manuscript', default=MS, help='optional TeX source in which to look for the generated floats')
    ap.add_argument('--compare', metavar='DIR', help='only compare a full rerun in DIR (reproduce_all.sh) with the stored files')
    a = ap.parse_args()
    globals()["MS"] = a.manuscript
    t0 = time.time()
    if a.compare:
        compare_dir(a.compare)
        print(f'\n{len(failures)} failure(s)')
        sys.exit(1 if failures else 0)
    versions()
    unit_tests()
    if not a.skip_reruns:
        rerun_v9(a.cases)
        if not a.skip_v8:
            rerun_v8(a.v8_cases)
    regenerate()
    print(f'\n{len(failures)} failure(s); {time.time() - t0:.0f} s; temporary outputs in {TMP}')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
