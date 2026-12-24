"""Fixed-plan posterior-versus-plug-in allocation ablation and host timing.

No plan, estimator, or allocator parameter is selected on these test frames.
Run with the interpreter/environment documented in the JSON provenance.
Only writes under --output (defaults beside this script).
"""
import argparse, hashlib, inspect, json, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import gamma

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC.glob('*.py'))}


def stats(x):
    x = np.asarray(x, float)
    return {'mean': float(x.mean()), 'ci95_half_width': float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))}


def posterior_map(A, K, lam, sim, chunk=200):
    """Smallest posterior mode, same support/prior/gamma likelihood as production."""
    L = sim.support_size(lam)
    grid = np.arange(L+1)
    lp = sim.prior_logpmf(grid, lam)
    out = np.empty(A.shape, int)
    for lo in range(0, len(A), chunk):
        ab = A[lo:lo+chunk]
        logp = lp[None, :, :] - K * (ab[:, :, None] / (1+grid)[None, None, :]
                                               + np.log1p(grid)[None, None, :])
        out[lo:lo+chunk] = np.argmax(logp, axis=2)
    return out


def main():
    global SRC
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, default=Path(os.environ.get('ISAC_SRC', str(SRC))),
                    help='Directory containing the source snapshot to reproduce (for example Version11 code/src)')
    ap.add_argument('--frames', type=int, default=20000)
    ap.add_argument('--timing-calls', type=int, default=300)
    ap.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = ap.parse_args()
    SRC = args.source.resolve()
    sys.path.insert(0, str(SRC))
    before = hashes()
    import isac_ra_sim as sim
    import numba
    hardware = [platform.machine(), platform.processor(), str(os.cpu_count()), str(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'))]
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except ImportError:
        pools = None
    output = {
      'experiment': 'fixed_plan_posterior_vs_integer_point_estimate_utility',
      'source_sha256': before,
      'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'environment': {'python': sys.version, 'executable': sys.executable, 'numpy': np.__version__,
        'scipy': scipy.__version__, 'numba': numba.__version__, 'platform': platform.platform(),
        'hardware': dict(zip(['model','cpu','logical_cpus','memory_bytes'],hardware)),
        'thread_limits': {k: os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS']},
        'threadpool_info': pools},
      'methods': {
        'true_model': 'Independent Poisson counts with total mean108; gamma energy with rho1, integerK; conditional expected singleton throughput h(M,N).',
        'posterior_utility': 'Production util_alloc with full finite-posterior utilities, majorant allocation, improving transfers and numerical-tail-aware posterior static safeguard.',
        'rounded_mean_plugin': 'mhat=floor(E[M|A]+0.5); same oracle_util_alloc majorant and improving-transfer machinery on h(mhat,n), with static safeguard evaluated on h(mhat,n).',
        'map_plugin': 'Smallest maximizer of the same finite-support posterior; same oracle_util_alloc and own h(mhat,n) static safeguard.',
        'posterior_mean_proportional': 'Largest-remainder allocation proportional to E[M|A], as in the paper.',
        'raw_proportional': 'Largest-remainder allocation proportional to max(A-1,0), as in the paper.',
        'fixed_plans': 'Previously published designs K27 atJ108 andK17 atJ432. No tuning or model selection on these independent new seeds.',
        'intervals': 'Pointwise normal-approximation95% intervals on paired per-frame differences; no simultaneous-coverage claim.',
        'timing': 'After warming both cases, consecutive single-frame production util_alloc calls include posterior formation, numerical-tail bound, utility, majorant, refinement and safeguard. Exclude startup/JIT, probe formation, receiver hardware, serialization and local grant. OS scheduling and other processes are uncontrolled; host latency is not a worst-case/onboard latency guarantee.'
      }, 'cases': []}
    start = time.perf_counter()
    for J,K,seed in [(108,27,918108),(432,17,918432)]:
        lam = np.full(J, 108/J); Kv = np.full(J,K); beta = J*K/21000
        kw = {'kappa0':21000} if 'kappa0' in inspect.signature(sim.budget).parameters else {}
        Q = sim.budget(beta,210,.05,**kw)
        assert Q == {108:170,432:126}[J]
        rng = np.random.default_rng(seed)
        M = sim.traffic(rng,lam,args.frames)
        A = gamma.ppf(rng.random((args.frames,J)),K,scale=(1+M)/K)
        mean = sim.posterior_mean(A,K,1,lam,chunk=200)
        mode = posterior_map(A,K,lam,sim)
        static = sim.lr_alloc(lam[None,:],Q)[0]
        Ns = {
          'posterior_utility':sim.util_alloc(A,Kv,1,lam,'poisson',5,Q),
          'rounded_mean_plugin':sim.oracle_util_alloc(np.floor(mean+.5).astype(int),Q,static_allocation=static),
          'map_plugin':sim.oracle_util_alloc(mode,Q,static_allocation=static),
          'posterior_mean_proportional':sim.lr_alloc(mean,Q),
          'raw_proportional':sim.lr_alloc(np.maximum(A-1,0),Q)}
        F = {name:sim.h_exact(M,N).sum(1) for name,N in Ns.items()}
        result = {'J':J,'lambda':108/J,'K':K,'beta':beta,'Q':Q,'seed':seed,'frames':args.frames,
          'throughput':{name:stats(f) for name,f in F.items()},
          'posterior_advantage':{name:stats(F['posterior_utility']-f) for name,f in F.items() if name!='posterior_utility'},
          'budget_conservation':{name:bool(np.all(N.sum(1)==Q)) for name,N in Ns.items()}}
        # Warm compilation/cache before individual frame timing.
        sim.util_alloc(A[:1],Kv,1,lam,'poisson',5,Q)
        elapsed = []
        for i in range(args.timing_calls):
            idx = i % args.frames
            t0 = time.perf_counter_ns()
            sim.util_alloc(A[idx:idx+1],Kv,1,lam,'poisson',5,Q)
            elapsed.append((time.perf_counter_ns()-t0)/1e6)
        result['single_frame_runtime_ms'] = {'calls':len(elapsed),'mean':float(np.mean(elapsed)),
          'median':float(np.median(elapsed)), 'p95':float(np.percentile(elapsed,95)),
          'p99':float(np.percentile(elapsed,99)), 'min':min(elapsed),'max':max(elapsed),
          'all_samples':elapsed}
        output['cases'].append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='single_frame_runtime_ms'}),flush=True)
        args.output.write_text(json.dumps(output,indent=2)+'\n')
        del Ns,F,M,A,mean,mode
    output['source_unchanged_during_run'] = hashes() == before
    output['wall_seconds'] = time.perf_counter()-start
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    if not output['source_unchanged_during_run']:
        raise RuntimeError('Source changed during run; repeat with a frozen source snapshot')

if __name__ == '__main__':
    main()
