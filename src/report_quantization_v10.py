"""Paired throughput check of float32 energy reports, retaining float64 computation.

Uses the nominal and the sparsest main-study plans on their held-out seeds. This
is an empirical sensitivity check, not a uniform quantization-error guarantee.
"""
import os
import numpy as np

from v9common import OUT, sim, load_json, save_json, paired
from reproducibility import provenance


def check_case(case):
    lam = np.asarray(case['lam'])
    beta = case['beta_v9']
    params = dict(C=210, delta=case['delta'], kappa0=case['kappa0'],
                  rho_db=case['rho_db'], model=case['model'], r_nb=case['r_nb'],
                  schemes=('util', 'bayes'))
    reference, _ = sim.evaluate(lam, case['test_seed'], sim.N_TEST, [0, beta], **params)
    for scheme in ('util', 'bayes'):
        assert np.isclose(reference[(scheme, beta)].mean(), case['test'][f'{scheme}|{beta}'],
                          rtol=1e-10, atol=1e-10), 'Quantization reference must reproduce the main run'
    original_util, original_mean = sim.util_alloc, sim.posterior_mean
    max_relative_error = 0.0

    def rounded(A):
        nonlocal max_relative_error
        out = np.asarray(A, np.float32).astype(float)
        relative = np.abs(out - A) / np.maximum(np.abs(A), np.finfo(float).tiny)
        max_relative_error = max(max_relative_error, float(relative.max(initial=0)))
        return out

    def quantized_util(A, *args, **kw):
        return original_util(rounded(A), *args, **kw)

    def quantized_mean(A, *args, **kw):
        return original_mean(rounded(A), *args, **kw)

    sim.util_alloc, sim.posterior_mean = quantized_util, quantized_mean
    try:
        quantized, _ = sim.evaluate(lam, case['test_seed'], sim.N_TEST, [0, beta], **params)
    finally:
        sim.util_alloc, sim.posterior_mean = original_util, original_mean
    return dict(sid=case['sid'], cid=case['cid'], J=case['J'], beta=beta,
                test_seed=case['test_seed'], frames=sim.N_TEST,
                report_format='IEEE-754 binary32, decoded into float64',
                maximum_relative_report_error=max_relative_error,
                comparisons={scheme: dict(paired(reference[(scheme, beta)], quantized[(scheme, beta)]),
                    frames_with_changed_throughput=int(np.count_nonzero(reference[(scheme, beta)] != quantized[(scheme, beta)])))
                    for scheme in ('util', 'bayes')})


def main():
    cases = load_json(os.path.join(OUT, 'main_v9.json'))['cases']
    selected = [next(c for c in cases if (c['sid'], c['cid']) == key)
                for key in ((1, 10), (9, 1))]
    results = []
    for case in selected:
        result = check_case(case)
        results.append(result)
        print(result, flush=True)
    save_json(dict(version=10, provenance=provenance(__file__), results=results),
              os.path.join(OUT, 'report_quantization_v10.json'))


if __name__ == '__main__':
    main()
