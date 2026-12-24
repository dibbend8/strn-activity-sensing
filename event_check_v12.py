"""Fresh final-engine slot-level validation, including J=108 and J=432.

Run: python event_check_v12.py
Historical V10 records are read only and copied with provenance for comparison.
Five historical cases are replayed; two published fixed sparse plans are added.
All seven cases use 5,000 frames. No policy is selected on these test frames.
"""
from pathlib import Path
import hashlib
import json
import platform
import sys
import time
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import isac_ra_sim as S


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    start = time.perf_counter()
    engine = ROOT / "src/isac_ra_sim.py"
    initial_sha = sha(engine)
    historical_path = ROOT / "results/supp_v9.json"
    old = json.loads(historical_path.read_text())
    old_rows = [r for rec in old["results"] if rec["kind"] == "event" for r in rec["rows"]]
    cases = [(r["J"], r["beta"], r["seed"], r) for r in old_rows]
    cases += [(108, 108 * 27 / 21000, 121081, None),
              (432, 432 * 17 / 21000, 124321, None)]
    result = dict(
        revision=12, frames_per_case=5000, total_mean_load=108,
        C=210, delta=0.05, kappa0=21000, rho_db=0,
        method="Independent per-device slot choices and singleton tally, paired against h(M,N) on the same traffic/probes/allocation",
        scope="Access tally validation under the model, not receiver/timing validation or proof of surrogate accuracy; plans fixed before testing",
        intervals="Pointwise paired normal-approximation 95% intervals; no simultaneous-coverage claim",
        historical_source=dict(path="results/supp_v9.json", sha256=sha(historical_path),
                               version=old["version"], provenance=old["provenance"], rows=old_rows),
        provenance=dict(script_sha256=sha(__file__), simulator_sha256=initial_sha,
                        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        cases=[],
    )
    for J, beta, seed, previous in cases:
        t0 = time.perf_counter()
        K = S.equal_K(beta, J, 21000)
        Q = S.budget(beta, 210, .05, 21000)
        if J == 108:
            assert K == 27 and Q == 170
        if J == 432:
            assert K == 17 and Q == 126
        e, f = S.event_level(np.full(J, 108/J), seed, 5000, beta, 210, .05, 21000, 0)
        assert np.all(np.isfinite(e)) and np.all(np.isfinite(f))
        assert np.min(e) >= 0 and np.max(e) <= Q
        assert np.min(f) >= 0 and np.max(f) <= Q + 1e-10
        d = e - f
        mean = float(d.mean())
        half = float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))
        row = dict(J=J, beta=beta, K=K, Q=Q, seed=seed, frames=5000,
                   event=float(e.mean()), formula=float(f.mean()),
                   difference=mean, paired_ci95_half_width=half,
                   pointwise_interval_contains_zero=bool(abs(mean) <= half),
                   seconds=time.perf_counter() - t0,
                   kind="historical_case_replayed" if previous else "additional_published_fixed_plan")
        if previous:
            row["change_from_historical_event_mean"] = row["event"] - previous["event"]
            row["change_from_historical_formula_mean"] = row["formula"] - previous["formula"]
        result["cases"].append(row)
        print(json.dumps(row), flush=True)
        assert sha(engine) == initial_sha
        result["provenance"]["elapsed_seconds"] = time.perf_counter() - start
        (ROOT / "results/events_v12.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Complete: seven cases; historical records preserved; engine hash unchanged.", flush=True)


if __name__ == "__main__":
    main()
