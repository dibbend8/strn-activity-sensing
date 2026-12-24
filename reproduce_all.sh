#!/usr/bin/env bash
# Full rerun of the main simulation study (98 configurations and supporting runs) from the fixed seeds.
# The separate diagnostics are listed in README.md.
# Usage: bash reproduce_all.sh [OUTDIR] [NPROC]     (default OUTDIR=rerun, NPROC=2)
# Writes everything into OUTDIR; results/ and generated/ are never modified. At the end the rerun is compared,
# number by number, with the stored results and byte by byte with the stored generated blocks.
# Run time depends on the direct-posterior workload and worker count. Checkpoints record source hashes.
set -euo pipefail
cd "$(dirname "$0")"
OUT="$(mkdir -p "${1:-rerun}" && cd "${1:-rerun}" && pwd)"
NPROC="${2:-2}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export ISAC_NPROC="$NPROC"
PYTHON="${PYTHON:-python3}"
export ISAC_OUT="$OUT" ISAC_IN="$OUT" ISAC_RES="$OUT" ISAC_GEN="$OUT/generated"
mkdir -p "$OUT/generated"

"$PYTHON" -m unittest discover -s src -p 'test_simulator.py'
"$PYTHON" -m unittest test_reproduction.py                     # simulator unit tests
"$PYTHON" src/run_experiments.py "$OUT/results_v8" all "$NPROC"                  # 1. grid simulations of the 98 configurations
"$PYTHON" src/supplementary_experiments.py "$OUT/results_v8/results.json" "$OUT" --nproc "$NPROC"  # 2. Version 8 supplementary tasks
"$PYTHON" src/allocator_validation.py "$OUT/allocator_validation.json"           # 3. allocation versus the exact optimum
"$PYTHON" src/run_main_v9.py "$NPROC"                                            # 4. Version 9 design on the 98 configurations
"$PYTHON" src/run_supp_v9.py "$NPROC"                                            # 5. unequal SNR, refined scans, mismatch, slot level
"$PYTHON" src/run_curves_v9.py "$NPROC"                                          # 6. design and surrogate curves of the figures
"$PYTHON" src/run_extra_ci_v9.py                                                 # 7. extra paired and bootstrap intervals
"$PYTHON" src/grid_surrogate_v9.py                                               #    surrogate on the probe-fraction grid
"$PYTHON" src/report_quantization_v10.py
"$PYTHON" src/section4_numbers.py                                                # 8. numbers quoted in Section 4
"$PYTHON" src/make_figures_v9.py                                                 # 9. figure and table blocks, number macros
"$PYTHON" src/make_manuscript_floats.py                                          # 10. compact Section 5 floats
if [[ "${ISAC_COMPARE:-1}" == "1" ]]; then
  "$PYTHON" check_reproduction.py --compare "$OUT"
fi
