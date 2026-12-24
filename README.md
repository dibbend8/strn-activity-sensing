# Activity sensing and resource allocation for random access in satellite–terrestrial relay networks

Simulation code and stored results for the paper

> S. Bhardwaj and D. Roy, "Activity Sensing and Resource Allocation for Random Access in Satellite–Terrestrial Relay Networks," manuscript, 2026.

Each relay measures the total energy of probes sent by its active devices. A coordinator uses these measurements to divide the slots of a frame among the relays, and the devices then contend by slotted ALOHA. The code chooses how long to sense, simulates the resulting throughput, and compares it with fixed allocations that use no sensing. All traffic and measurements are synthetic.

## Setup

Python 3.12 or later is needed.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The main simulation results were produced with Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1 and Numba 0.60.0 on Linux. The computation times in `results/allocation_timing_apple_m1.json` were measured on an Apple M1 with Python 3.13.14, NumPy 2.5.3, SciPy 1.18.1 and Numba 0.68.0. Most files in `results/` record the versions used. Seeds are fixed, but other library versions can change results in the last digits.

Numba compiles two functions of the slot allocation to machine code. If it is not installed, the simulator runs the same functions in ordinary Python, which takes longer.

## Quick checks

```sh
python3 table2_bound.py          # Table 2, computed directly
python3 summarize_cases.py       # Table 5 and the statistics over the 98 configurations
python3 probe_sizing/compare.py  # sensing chosen by count accuracy (Section 5.4)
python3 check_reproduction.py    # unit tests, seven configurations rerun from their seeds, figures and tables rebuilt
```

The first three read stored results or evaluate formulas and take seconds. The last one takes several minutes.

## Full rerun

```sh
bash reproduce_all.sh rerun 8    # output folder, number of worker processes
```

This repeats the main study from the seeds, writes to `rerun/`, and compares every number with `results/`. Each configuration uses 10,000 calibration draws, 10,000 training frames and 20,000 test frames. The stored run took 67 minutes on a Linux workstation with up to 16 workers.

The remaining diagnostics are run separately. Each writes a JSON file, so give a new output name where the script accepts one, or keep a copy of `results/`.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 calibration_stability_v12.py --output calibration_new.json
python3 event_check_v12.py
python3 overload_check_v12.py
python3 diagnostics/focused_allocation_ablation.py --output ablation_new.json
```

## Where each result comes from

| Paper | Script | Stored result |
|---|---|---|
| Table 2, sufficient condition | `table2_bound.py` | printed |
| Figures 3 and 4 | `src/run_experiments.py`, `src/run_main_v9.py`, `src/run_curves_v9.py`, `src/make_figures_v9.py`, `src/make_manuscript_floats.py` | `results/results_v8/results.json`, `results/main_v9.json`, `results/curves_v9.json`, `generated/manuscript_floats.tex` |
| Tables 4, 6 and 7 | `src/run_main_v9.py`, `src/run_extra_ci_v9.py`, `src/make_manuscript_floats.py` | `results/main_v9.json`, `results/extra_ci_v9.json`, `generated/manuscript_floats.tex` |
| Table 5 and the counts over 98 configurations | `summarize_cases.py` | `results/simulation_cases.csv` |
| Table 8 and unequal SNR | `src/run_supp_v9.py`, `src/make_manuscript_floats.py` | `results/supp_v9.json`, `generated/manuscript_floats.tex` |
| Section 5.1, slot-by-slot validation | `event_check_v12.py` | `results/events_v12.json` |
| Section 5.4, sensing chosen by count accuracy | `probe_sizing/compare.py` | `probe_sizing/comparison.txt` |
| Section 5.5, single-count allocation rules | `diagnostics/focused_allocation_ablation.py` | `results/focused_allocation_ablation.json` |
| Section 5.7, repeated calibration | `calibration_stability_v12.py` | `results/calibration_stability_v12.json` |
| Section 5.10, comparison with the exact optimum | `src/allocator_validation.py`, `overload_check_v12.py` | `results/allocator_validation.json`, `results/overload_v12.json` |
| Section 5.10, 32-bit reports | `src/report_quantization_v10.py` | `results/report_quantization_v10.json` |
| Section 5.10, computation time on an Apple M1 | `diagnostics/focused_allocation_ablation.py` | `results/allocation_timing_apple_m1.json` |

Figures 3 and 4 and Tables 4, 6, 7 and 8 appear in `generated/manuscript_floats.tex` with the labels and captions of the paper. The file `generated/figures_v9.tex` holds the working versions from which they are built, and some of its labels differ. For example, "Demand-limited" there is the scheme adapted from Zhao et al.

The core model is in `src/isac_ra_sim.py`, and the choice of sensing duration is in `src/design_v9.py`. Suffixes such as `v8`, `v9` and `v12` mark the stage at which an experiment was added. They are kept because the stored results record a hash of each source file.

Computation times depend on the machine and will not repeat exactly.

## Citation

See `CITATION.cff`.
