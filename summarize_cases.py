"""Statistics quoted over the 98 configurations, and the rows of Table 5.

Reads results/ only and runs no simulation.
Usage: python3 summarize_cases.py [--write results/simulation_cases.csv]
"""
import argparse
import csv
import io
import json
from pathlib import Path

from case_analysis import analyze_cases

ROOT = Path(__file__).resolve().parent
TABLE5 = (((1, 10), "Nominal"), ((2, 10), "Low SNR"), ((9, 1), "Sparse"), ((1, 30), "Higher load"), ((3, 9), "Overload"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", type=Path, help="write the case table to this CSV file")
    args = ap.parse_args()
    grid = json.loads((ROOT / "results/results_v8/results.json").read_text())
    design = json.loads((ROOT / "results/main_v9.json").read_text())
    rows, budgets = analyze_cases(grid, design)

    text = io.StringIO(newline="")
    out = csv.DictWriter(text, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
    if args.write:
        args.write.write_bytes(text.getvalue().encode())

    sensed = [r for r in rows if r["sense"]]
    fixed = [r for r in rows if not r["sense"]]
    above = [r for r in sensed if r["gain_vs_exact_static"] > r["gain_vs_exact_static_hw"]]
    below = [r for r in fixed if r["gain_vs_exact_static"] < -r["gain_vs_exact_static_hw"]]
    errors = [r["signed_error_prediction_minus_test"] for r in sensed]
    smallest = {(c["sid"], c["cid"]): min(c["lam"]) for c in design["cases"]}
    dense = [r for r in sensed if smallest[r["sid"], r["cid"]] >= 1]
    ahead = [r for r in dense if r["grid_minus_design"] <= 0]
    print(f"configurations {len(rows)}, budget checks passed {budgets}")
    print(f"sensing used in {len(sensed)}; gain over the optimal fixed allocation positive in {len(above)}")
    print(f"no sensing in {len(fixed)}; measurable loss to the optimal fixed allocation in {len(below)}, "
          f"largest {-min(r['gain_vs_exact_static'] for r in below):.2f}")
    print(f"agreement with the grid decision {sum(r['decision_agrees'] for r in rows)}/{len(rows)}")
    print(f"prediction error over sensed cases {min(errors):+.2f} to {max(errors):+.2f}")
    print(f"sensed cases with a mean of at least one in every cluster: {len(dense)}; at or above the grid throughput: {len(ahead)}; "
          f"largest loss {max(r['grid_minus_design'] for r in dense):.2f}")
    print("\nTable 5\ncase          J  load  SNR    Q   V*(Q0)  V*(Q)   same-budget gain   paired net gain")
    table = {(r["sid"], r["cid"]): r for r in rows}
    for key, name in TABLE5:
        r = table[key]
        print(f"{name:12s}{r['J']:4d}{r['Lam']:6.0f}{r['rho_db']:5.0f}{r['Q']:5d}"
              f"{r['exact_static_q0_analytic']:9.2f}{r['exact_static_qbeta_analytic']:8.2f}"
              f"   {r['same_budget_gain_vs_exact_static_analytic']:+7.2f} +/- {r['throughput_hw']:.2f}"
              f"   {r['gain_vs_exact_static']:+7.2f} +/- {r['gain_vs_exact_static_hw']:.2f}")


if __name__ == "__main__":
    main()
