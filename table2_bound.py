"""Table 2: the sufficient condition of Theorem 1 for equal Poisson loads.

For Q+ = floor(C (1 - delta)) slots and a price w >= 0, the bound is
    D+(w) = w Q+ + sum_j E[ max_{0 <= n <= Q+} { h(M_j, n) - w n } ].
Sensing cannot help when D+(w) <= Vp(Q0), the throughput of the fixed
proportional allocation. No simulation is involved.

Counts are enumerated up to 200. Each omitted term is at most Q+ times its
probability, and P(M > 200) <= P(M = 201) / (1 - lam / 202), so this allowance
is added before the upper bound is rounded up. Vp is rounded down.

Usage: python3 table2_bound.py
"""
import math
from fractions import Fraction

import numpy as np

C, LOAD, CUTOFF = 210, 108, 200
ROWS = ((3, "0.05", 0.17), (6, "0.05", 0.17), (9, "0.05", 0.17), (12, "0.15", 0.20), (18, "0.15", 0.20))


def success(m, n):
    """Expected successes h(m, n) of m devices choosing among n slots."""
    if m == 0 or n == 0:
        return 0.0
    return float(m) if m == 1 else (0.0 if n == 1 else m * (1.0 - 1.0 / n) ** (m - 1))


def poisson_pmf(m, lam):
    return math.exp(m * math.log(lam) - lam - math.lgamma(m + 1))


def proportional(J, Q):
    """Largest-remainder split of Q slots over J equal loads."""
    return [Q // J + (j < Q % J) for j in range(J)]


def static_throughput(J, Q):
    lam = LOAD / J
    return math.fsum(lam * math.exp(-lam / n) for n in proportional(J, Q) if n)


def upper_bound(J, delta, price):
    lam = LOAD / J
    Q = int(C * (1 - Fraction(delta)))
    n = np.arange(Q + 1)
    best = [max(success(m, int(k)) - price * k for k in n) for m in range(CUTOFF + 1)]
    theta = math.fsum(poisson_pmf(m, lam) * best[m] for m in range(CUTOFF + 1))
    tail = poisson_pmf(CUTOFF + 1, lam) / (1 - lam / (CUTOFF + 2))
    return price * Q + J * (theta + Q * tail)


def main():
    print("  J  delta  price   Vp(Q0)  D+(price)  decision")
    for J, delta, price in ROWS:
        low = math.floor(static_throughput(J, C) * 1000) / 1000
        high = math.ceil(upper_bound(J, delta, price) * 1000) / 1000
        print(f"{J:3d}  {delta}   {price:.2f}   {low:.3f}    {high:.3f}   {'No sensing' if high <= low else 'Inconclusive'}")
    fixed = [math.fsum(lam * math.exp(-lam / n) for lam, n in zip((2, 5), split) if n) for split in ((1, 2), (3, 0))]
    print(f"Section 4.7 example, means (2, 5), three slots: (1,2) gives {fixed[0]:.3f}, (3,0) gives {fixed[1]:.3f}")


if __name__ == "__main__":
    main()
