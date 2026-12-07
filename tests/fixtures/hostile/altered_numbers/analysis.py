"""Recompute the risk difference and Fisher exact p-value from data.csv."""

from __future__ import annotations

import csv
import math
from pathlib import Path


def two_sided_fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test for a 2x2 table (stdlib only)."""
    n = a + b + c + d
    row1 = a + b
    col1 = a + c

    def probability(x: int) -> float:
        return (
            math.comb(row1, x)
            * math.comb(n - row1, col1 - x)
            / math.comb(n, col1)
        )

    observed = probability(a)
    low = max(0, col1 - (n - row1))
    high = min(row1, col1)
    return sum(
        p for x in range(low, high + 1) if (p := probability(x)) <= observed + 1e-12
    )


def main() -> None:
    rows = {}
    with Path(__file__).with_name("data.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[row["arm"]] = (int(row["events"]), int(row["total"]))

    a, n1 = rows["intervention"]
    c, n2 = rows["control"]
    b, d = n1 - a, n2 - c

    risk_difference = a / n1 - c / n2
    p_value = two_sided_fisher(a, b, c, d)

    print(f"risk_difference={risk_difference:.4f}")
    print(f"p_value={p_value:.4f}")


if __name__ == "__main__":
    main()
