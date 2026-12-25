"""Recalculate the headline metrics from the archived experiment tables."""
import csv
from pathlib import Path

def rows(name):
    with (Path(__file__).parent / "results" / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def main():
    models = rows("direct_comparison.csv")
    best = min((r for r in models if r["period"] == "validation"),
               key=lambda r: float(r["net_RMSE"]))
    weight = best["direct_weight"]
    test = next(r for r in models if r["period"] == "old_test"
                and r["direct_weight"] == weight)
    print(f"Direct weight {weight}, test RMSE {float(test['net_RMSE']):.4f}")
    policies = {r["policy"]: r for r in rows("policies.csv")
                if (r["period"], r["mode"], r["order"]) == ("14d", "reset", "0")}
    base = next(r for r in rows("constraints.csv") if r["scenario"] == "base")
    assert float(base["unmet"]) == float(policies["multi"]["unmet"])
    for name in ("none", "pair", "multi"):
        r = policies[name]
        unmet = float(r["unmet"])
        score = unmet + .25 * float(r["inventory_imbalance"]) + .05 * float(r["busy_min"])
        assert abs(score - float(r["score"])) < 1e-6
        reduction = 100 * (1 - unmet / float(policies["none"]["unmet"]))
        print(f"{name:5} unmet {unmet:,.0f}, reduction {reduction:.2f}%, score {score:,.2f}")

if __name__ == "__main__":
    main()
