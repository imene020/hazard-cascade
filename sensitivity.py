"""Variance-based (Sobol) sensitivity of the landscape outcome to its parameters.

Mission 2 of the post this was built for asks to translate biological, climatic and economic
parameters into robust computational rules and to run advanced statistical sensitivity analyses
on the simulation. This answers the prior question: which parameters is the answer actually
sensitive to, and therefore which ones are worth the effort of estimating well.

    python sensitivity.py            # about one minute on two CPU cores
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hazardcascade.landscape import Params, run      # noqa: E402
from hazardcascade.owners import Owners              # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# Ranges are plausibility bands, not posterior distributions. They are wide on purpose: a
# parameter that does not matter across a wide band certainly does not matter across a narrow one.
PROBLEM = {
    "num_vars": 8,
    "names": [
        "beetle_per_m3_deadwood",   # biological
        "attack_rate",              # biological
        "defence_threshold",        # biological
        "dispersal",                # biological, spatial
        "drought_mean",             # climatic
        "storm_prob",               # climatic
        "salvage_discount",         # economic
        "salience",                 # behavioural
    ],
    "bounds": [
        [0.008, 0.030],
        [0.05, 0.18],
        [0.70, 1.50],
        [0.05, 0.50],
        [0.15, 0.45],
        [0.03, 0.22],
        [0.20, 0.65],
        [0.01, 0.15],
    ],
}

# Kept separately rather than as SALib "groups", so that the analysis returns one index per
# parameter; the labels are used only to summarise afterwards.
GROUP = {
    "beetle_per_m3_deadwood": "biological", "attack_rate": "biological",
    "defence_threshold": "biological", "dispersal": "biological",
    "drought_mean": "climatic", "storm_prob": "climatic",
    "salvage_discount": "economic", "salience": "behavioural",
}

SEEDS = (0, 1, 2)


def evaluate(x: np.ndarray) -> tuple[float, float]:
    """Mean NPV and mean mortality over a few weather draws, under a satisficing owner."""
    p = Params(
        beetle_per_m3_deadwood=float(x[0]),
        attack_rate=float(x[1]),
        defence_threshold=float(x[2]),
        dispersal=float(x[3]),
        drought_mean=float(x[4]),
        storm_prob=float(x[5]),
        salvage_discount=float(x[6]),
        salience=float(x[7]),
    )
    n = p.grid * p.grid
    o = Owners.uniform(n, "satisficer")
    rs = [run(p, o, seed=s) for s in SEEDS]
    return (float(np.mean([r["net_present_value"] for r in rs])),
            float(np.mean([r["killed_total"] / n for r in rs])))


def main(n_base: int = 256) -> dict:
    X = sobol_sample.sample(PROBLEM, n_base, calc_second_order=False)
    print(f"evaluating {len(X)} parameter sets x {len(SEEDS)} seeds ...")
    Y_npv = np.empty(len(X))
    Y_kill = np.empty(len(X))
    for i, x in enumerate(X):
        Y_npv[i], Y_kill[i] = evaluate(x)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(X)}")

    out = {}
    for label, Y in (("net_present_value", Y_npv), ("mortality_m3_per_ha", Y_kill)):
        Si = sobol_analyze.analyze(PROBLEM, Y, calc_second_order=False, print_to_console=False)
        out[label] = {
            name: {"S1": float(Si["S1"][i]), "S1_conf": float(Si["S1_conf"][i]),
                   "ST": float(Si["ST"][i]), "ST_conf": float(Si["ST_conf"][i]),
                   "group": GROUP[name]}
            for i, name in enumerate(PROBLEM["names"])
        }
        out[label]["_interaction_share"] = float(
            1.0 - np.clip(Si["S1"], 0, None).sum() / max(np.clip(Si["ST"], 0, None).sum(), 1e-12))
        by_group: dict[str, float] = {}
        for i, name in enumerate(PROBLEM["names"]):
            by_group[GROUP[name]] = by_group.get(GROUP[name], 0.0) + max(float(Si["ST"][i]), 0.0)
        total = sum(by_group.values()) or 1.0
        out[label]["_by_group_share_of_total_ST"] = {k: v / total for k, v in by_group.items()}
    with open(os.path.join(OUT, "sensitivity.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    res = main()
    for label in ("net_present_value", "mortality_m3_per_ha"):
        print(f"\n--- Sobol indices for {label} ---")
        rows = [(k, v) for k, v in res[label].items() if not k.startswith("_")]
        rows.sort(key=lambda kv: -kv[1]["ST"])
        print(f"  {'parameter':<24} {'group':<12} {'S1':>8} {'ST':>8}")
        for k, v in rows:
            print(f"  {k:<24} {v['group']:<12} {v['S1']:>8.3f} {v['ST']:>8.3f}")
        print(f"  variance explained only through interactions: "
              f"{100*res[label]['_interaction_share']:.0f}%")
        g = res[label]["_by_group_share_of_total_ST"]
        print("  share of total influence by kind of parameter: "
              + ", ".join(f"{k} {100*v:.0f}%" for k, v in sorted(g.items(), key=lambda kv: -kv[1])))
    print(f"\nwrote {os.path.join(OUT, 'sensitivity.json')}")
