"""Run every experiment and write results/ plus the numbers quoted in the README.

    python run_all.py          # about 40 s on two CPU cores
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hazardcascade.landscape import Params, run, neighbour_matrix   # noqa: E402
from hazardcascade.owners import Owners                             # noqa: E402

SEEDS = range(24)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs))


def ci(xs):
    """Mean and a half-width of the 95% normal interval over seeds."""
    xs = np.asarray(list(xs), dtype=float)
    return float(xs.mean()), float(1.96 * xs.std(ddof=1) / np.sqrt(xs.size))


def parcel_npv(res, p: Params) -> np.ndarray:
    st = res["state"]
    return st.revenue_cum + st.volume * p.price_standing / (1.0 + p.discount_rate) ** p.years


# ----------------------------------------------------------------- E1 strategies
def e1_strategies():
    p = Params()
    n = p.grid * p.grid
    out = {}
    for kind in Owners.KINDS:
        o = Owners.uniform(n, kind)
        rs = [run(p, o, seed=s) for s in SEEDS]
        km, kh = ci(r["killed_total"] / n for r in rs)
        vm, vh = ci(r["net_present_value"] for r in rs)
        out[kind] = {"killed_m3_per_ha": km, "killed_ci": kh, "npv": vm, "npv_ci": vh}
    base = out["passive"]["npv"]
    best = out["optimiser"]["npv"]
    for k, v in out.items():
        v["share_of_attainable_gain"] = (v["npv"] - base) / (best - base) if best > base else 0.0

    # Every policy is run on the same weather, so the honest comparison is paired: the spread
    # across seeds is mostly weather, which cancels, and what is left is the policy effect.
    npv_by_kind = {}
    for kind in Owners.KINDS:
        o = Owners.uniform(n, kind)
        npv_by_kind[kind] = np.array([run(p, o, seed=s)["net_present_value"] for s in SEEDS])
    for kind in Owners.KINDS:
        d = npv_by_kind[kind] - npv_by_kind["passive"]
        m = float(d.mean())
        h = float(1.96 * d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0
        out[kind]["paired_gain_over_passive"] = m
        out[kind]["paired_gain_ci"] = h
        out[kind]["distinguishable_from_passive"] = bool(abs(m) > h)
    return out


# ------------------------------------------------- E2 the externality on a landscape
def e2_externality():
    """Vary how many owners act. Report the outcome for the actors and for the free riders
    separately. On an isolated stand this experiment has no content; on a landscape it does."""
    p = Params()
    n = p.grid * p.grid
    rows = []
    for share in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        act_npv, pas_npv, act_kill, pas_kill = [], [], [], []
        for s in SEEDS:
            rng = np.random.default_rng(10_000 + s)
            o = Owners.mixed(n, "optimiser", share, rng)
            r = run(p, o, seed=s)
            npv = parcel_npv(r, p)
            killed = r["state"].killed_cum
            a = o.kinds == "optimiser"
            if a.any():
                act_npv.append(npv[a].mean()); act_kill.append(killed[a].mean())
            if (~a).any():
                pas_npv.append(npv[~a].mean()); pas_kill.append(killed[~a].mean())
        rows.append({
            "share_active": share,
            "npv_per_ha_active": mean(act_npv) if act_npv else None,
            "npv_per_ha_passive": mean(pas_npv) if pas_npv else None,
            "killed_per_ha_active": mean(act_kill) if act_kill else None,
            "killed_per_ha_passive": mean(pas_kill) if pas_kill else None,
        })
    return rows


# --------------------------------------------- E3 one stand versus a landscape
def e3_scale():
    """The same owner, alone on one hectare and embedded in a landscape of 36.
    Normalised per hectare so the two are comparable."""
    out = {}
    for label, grid in (("isolated_1ha", 1), ("landscape_36ha", 6)):
        p = Params(grid=grid)
        n = grid * grid
        for kind in ("passive", "optimiser"):
            o = Owners.uniform(n, kind)
            rs = [run(p, o, seed=s) for s in SEEDS]
            out[f"{label}:{kind}"] = {
                "killed_m3_per_ha": mean(r["killed_total"] / n for r in rs),
                "npv_per_ha": mean(r["net_present_value"] / n for r in rs),
            }
    return out


# ------------------------------------------------------ E4 do the hazards add up?
def e4_cascade():
    """Switch hazards on one at a time and together. If the hazards were independent the
    losses would add; the question is whether they do."""
    base = Params()
    n = base.grid * base.grid
    o = Owners.uniform(n, "passive")
    configs = {
        "neither": dict(storm_prob=0.0, drought_mean=0.0, drought_sd=0.0),
        "storm_only": dict(drought_mean=0.0, drought_sd=0.0),
        "drought_only": dict(storm_prob=0.0),
        "both": dict(),
    }
    out = {}
    for name, kw in configs.items():
        p = Params(**kw)
        rs = [run(p, o, seed=s) for s in SEEDS]
        out[name] = {"killed_m3_per_ha": mean(r["killed_total"] / n for r in rs),
                     "npv": mean(r["net_present_value"] for r in rs)}
    k = {name: out[name]["killed_m3_per_ha"] for name in configs}
    add_storm = k["storm_only"] - k["neither"]
    add_drought = k["drought_only"] - k["neither"]
    together = k["both"] - k["neither"]
    out["_interaction"] = {
        "effect_of_storm_alone": add_storm,
        "effect_of_drought_alone": add_drought,
        "sum_if_independent": add_storm + add_drought,
        "effect_together": together,
        "superadditivity_ratio": together / (add_storm + add_drought) if (add_storm + add_drought) else None,
    }
    return out


# -------------------------------------------- E5 how much attention does it take?
def e5_attention():
    out = []
    for att in (1, 2, 3, 5, 8, 12, 36):
        p = Params(attention=att)
        n = p.grid * p.grid
        o = Owners.uniform(n, "satisficer")
        rs = [run(p, o, seed=s) for s in SEEDS]
        out.append({"attention_parcels_per_year": att,
                    "killed_m3_per_ha": mean(r["killed_total"] / n for r in rs),
                    "npv": mean(r["net_present_value"] for r in rs)})
    return out


if __name__ == "__main__":
    res = {}
    print("E1 strategies ...");   res["e1_strategies"] = e1_strategies()
    print("E2 externality ...");  res["e2_externality"] = e2_externality()
    print("E3 scale ...");        res["e3_scale"] = e3_scale()
    print("E4 cascade ...");      res["e4_cascade"] = e4_cascade()
    print("E5 attention ...");    res["e5_attention"] = e5_attention()
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)

    e1 = res["e1_strategies"]
    print("\n--- E1 strategies, 36 ha, 40 years, 24 seeds ---")
    for k, v in e1.items():
        mark = "yes" if v["distinguishable_from_passive"] else "NO "
        print(f"  {k:12s} killed {v['killed_m3_per_ha']:6.1f} +/- {v['killed_ci']:4.1f} m3/ha   "
              f"NPV {v['npv']:8.0f}   captures {100*v['share_of_attainable_gain']:5.1f}%   "
              f"paired gain {v['paired_gain_over_passive']:8.0f} +/- {v['paired_gain_ci']:6.0f}  "
              f"beats passive: {mark}")

    print("\n--- E2 externality ---")
    for r in res["e2_externality"]:
        a = r["npv_per_ha_active"]; q = r["npv_per_ha_passive"]
        print(f"  {100*r['share_active']:5.0f}% act   active NPV/ha "
              f"{('%8.0f' % a) if a else '       -'}   passive NPV/ha "
              f"{('%8.0f' % q) if q else '       -'}")

    print("\n--- E3 one hectare versus a landscape ---")
    for k, v in res["e3_scale"].items():
        print(f"  {k:24s} killed {v['killed_m3_per_ha']:6.1f} m3/ha   NPV/ha {v['npv_per_ha']:8.0f}")

    print("\n--- E4 do the hazards add up? ---")
    i = res["e4_cascade"]["_interaction"]
    print(f"  storm alone adds   {i['effect_of_storm_alone']:7.1f} m3/ha")
    print(f"  drought alone adds {i['effect_of_drought_alone']:7.1f} m3/ha")
    print(f"  sum if independent {i['sum_if_independent']:7.1f} m3/ha")
    print(f"  both together add  {i['effect_together']:7.1f} m3/ha"
          f"   ratio {i['superadditivity_ratio']:.2f}")

    print("\n--- E5 attention ---")
    for r in res["e5_attention"]:
        print(f"  {r['attention_parcels_per_year']:3d} parcels/yr   killed "
              f"{r['killed_m3_per_ha']:6.1f} m3/ha   NPV {r['npv']:8.0f}")
    print(f"\nwrote {os.path.join(OUT, 'results.json')}")
