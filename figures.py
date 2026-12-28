"""Figures for results/. Run after run_all.py and sensitivity.py."""
from __future__ import annotations
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
res = json.load(open(os.path.join(R, "results.json")))
sens = json.load(open(os.path.join(R, "sensitivity.json")))

INK, GRID = "#222222", "#dddddd"
C = {"passive": "#b0582c", "satisficer": "#c99a2e", "risk_averse": "#3d7b8c", "optimiser": "#2f6b4f"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4))

# --- strategies
ax = axes[0, 0]
ks = ["passive", "satisficer", "risk_averse", "optimiser"]
gains = [res["e1_strategies"][k]["paired_gain_over_passive"] / 1000 for k in ks]
errs = [res["e1_strategies"][k]["paired_gain_ci"] / 1000 for k in ks]
ax.bar(range(4), gains, yerr=errs, capsize=3, color=[C[k] for k in ks])
ax.set_xticks(range(4)); ax.set_xticklabels(["passive", "satisficer", "risk\naverse", "optimiser"])
ax.set_ylabel("gain over doing nothing, k EUR over 40 yr")
ax.set_title("Attention, not technology, is the constraint", loc="left", fontweight="bold")
for i, (g, e) in enumerate(zip(gains, errs)):
    if g > 0:
        ax.text(i, g + e + 3, f"{g:.0f}k", ha="center", fontsize=8)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)

# --- externality
ax = axes[0, 1]
rows = res["e2_externality"]
sh = [100 * r["share_active"] for r in rows]
act = [r["npv_per_ha_active"] for r in rows]
pas = [r["npv_per_ha_passive"] for r in rows]
ax.plot([s for s, a in zip(sh, act) if a], [a for a in act if a], "o-",
        color=C["optimiser"], label="owners who act")
ax.plot([s for s, q in zip(sh, pas) if q], [q for q in pas if q], "s--",
        color=C["passive"], label="owners who do nothing")
ax.set_xlabel("share of owners on the landscape who act (%)")
ax.set_ylabel("NPV per hectare, EUR")
ax.set_title("Your return depends on your neighbours", loc="left", fontweight="bold")
ax.legend(frameon=False, fontsize=8); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)

# --- cascade
ax = axes[1, 0]
i = res["e4_cascade"]["_interaction"]
labels = ["storm\nalone", "drought\nalone", "sum if\nindependent", "both\ntogether"]
vals = [i["effect_of_storm_alone"], i["effect_of_drought_alone"],
        i["sum_if_independent"], i["effect_together"]]
cols = ["#8aa6b0", "#8aa6b0", "#9a9a9a", "#b0582c"]
ax.bar(range(4), vals, color=cols)
ax.axhline(i["sum_if_independent"], ls=":", color="#777777", lw=1)
ax.set_xticks(range(4)); ax.set_xticklabels(labels)
ax.set_ylabel("extra mortality, m$^3$/ha over 40 yr")
ax.set_title(f"Hazards do not add: together they are {i['superadditivity_ratio']:.2f}x the sum",
             loc="left", fontweight="bold")
for j, v in enumerate(vals):
    ax.text(j, v + 4, f"{v:.0f}", ha="center", fontsize=8)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)

# --- sobol
ax = axes[1, 1]
s = {k: v for k, v in sens["net_present_value"].items() if not k.startswith("_")}
order = sorted(s, key=lambda k: s[k]["ST"])
gc = {"climatic": "#3d7b8c", "biological": "#2f6b4f", "economic": "#c99a2e", "behavioural": "#b0582c"}
ax.barh(range(len(order)), [s[k]["ST"] for k in order],
        color=[gc[s[k]["group"]] for k in order])
ax.set_yticks(range(len(order)))
ax.set_yticklabels([k.replace("_", " ") for k in order], fontsize=8)
ax.set_xlabel("total-order Sobol index on net present value")
ax.set_title("What the answer is actually sensitive to", loc="left", fontweight="bold")
handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in gc.values()]
ax.legend(handles, gc.keys(), frameon=False, fontsize=8, loc="lower right")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(os.path.join(R, "summary.png"), dpi=150)
print("wrote results/summary.png")
