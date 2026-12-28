"""Figure for the empirical validation. Run after validate.py."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
v = json.load(open(os.path.join(HERE, "validation.json")))
yrs = np.arange(v["years"][0], v["years"][1] + 1)
INK, GRID = "#222222", "#dddddd"
NAT, HAR = "#b0582c", "#3d7b8c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))

a = ax[0]
a.plot(yrs, 100*np.array(v["annual_share_natural"]), "-", color=NAT, lw=1.8,
       label="wind / bark beetle complex")
a.plot(yrs, 100*np.array(v["annual_share_harvest"]), "-", color=HAR, lw=1.4, label="harvest")
a.axvspan(2018, 2022, color="#b0582c", alpha=0.10)
a.annotate("Czech outbreak\n2018 to 2022", xy=(2020, 1.55), xytext=(2003, 1.55),
           fontsize=8, color=NAT, arrowprops=dict(arrowstyle="->", color=NAT, lw=0.9))
a.set_xlabel("year"); a.set_ylabel("share of forest disturbed (%)")
a.set_title("39 years of Czech forest, from Landsat", loc="left", fontweight="bold")
a.legend(frameon=False, fontsize=8); a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)

a = ax[1]
tw = [c for c in v["carryover"] if c["fixed_effects"] == "year + block"]
labels, own, nb, eo, en = [], [], [], [], []
for c in tw:
    labels.append("wind /\nbark beetle" if "beetle" in c["agent"] else "harvest")
    own.append(c["beta_own_lag"]); nb.append(c["beta_neighbour_lag"])
    eo.append(1.96*c["se_own_lag"]); en.append(1.96*c["se_neighbour_lag"])
x = np.arange(2); w = 0.35
a.bar(x - w/2, own, w, yerr=eo, capsize=3, color="#9a9a9a", label="own block, last year")
a.bar(x + w/2, nb, w, yerr=en, capsize=3, color=[NAT, HAR], label="NEIGHBOURS, last year")
a.set_xticks(x); a.set_xticklabels(labels)
a.set_ylabel("coefficient on last year's disturbance rate")
a.set_title("Only the natural agent spreads", loc="left", fontweight="bold")
for i, val in enumerate(nb):
    a.text(i + w/2, val + en[i] + 0.012, f"{val:+.3f}", ha="center", fontsize=8)
a.legend(frameon=False, fontsize=8); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
a.text(0.5, -0.30, "year + block fixed effects, 175,750 block-years",
       transform=a.transAxes, ha="center", fontsize=7.5, color="#666666")

a = ax[2]
a.plot(yrs, v["morans_i_by_year"]["natural"], "-", color=NAT, lw=1.8, label="wind / bark beetle")
a.plot(yrs, v["morans_i_by_year"]["harvest"], "-", color=HAR, lw=1.4, label="harvest")
a.set_xlabel("year"); a.set_ylabel("Moran's I")
a.set_title("Clustering peaks with the outbreak", loc="left", fontweight="bold")
a.legend(frameon=False, fontsize=8); a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)

fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(HERE), "results", "validation.png"), dpi=150,
            bbox_inches="tight")
print("wrote results/validation.png")
