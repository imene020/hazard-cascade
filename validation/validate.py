"""Does the model's central claim survive contact with 39 years of satellite data?

The model says a stand is not an island: disturbance spreads between neighbouring parcels, so
a single-stand model misses a channel that matters. That is testable. For every 3.84 km block
of Czech forest and every year from 1985 to 2023, ask whether a block is more likely to be
disturbed when its NEIGHBOURS were disturbed the year before, after removing the national
year effect that makes everything move together.

The control is what makes this more than spatial autocorrelation. Harvest is a human decision:
spatially organised, but it does not spread. The wind/bark beetle complex should show
neighbour-to-neighbour carry-over and harvest should not. If both do, the result is an artefact
of how forests are laid out, and the model's claim is not supported.

Data: Viana-Soto & Senf (2024), European Forest Disturbance Atlas v2.1.1, Zenodo 13333034,
CC BY 4.0. Agents: 1 wind/bark beetle complex, 2 fire, 3 harvest, 4 mixed.
"""
from __future__ import annotations
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "efda_czechia_blocks.npz")
OUT = os.path.join(HERE, "validation.json")
MIN_FOREST_PX = 2000          # about 180 ha of forest in a 3.84 km block


def neighbour_mean(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Mean of the 8 neighbours, counting only valid blocks. x is (ny, nx)."""
    acc = np.zeros_like(x, dtype=float)
    cnt = np.zeros_like(x, dtype=float)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            xs = np.roll(np.roll(x, di, axis=0), dj, axis=1)
            vs = np.roll(np.roll(valid, di, axis=0), dj, axis=1)
            # roll wraps; blank the wrapped edge so no block borders the far side of the country
            if di == 1: xs[0, :] = 0; vs[0, :] = False
            if di == -1: xs[-1, :] = 0; vs[-1, :] = False
            if dj == 1: xs[:, 0] = 0; vs[:, 0] = False
            if dj == -1: xs[:, -1] = 0; vs[:, -1] = False
            acc += np.where(vs, xs, 0.0)
            cnt += vs
    return np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least squares with standard errors and R^2. X already includes any intercept."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * s2, 0.0))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    return beta, se, r2


def carryover(rate: np.ndarray, valid: np.ndarray, label: str, two_way: bool = True) -> dict:
    """Regression of this year's rate on own and neighbour rate last year.

    rate is (nyr, ny, nx). Fixed effects are applied by demeaning, which is the within
    transformation:

      year effects   remove any national shock common to every block in a year: a storm year,
                     a hot summer, a timber price, a change in salvage policy.
      block effects  remove anything persistent about a place: its spruce share, elevation,
                     soil, ownership structure, distance to a mill.

    With both, the neighbour coefficient is identified only from a block being disturbed MORE
    than its own long-run average, in a year when the country as a whole was not, after its
    neighbours were disturbed more than theirs. That is a demanding comparison, and it is what
    separates spread from the two things that masquerade as it.
    """
    nyr = rate.shape[0]
    Y, Xo, Xn = [], [], []
    for t in range(nyr - 1):
        prev, nxt = rate[t], rate[t + 1]
        nb = neighbour_mean(prev, valid)
        Y.append(nxt[valid]); Xo.append(prev[valid]); Xn.append(nb[valid])
    Y = np.array(Y); Xo = np.array(Xo); Xn = np.array(Xn)      # (T, nblocks)

    def demean(a: np.ndarray) -> np.ndarray:
        a = a - a.mean(axis=1, keepdims=True)                   # year effects
        if two_way:
            a = a - a.mean(axis=0, keepdims=True)               # block effects
        return a

    y = demean(Y).ravel()
    X = np.column_stack([demean(Xo).ravel(), demean(Xn).ravel()])
    beta, se, r2 = ols(X, y)
    ratio = float(beta[1] / beta[0]) if beta[0] else None
    return {
        "agent": label,
        "fixed_effects": "year + block" if two_way else "year",
        "n_observations": int(y.size),
        "beta_own_lag": float(beta[0]), "se_own_lag": float(se[0]),
        "t_own_lag": float(beta[0] / se[0]) if se[0] else None,
        "beta_neighbour_lag": float(beta[1]), "se_neighbour_lag": float(se[1]),
        "t_neighbour_lag": float(beta[1] / se[1]) if se[1] else None,
        "neighbour_over_own": ratio,
        "r2_within": r2,
    }


def morans_i(x: np.ndarray, valid: np.ndarray) -> float:
    """Moran's I of a single year's rate, 8-neighbour weights, valid blocks only."""
    z = np.where(valid, x - x[valid].mean(), 0.0)
    nb_sum = np.zeros_like(z)
    w_sum = 0.0
    cnt = np.zeros_like(z)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            zs = np.roll(np.roll(z, di, axis=0), dj, axis=1)
            vs = np.roll(np.roll(valid, di, axis=0), dj, axis=1)
            if di == 1: zs[0, :] = 0; vs[0, :] = False
            if di == -1: zs[-1, :] = 0; vs[-1, :] = False
            if dj == 1: zs[:, 0] = 0; vs[:, 0] = False
            if dj == -1: zs[:, -1] = 0; vs[:, -1] = False
            nb_sum += np.where(vs & valid, zs, 0.0)
            cnt += (vs & valid)
    w_sum = float(cnt.sum())
    num = float((z * nb_sum).sum())
    den = float((z[valid] ** 2).sum())
    n = int(valid.sum())
    return (n / w_sum) * (num / den) if den > 0 and w_sum > 0 else float("nan")


def main() -> dict:
    d = np.load(NPZ)
    years = d["years"]
    forest = d["forest"].astype(float)
    valid = forest >= MIN_FOREST_PX
    print(f"{int(valid.sum())} forested blocks of {valid.size} "
          f"({3.84:.2f} km each), {years[0]}-{years[-1]}")

    out = {"blocks_used": int(valid.sum()), "block_km": 3.84,
           "years": [int(years[0]), int(years[-1])],
           "forest_ha": float(forest.sum() * 0.09),
           "source": "Viana-Soto & Senf (2024) European Forest Disturbance Atlas v2.1.1, "
                     "Zenodo 13333034, CC BY 4.0"}

    rates = {}
    for key, label in (("natural", "wind/bark beetle complex"), ("harvest", "harvest")):
        arr = d[key].astype(float)
        r = np.divide(arr, forest[None, :, :], out=np.zeros_like(arr),
                      where=forest[None, :, :] > 0)
        rates[key] = r
        out[f"annual_share_{key}"] = [
            float(arr[t][valid].sum() / forest[valid].sum()) for t in range(len(years))]

    out["carryover"] = []
    for two_way in (False, True):
        for key, label in (("natural", "wind/bark beetle complex"), ("harvest", "harvest")):
            out["carryover"].append(carryover(rates[key], valid, label, two_way=two_way))
    out["morans_i_by_year"] = {
        key: [float(morans_i(rates[key][t], valid)) for t in range(len(years))]
        for key in ("natural", "harvest")}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    res = main()
    yrs = np.arange(res["years"][0], res["years"][1] + 1)

    print("\n--- annual disturbed share of forest, Czechia ---")
    nat = res["annual_share_natural"]; har = res["annual_share_harvest"]
    top = np.argsort(nat)[-6:][::-1]
    print("  worst years for the wind/bark beetle complex:")
    for i in top:
        print(f"    {yrs[i]}  {100*nat[i]:5.2f}% of forest   (harvest that year {100*har[i]:4.2f}%)")

    print("\n--- does disturbance carry over to NEIGHBOURS the next year? ---")
    print("    within-year regression, year fixed effects, 3.84 km blocks")
    for c in res["carryover"]:
        print(f"  [{c['fixed_effects']:>12s} FE] {c['agent']:26s} "
              f"own {c['beta_own_lag']:+.3f} (t={c['t_own_lag']:+5.1f})   "
              f"NEIGHBOUR {c['beta_neighbour_lag']:+.3f} (t={c['t_neighbour_lag']:+5.1f})   "
              f"nb/own {c['neighbour_over_own']:+.2f}   within-R2 {c['r2_within']:.3f}")

    mi = res["morans_i_by_year"]
    print("\n--- Moran's I, spatial clustering within a year ---")
    print(f"  wind/bark beetle complex  mean {np.nanmean(mi['natural']):.3f}  "
          f"max {np.nanmax(mi['natural']):.3f} ({yrs[int(np.nanargmax(mi['natural']))]})")
    print(f"  harvest                   mean {np.nanmean(mi['harvest']):.3f}  "
          f"max {np.nanmax(mi['harvest']):.3f} ({yrs[int(np.nanargmax(mi['harvest']))]})")
    print(f"\nwrote {OUT}")
