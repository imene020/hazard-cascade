"""A multi-hazard forest landscape: drought, windstorm and bark beetle, with owners who decide.

The model is deliberately stylised. Parameters sit inside ranges reported for Norway spruce
(Picea abies) and the European spruce bark beetle (Ips typographus) in central European
literature; it is not calibrated to any single site and makes no site-specific prediction.
What it is for is comparing *decision rules* under interacting hazards, where the quantity of
interest is a difference between strategies rather than an absolute loss.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np


@dataclass(frozen=True)
class Params:
    # landscape
    grid: int = 6                     # grid side, so grid**2 parcels of 1 ha
    years: int = 40
    # growth, m3/ha/yr on a medium site, reduced by loss of vitality
    growth_max: float = 10.0
    volume_init: float = 180.0
    volume_cap: float = 420.0
    # drought: a regional index in [0,1], AR(1) with a shared shock
    drought_mean: float = 0.30
    drought_persist: float = 0.45
    drought_sd: float = 0.18
    vitality_recovery: float = 0.22   # per year back towards 1.0
    vitality_hit: float = 0.55        # how hard a drought year bites
    # storm
    storm_prob: float = 0.11          # a damaging storm somewhere, per year
    storm_frac_parcels: float = 0.28  # share of parcels hit when it happens
    storm_severity: float = 0.22      # share of standing volume thrown, mean
    # bark beetle
    beetle_init: float = 0.05
    beetle_endemic: float = 0.04           # endemic population, never quite zero
    beetle_per_m3_deadwood: float = 0.018  # brood index produced per m3 of suitable material
    beetle_decay: float = 0.45             # overwinter and dispersal losses
    attack_rate: float = 0.10              # hazard per unit beetle pressure above threshold
    defence_threshold: float = 1.1         # mass-attack threshold; scaled by vitality
    defence_exponent: float = 2.2          # how steeply low vitality raises susceptibility
    dispersal: float = 0.28                # share of beetles leaving a parcel each year
    deadwood_decay: float = 0.6            # breeding material stops being suitable
    # economics, EUR
    price_standing: float = 62.0      # per m3 standing, sound
    salvage_discount: float = 0.45    # price crash on salvaged storm timber
    beetle_discount: float = 0.62     # bark-beetle-killed timber is worth less again
    cost_salvage: float = 14.0        # per m3 extra operating cost
    cost_sanitation: float = 19.0     # per m3, small scattered volumes cost more
    discount_rate: float = 0.025
    # behaviour
    salience: float = 0.06            # satisficer acts only above this share of own volume
    attention: int = 1                # parcels a satisficer can act on per year
    risk_aversion: float = 0.0        # extra willingness to act early


@dataclass
class State:
    volume: np.ndarray
    vitality: np.ndarray
    deadwood: np.ndarray
    standing_brood: np.ndarray
    beetles: np.ndarray
    killed_cum: np.ndarray
    revenue_cum: np.ndarray
    drought: float = 0.0
    year: int = 0


def initial_state(p: Params, rng: np.random.Generator) -> State:
    n = p.grid * p.grid
    return State(
        volume=np.full(n, p.volume_init) * rng.uniform(0.85, 1.15, n),
        vitality=np.ones(n),
        deadwood=np.zeros(n),
        standing_brood=np.zeros(n),
        beetles=np.full(n, p.beetle_init),
        killed_cum=np.zeros(n),
        revenue_cum=np.zeros(n),
    )


def neighbour_matrix(grid: int) -> np.ndarray:
    """Row-normalised 8-neighbour adjacency on a non-wrapping grid."""
    n = grid * grid
    A = np.zeros((n, n))
    for i in range(grid):
        for j in range(grid):
            a = i * grid + j
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ii, jj = i + di, j + dj
                    if 0 <= ii < grid and 0 <= jj < grid:
                        A[a, ii * grid + jj] = 1.0
    s = A.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return A / s


def step(state: State, p: Params, rng: np.random.Generator, A: np.ndarray,
         decide) -> dict:
    """Advance one year. `decide` maps (state, p, storm_mask) -> (salvage_frac, sanitation_frac),
    each an array over parcels in [0,1]. Returns this year's flows."""
    n = state.volume.size

    # ---- drought: regional AR(1) index, shared shock, parcel noise
    shock = rng.normal(0.0, p.drought_sd)
    state.drought = float(np.clip(
        p.drought_mean + p.drought_persist * (state.drought - p.drought_mean) + shock, 0.0, 1.0))
    local = np.clip(state.drought + rng.normal(0.0, 0.06, n), 0.0, 1.0)
    state.vitality = np.clip(
        state.vitality + p.vitality_recovery * (1.0 - state.vitality) - p.vitality_hit * local**2,
        0.05, 1.0)

    # ---- growth
    room = np.clip(1.0 - state.volume / p.volume_cap, 0.0, 1.0)
    state.volume += p.growth_max * room * state.vitality

    # ---- storm
    storm_mask = np.zeros(n, dtype=bool)
    thrown = np.zeros(n)
    if rng.random() < p.storm_prob:
        k = max(1, int(round(p.storm_frac_parcels * n)))
        hit = rng.choice(n, size=k, replace=False)
        storm_mask[hit] = True
        sev = np.clip(rng.normal(p.storm_severity, p.storm_severity * 0.4, k), 0.0, 0.9)
        thrown[hit] = state.volume[hit] * sev
        state.volume[hit] -= thrown[hit]
    state.deadwood += thrown

    # ---- owner decisions, taken on what they can see now
    salvage_frac, sanitation_frac = decide(state, p, storm_mask)
    salvage_frac = np.clip(salvage_frac, 0.0, 1.0)
    sanitation_frac = np.clip(sanitation_frac, 0.0, 1.0)

    salvaged = state.deadwood * salvage_frac
    state.deadwood -= salvaged

    # ---- beetle dynamics
    # Breeding material is this year's unsalvaged windthrow PLUS last year's standing kills that
    # were not sanitated. The second term is the engine of an outbreak: once beetles are killing
    # live trees, those trees breed the next generation and the population no longer needs storms.
    brood = state.deadwood + state.standing_brood
    state.beetles = (state.beetles * (1.0 - p.beetle_decay)
                     + p.beetle_per_m3_deadwood * brood
                     + p.beetle_endemic)
    state.beetles = (1.0 - p.dispersal) * state.beetles + p.dispersal * (A @ state.beetles)

    # Attack. Ips typographus must mass-attack to exhaust a spruce's resin defence, so there is a
    # threshold below which attacks fail: an endemic population does not kill healthy trees.
    # Drought lowers the threshold, which is how a dry year turns an endemic population epidemic.
    susceptibility = (1.0 / np.maximum(state.vitality, 0.05)) ** p.defence_exponent
    threshold = p.defence_threshold * state.vitality
    effective = np.maximum(0.0, state.beetles * susceptibility - threshold)
    pressure = p.attack_rate * effective
    killed = np.minimum(state.volume, state.volume * (1.0 - np.exp(-pressure)))
    state.volume -= killed
    state.killed_cum += killed

    # Sanitation felling removes a share of the killed volume before the brood emerges.
    sanitated = killed * sanitation_frac
    state.standing_brood = killed - sanitated

    state.deadwood *= (1.0 - p.deadwood_decay)
    state.year += 1

    # ---- money, discounted to year 0
    d = 1.0 / (1.0 + p.discount_rate) ** state.year
    rev_salvage = salvaged * (p.price_standing * (1.0 - p.salvage_discount) - p.cost_salvage)
    rev_sanit = sanitated * (p.price_standing * (1.0 - p.beetle_discount) - p.cost_sanitation)
    revenue = (rev_salvage + rev_sanit) * d
    state.revenue_cum += revenue

    return {"thrown": thrown, "killed": killed, "salvaged": salvaged,
            "sanitated": sanitated, "revenue": revenue, "storm": storm_mask}


def run(p: Params, decide, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    st = initial_state(p, rng)
    A = neighbour_matrix(p.grid)
    hist = {k: [] for k in ("thrown", "killed", "salvaged", "sanitated", "revenue")}
    for _ in range(p.years):
        flows = step(st, p, rng, A, decide)
        for k in hist:
            hist[k].append(float(np.sum(flows[k])))
    standing = float(np.sum(st.volume) * p.price_standing / (1.0 + p.discount_rate) ** p.years)
    return {"state": st, "history": {k: np.array(v) for k, v in hist.items()},
            "killed_total": float(st.killed_cum.sum()),
            "revenue_total": float(st.revenue_cum.sum()),
            "standing_value": standing,
            "net_present_value": float(st.revenue_cum.sum()) + standing}
