"""Owner decision rules, from a full-attention optimiser down to a bounded-rationality satisficer.

Each rule returns, for every parcel, the share of available windthrow it salvages and the share
of this year's bark-beetle kill it fells for sanitation. The rules differ in *what the owner
notices* and *how much they can act on*, not in what is technically possible, which is the point:
on a landscape the binding constraint is attention and willingness, not forestry.
"""
from __future__ import annotations
import numpy as np


class Owners:
    """A per-parcel mixture of behaviours, so one landscape can hold several owner types."""

    KINDS = ("passive", "satisficer", "risk_averse", "optimiser")

    def __init__(self, kinds: np.ndarray):
        kinds = np.asarray(kinds)
        bad = set(np.unique(kinds)) - set(self.KINDS)
        if bad:
            raise ValueError(f"unknown owner kinds: {sorted(bad)}")
        self.kinds = kinds

    @classmethod
    def uniform(cls, n: int, kind: str) -> "Owners":
        return cls(np.array([kind] * n))

    @classmethod
    def mixed(cls, n: int, active_kind: str, share_active: float,
              rng: np.random.Generator) -> "Owners":
        """A share of owners act; the rest are passive. Used for the externality experiment."""
        k = np.array(["passive"] * n, dtype=object)
        n_act = int(round(share_active * n))
        if n_act:
            k[rng.choice(n, size=n_act, replace=False)] = active_kind
        return cls(k.astype(str))

    def __call__(self, state, p, storm_mask):
        n = state.volume.size
        salvage = np.zeros(n)
        sanit = np.zeros(n)
        # what each owner would see as damage on their own parcel, as a share of their volume
        own = np.maximum(state.volume, 1e-9)
        visible_throw = state.deadwood / own
        visible_kill = state.standing_brood / own

        for kind in np.unique(self.kinds):
            m = self.kinds == kind
            if kind == "passive":
                continue
            if kind == "optimiser":
                # full attention: salvage everything, sanitise everything
                salvage[m] = 1.0
                sanit[m] = 1.0
            elif kind == "risk_averse":
                # acts on a lower threshold than the satisficer and accepts the cost of acting
                # when it may not pay, but still cannot act everywhere at once
                thr = p.salience * max(0.0, 1.0 - p.risk_aversion)
                act = m & ((visible_throw > thr) | (visible_kill > thr))
                salvage[act] = 0.9
                sanit[act] = 0.85
            elif kind == "satisficer":
                # bounded rationality: notices damage only above a salience threshold, and can
                # act on at most `attention` parcels a year, choosing the most damaged
                cand = np.where(m & ((visible_throw > p.salience) | (visible_kill > p.salience)))[0]
                if cand.size:
                    sev = visible_throw[cand] + visible_kill[cand]
                    take = cand[np.argsort(-sev)][: max(1, p.attention)]
                    salvage[take] = 0.8
                    sanit[take] = 0.7
        return salvage, sanit


def passive(state, p, storm_mask):
    n = state.volume.size
    return np.zeros(n), np.zeros(n)
