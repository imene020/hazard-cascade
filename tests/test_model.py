import numpy as np
import pytest

from hazardcascade.landscape import Params, State, initial_state, neighbour_matrix, run, step
from hazardcascade.owners import Owners, passive


def test_neighbour_matrix_rows_sum_to_one():
    A = neighbour_matrix(5)
    assert A.shape == (25, 25)
    assert np.allclose(A.sum(axis=1), 1.0)
    assert np.all(np.diag(A) == 0.0)


def test_corner_has_three_neighbours_and_centre_has_eight():
    A = neighbour_matrix(5)
    assert np.count_nonzero(A[0]) == 3
    assert np.count_nonzero(A[12]) == 8


def test_volume_never_negative_and_bounded_by_cap():
    p = Params(years=60)
    r = run(p, passive, seed=3)
    v = r["state"].volume
    assert np.all(v >= 0.0)
    assert np.all(v <= p.volume_cap * 1.05)


def test_vitality_stays_in_range():
    p = Params(years=60, drought_mean=0.9, drought_sd=0.3)
    rng = np.random.default_rng(0)
    st = initial_state(p, rng)
    A = neighbour_matrix(p.grid)
    for _ in range(p.years):
        step(st, p, rng, A, passive)
        assert np.all(st.vitality >= 0.0) and np.all(st.vitality <= 1.0)


def test_no_hazards_means_no_mortality():
    """With no storms and no drought the endemic beetle population must stay below the
    mass-attack threshold, so healthy trees are not killed."""
    p = Params(storm_prob=0.0, drought_mean=0.0, drought_sd=0.0, years=60)
    r = run(p, passive, seed=7)
    assert r["killed_total"] == pytest.approx(0.0, abs=1e-6)


def test_salvaging_everything_cannot_increase_mortality():
    p = Params()
    n = p.grid * p.grid
    lazy = run(p, Owners.uniform(n, "passive"), seed=11)
    keen = run(p, Owners.uniform(n, "optimiser"), seed=11)
    assert keen["killed_total"] <= lazy["killed_total"]


def test_same_seed_is_reproducible():
    p = Params()
    a = run(p, passive, seed=42)
    b = run(p, passive, seed=42)
    assert a["killed_total"] == b["killed_total"]
    assert a["net_present_value"] == b["net_present_value"]


def test_different_seeds_differ():
    p = Params()
    a = run(p, passive, seed=1)
    b = run(p, passive, seed=2)
    assert a["killed_total"] != b["killed_total"]


def test_owners_rejects_unknown_kind():
    with pytest.raises(ValueError):
        Owners(np.array(["optimiser", "wizard"]))


def test_mixed_owners_respects_the_requested_share():
    rng = np.random.default_rng(0)
    o = Owners.mixed(36, "optimiser", 0.25, rng)
    assert int((o.kinds == "optimiser").sum()) == 9
    assert int((o.kinds == "passive").sum()) == 27


def test_satisficer_acts_on_at_most_its_attention_budget():
    p = Params(attention=2, salience=0.0)
    n = p.grid * p.grid
    o = Owners.uniform(n, "satisficer")
    rng = np.random.default_rng(0)
    st = initial_state(p, rng)
    st.deadwood = st.volume * 0.5          # every parcet visibly damaged
    salv, _ = o(st, p, np.zeros(n, dtype=bool))
    assert int(np.count_nonzero(salv)) <= p.attention


def test_optimiser_acts_everywhere():
    p = Params()
    n = p.grid * p.grid
    o = Owners.uniform(n, "optimiser")
    rng = np.random.default_rng(0)
    st = initial_state(p, rng)
    st.deadwood = st.volume * 0.1
    salv, sanit = o(st, p, np.zeros(n, dtype=bool))
    assert np.all(salv == 1.0) and np.all(sanit == 1.0)


def test_deadwood_is_consumed_by_salvage():
    p = Params()
    n = p.grid * p.grid
    rng = np.random.default_rng(0)
    st = initial_state(p, rng)
    st.deadwood = np.full(n, 20.0)
    A = neighbour_matrix(p.grid)
    before = st.deadwood.sum()
    flows = step(st, p, rng, A, Owners.uniform(n, "optimiser"))
    assert flows["salvaged"].sum() == pytest.approx(before, rel=1e-9)


def test_money_is_discounted():
    """The same physical salvage is worth less when it happens later."""
    p_early = Params(years=1)
    p_late = Params(years=30)
    n = p_early.grid * p_early.grid
    A = neighbour_matrix(p_early.grid)

    def one_salvage(p, at_year):
        rng = np.random.default_rng(0)
        st = initial_state(p, rng)
        st.year = at_year
        st.deadwood = np.full(n, 10.0)
        return step(st, p, rng, A, Owners.uniform(n, "optimiser"))["revenue"].sum()

    assert one_salvage(p_early, 1) > one_salvage(p_late, 30)


def test_isolated_stand_sees_less_mortality_than_a_landscape():
    """The result the project rests on: a one-hectare model is not a small landscape."""
    one = run(Params(grid=1), passive, seed=5)
    many = run(Params(grid=6), passive, seed=5)
    assert one["killed_total"] / 1 < many["killed_total"] / 36


def test_neighbour_mean_does_not_wrap_around_the_edges():
    """The validation regression must not treat opposite edges of the country as neighbours."""
    from validation.validate import neighbour_mean
    x = np.zeros((4, 4)); x[0, 0] = 1.0
    valid = np.ones((4, 4), dtype=bool)
    nb = neighbour_mean(x, valid)
    assert nb[3, 3] == 0.0 and nb[0, 3] == 0.0 and nb[3, 0] == 0.0
    assert nb[1, 1] > 0.0


def test_ols_recovers_known_coefficients():
    from validation.validate import ols
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    beta_true = np.array([1.5, -0.4])
    y = X @ beta_true + rng.normal(0, 0.05, 500)
    beta, se, r2 = ols(X, y)
    assert np.allclose(beta, beta_true, atol=0.02)
    assert r2 > 0.98 and np.all(se > 0)
