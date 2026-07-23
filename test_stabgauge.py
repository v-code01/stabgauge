"""Tests for the sLSTM stabilizer gauge, its minimality, and the overflow horizon."""

import random

from gauge import max_gauge_is_tight, output_gauge_gap
from overflow import naive_overflow_step, overflow_horizon, stabilized_bound
from slstm import max_offset, run_slstm


def _seq(T=1000, seed=0):
    random.seed(seed)
    logi = [random.gauss(0, 0.5) for _ in range(T)]
    logf = [-abs(random.gauss(0, 0.3)) for _ in range(T)]
    z = [random.gauss(0, 1) for _ in range(T)]
    return logi, logf, z


def test_output_invariant_to_stabilizer():
    logi, logf, z = _seq()
    assert output_gauge_gap(logi, logf, z, None, max_offset) < 1e-11   # naive == max


def test_output_invariant_to_arbitrary_gauge():
    logi, logf, z = _seq()
    random.seed(5)
    off = lambda t, m, li, lf: max_offset(t, m, li, lf) + random.gauss(0, 20)
    assert output_gauge_gap(logi, logf, z, off, max_offset) < 1e-10    # any offset == max


def test_max_gauge_is_pointwise_minimal():
    logi, logf, _ = _seq()
    hits, viol = max_gauge_is_tight(logi, logf)
    assert hits == len(logi)          # attains max(gate) = 1 every step
    assert viol == len(logi)          # offset - epsilon overflows a gate every step


def test_overflow_horizon_matches_formula():
    for a, b in [(0.5, 2.0), (0.3, 1.0), (0.8, -1.0)]:
        assert naive_overflow_step(a, b) == overflow_horizon(a, b)


def test_stabilized_form_is_linear_bounded():
    a, b = 0.5, 2.0
    maxN, maxC = stabilized_bound(a, b, T=200000)
    assert maxN < 10 and maxC < 10                    # linear-bounded, not exponential
    assert naive_overflow_step(a, b) < 2000           # while naive overflows early


def test_stabilized_steady_state_is_the_input():
    # with constant gates and constant input z, h -> z
    a, b, z = 0.5, 2.0, 1.3
    logi = [b] * 5000
    logf = [a] * 5000
    zs = [z] * 5000
    h = run_slstm(logi, logf, zs, offset=max_offset)
    assert abs(h[-1] - z) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
