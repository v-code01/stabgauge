"""The sLSTM stabilizer is a gauge on the state, and the running max is the minimal safe
gauge.

The stabilizer offset `m_t` does not change the output. For any offset sequence, define the
shifted gates `f'_t = exp(logf_t + m_{t-1} - m_t)`, `i'_t = exp(logi_t - m_t)`. By induction
both `C_t` and `N_t` acquire the same factor `exp(-m_t)`, so their ratio `h_t = C_t / N_t` is
exactly invariant to `m_t`. The stabilizer is a gauge transformation on `(C, N)`, leaving the
observable output fixed; the running max is only one gauge choice, and an arbitrary offset
schedule produces the same `h_t` (to rounding).

Among the offsets that keep both shifted gates at most 1, and so avoid overflow, the running
max `m_t = max(logi_t, logf_t + m_{t-1})` is the pointwise smallest. At every step it attains
`max(i'_t, f'_t) = 1` exactly, and any offset below it by any epsilon pushes one gate strictly
above 1, toward overflow. So the deployed stabilizer is the tight, minimal overflow-safe
gauge, not merely a safe one.
"""
from __future__ import annotations

import math

from slstm import max_offset, run_slstm


def output_gauge_gap(logi, logf, z, offset_a, offset_b):
    """Max difference in h_t between two offset schedules; exactly 0 in real arithmetic."""
    a = run_slstm(logi, logf, z, offset_a)
    b = run_slstm(logi, logf, z, offset_b)
    return max(abs(x - y) for x, y in zip(a, b))


def max_gauge_is_tight(logi, logf):
    """(hits, violations): steps where the max gauge attains max(gate)=1, and where m-eps overflows a gate."""
    m_prev = None
    hits = viol = 0
    for t in range(len(logi)):
        m = max_offset(t, m_prev, logi, logf)
        base = 0.0 if m_prev is None else m_prev
        fp, ip = math.exp(logf[t] + base - m), math.exp(logi[t] - m)
        if abs(max(fp, ip) - 1.0) < 1e-12:
            hits += 1
        me = m - 0.01
        fpe, ipe = math.exp(logf[t] + base - me), math.exp(logi[t] - me)
        if max(fpe, ipe) > 1.0 + 1e-9:
            viol += 1
        m_prev = m
    return hits, viol


if __name__ == "__main__":
    import random
    random.seed(1)
    T = 1200
    logi = [random.gauss(0, 0.5) for _ in range(T)]
    logf = [-abs(random.gauss(0, 0.3)) for _ in range(T)]
    z = [random.gauss(0, 1) for _ in range(T)]

    def random_offset(t, m_prev, li, lf):
        return max_offset(t, m_prev, li, lf) + random.gauss(0, 20)

    print("the stabilizer offset is a gauge: the output is invariant to it:")
    print(f"  max |h_naive - h_max|  = {output_gauge_gap(logi, logf, z, None, max_offset):.1e}")
    print(f"  max |h_random - h_max| = {output_gauge_gap(logi, logf, z, random_offset, max_offset):.1e}\n")

    hits, viol = max_gauge_is_tight(logi, logf)
    print("the running max is the minimal overflow-safe gauge (tight):")
    print(f"  max gauge attains max(gate) = 1 at {hits}/{T} steps")
    print(f"  the offset minus epsilon overflows a gate at {viol}/{T} steps")
