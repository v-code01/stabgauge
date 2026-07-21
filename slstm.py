"""The sLSTM scalar recurrence with exponential gates, run under any stabilizer offset.

xLSTM's sLSTM (Beck et al. 2024) carries a cell state and a normalizer state with
exponential input and forget gates, and returns their ratio:

    C_t = f_t C_{t-1} + i_t z_t ,   N_t = f_t N_{t-1} + i_t ,   h_t = C_t / N_t ,

with `i_t = exp(logi_t)`, `f_t = exp(logf_t)`. The exponential gates overflow, so the layer
carries a stabilizer offset `m_t` and works with the shifted gates

    f'_t = exp(logf_t + m_{t-1} - m_t) ,   i'_t = exp(logi_t - m_t) .

The deployed choice is the running max `m_t = max(logi_t, logf_t + m_{t-1})`, a safe-softmax
style shift. gauge.py shows that offset is a gauge (the output does not depend on it) and
that the running max is the minimal safe one; overflow.py gives the exact horizon of the
unstabilized form. This module just runs the recurrence under a chosen offset schedule.
"""
from __future__ import annotations

import math


def run_slstm(logi, logf, z, offset=None):
    """Run the sLSTM. offset(t, m_prev) -> m_t; None means the naive m_t = 0 (no shift)."""
    C = N = 0.0
    m_prev = None
    hs = []
    for t in range(len(z)):
        if offset is None:
            fp, ip = math.exp(logf[t]), math.exp(logi[t])
            m = None
        else:
            m = offset(t, m_prev, logi, logf)
            base = 0.0 if m_prev is None else m_prev
            fp, ip = math.exp(logf[t] + base - m), math.exp(logi[t] - m)
        C = fp * C + ip * z[t]
        N = fp * N + ip
        hs.append(C / N if N != 0 else 0.0)
        m_prev = m
    return hs


def max_offset(t, m_prev, logi, logf):
    """The running-max stabilizer m_t = max(logi_t, logf_t + m_{t-1})."""
    return logi[t] if m_prev is None else max(logi[t], logf[t] + m_prev)


if __name__ == "__main__":
    import random
    random.seed(0)
    T = 1000
    logi = [random.gauss(0, 0.5) for _ in range(T)]
    logf = [-abs(random.gauss(0, 0.3)) for _ in range(T)]
    z = [random.gauss(0, 1) for _ in range(T)]

    h_naive = run_slstm(logi, logf, z, offset=None)
    h_max = run_slstm(logi, logf, z, offset=max_offset)
    print("sLSTM output h = C/N, naive versus max-stabilized (identical up to rounding):")
    print(f"  max |h_naive - h_max| over {T} steps = "
          f"{max(abs(a - b) for a, b in zip(h_naive, h_max)):.2e}")
